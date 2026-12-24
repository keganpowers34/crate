// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A USB stick: Bulk-Only Transport and the few SCSI commands Linux needs. It
//! is here for what serial adapters don't do: long transfers and stalls.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::{Answer, Descriptors, Model};
use crate::device::Speed;

const BLOCK: usize = 512;
const IN: u8 = 0x81;

pub struct Disk {
    blocks: Vec<u8>,
    /// What bulk reads return, in order; None is a stall.
    out: VecDeque<Option<Vec<u8>>>,
    halted: bool,
    /// A write command's data: where it goes, how much is left, its status.
    writing: Option<(usize, usize, Vec<u8>)>,
}

impl Disk {
    pub fn new(size: usize) -> Disk {
        Disk { blocks: vec![0; size / BLOCK * BLOCK], out: VecDeque::new(), halted: false, writing: None }
    }

    fn command(&mut self, b: &[u8]) {
        let u32le = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        let asked = u32le(8) as usize;
        let reads = b[12] & 0x80 != 0;
        let c = &b[15..31];
        let u32be = |at: usize| u32::from_be_bytes([c[at], c[at + 1], c[at + 2], c[at + 3]]) as usize;
        let status = |left: usize, failed: u8| {
            let mut s = b"USBS".to_vec();
            s.extend(&b[4..8]);
            s.extend((left as u32).to_le_bytes());
            s.push(failed);
            s
        };
        let last = self.blocks.len() / BLOCK - 1;
        let (at, len) = (u32be(2).saturating_mul(BLOCK), usize::from(c[7]) << 8 | usize::from(c[8]));
        let (len, fits) = (len * BLOCK, at.saturating_add(len * BLOCK) <= self.blocks.len());
        let data = match c[0] {
            0x00 | 0x1b | 0x1e | 0x35 => Some(Vec::new()),
            0x03 => Some(vec![0x70, 0, 5, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0x20, 0, 0, 0, 0, 0]),
            0x12 if c[1] & 1 == 0 => {
                let mut v = vec![0, 0x80, 4, 2, 31, 0, 0, 0];
                v.extend(b"crate   Emulated Disk   1.0 ");
                Some(v)
            }
            0x25 => Some([(last as u32).to_be_bytes(), (BLOCK as u32).to_be_bytes()].concat()),
            0x28 if fits => Some(self.blocks[at..at + len].to_vec()),
            0x2a if fits && !reads && len == asked => {
                self.writing = Some((at, len, status(0, 0)));
                return;
            }
            _ => None,
        };
        match data {
            Some(mut data) => {
                data.truncate(asked);
                let left = asked - data.len();
                if reads && asked > 0 {
                    self.out.push_back(Some(data));
                }
                self.out.push_back(Some(status(left, 0)));
            }
            None => {
                if reads && asked > 0 {
                    self.out.push_back(None);
                }
                self.out.push_back(Some(status(asked, 1)));
            }
        }
    }
}

impl Model for Disk {
    fn descriptors(&self) -> Descriptors {
        let rest: [&[u8]; 3] = [
            &[9, 4, 0, 0, 2, 8, 6, 0x50, 0],
            &[7, 5, IN, 2, 0, 2, 0],
            &[7, 5, 0x02, 2, 0, 2, 0],
        ];
        let strings = ["crate".into(), "Emulated Disk".into(), "0123456789ABCDEF".into()];
        Descriptors::new((0x1209, 0x0001, 0x0100), [0; 3], 64, 1, &rest, Speed::High, strings)
    }

    fn control(&mut self, setup: [u8; 8], _data: &[u8]) -> Option<Vec<u8>> {
        match (setup[0], setup[1]) {
            (0xa1, 0xfe) => Some(vec![0]),
            (0x21, 0xff) => {
                self.out.clear();
                self.writing = None;
                Some(Vec::new())
            }
            _ => None,
        }
    }

    fn packet(&mut self, _endpoint: u8, size: usize, _now: Instant) -> Answer {
        if self.halted {
            return Answer::Stall;
        }
        match self.out.front_mut() {
            None => Answer::Nak,
            Some(None) => {
                self.out.pop_front();
                self.halted = true;
                Answer::Stall
            }
            Some(Some(data)) => {
                let rest = data.split_off(data.len().min(size));
                let packet = std::mem::replace(data, rest);
                if data.is_empty() {
                    self.out.pop_front();
                }
                Answer::Data(packet)
            }
        }
    }

    fn write(&mut self, _endpoint: u8, data: &[u8], _now: Instant) -> Option<usize> {
        if let Some((at, left, status)) = &mut self.writing {
            let n = data.len().min(*left);
            self.blocks[*at..*at + n].copy_from_slice(&data[..n]);
            *at += n;
            *left -= n;
            if *left == 0 {
                self.out.push_back(Some(std::mem::take(status)));
                self.writing = None;
            }
        } else if data.len() == 31 && data.starts_with(b"USBC") {
            self.command(data);
        } else {
            return None;
        }
        Some(data.len())
    }

    fn clear_halt(&mut self, endpoint: u8) {
        if endpoint == IN {
            self.halted = false;
        }
    }

    fn next(&self, _now: Instant) -> Option<Duration> {
        None
    }
}
