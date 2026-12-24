// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Serial adapters with their output wired to their input.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::{Answer, Descriptors, Model};
use crate::device::Speed;

/// How much an adapter holds before it stops taking more.
const FIFO: usize = 4096;
/// How often an FTDI chip reports its status when it has no data.
const FTDI_LATENCY: Duration = Duration::from_millis(16);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chip {
    Ch340,
    Ftdi,
    Cp210x,
    Pl2303,
    /// The USB class for modems, which many microcontrollers speak.
    CdcAcm,
}

impl Chip {
    pub fn parse(name: &str) -> Option<Chip> {
        Some(match name {
            "ch340" => Chip::Ch340,
            "ftdi" => Chip::Ftdi,
            "cp210x" => Chip::Cp210x,
            "pl2303" => Chip::Pl2303,
            "acm" => Chip::CdcAcm,
            _ => return None,
        })
    }
}

pub struct Serial {
    chip: Chip,
    serial_number: String,
    /// Bytes a second, if it keeps to a line's speed.
    rate: Option<u32>,
    /// Written, on its way over the wire.
    sent: VecDeque<u8>,
    received: VecDeque<u8>,
    moved: Instant,
    reported: Instant,
    line_coding: Vec<u8>,
    /// The last packet was full and there is no more: an empty one says so, or a
    /// longer read would wait for the rest.
    empty: bool,
}

impl Serial {
    pub fn new(chip: Chip, serial_number: &str, rate: Option<u32>) -> Serial {
        Serial {
            chip,
            serial_number: serial_number.into(),
            rate,
            sent: VecDeque::new(),
            received: VecDeque::new(),
            moved: Instant::now(),
            reported: Instant::now(),
            line_coding: vec![0x80, 0x25, 0, 0, 0, 0, 8],
            empty: false,
        }
    }

    fn advance(&mut self, now: Instant) {
        let n = match self.rate {
            None => self.sent.len(),
            Some(rate) => {
                let due = (now - self.moved).as_micros() as u64 * u64::from(rate) / 1_000_000;
                if due == 0 {
                    return;
                }
                (due as usize).min(self.sent.len())
            }
        };
        self.moved = now;
        self.received.extend(self.sent.drain(..n));
    }

    fn take(&mut self, n: usize) -> Vec<u8> {
        let n = n.min(self.received.len());
        self.received.drain(..n).collect()
    }
}

impl Model for Serial {
    fn descriptors(&self) -> Descriptors {
        let interface = |n, endpoints, class: [u8; 3]| vec![9, 4, n, 0, endpoints, class[0], class[1], class[2], 0];
        let endpoint = |address, kind, size: u8, interval| vec![7, 5, address, kind, size, 0, interval];
        let vendor = |sub, protocol, eps: Vec<Vec<u8>>| {
            let mut v = vec![interface(0, eps.len() as u8, [0xff, sub, protocol])];
            v.extend(eps);
            v
        };
        let (ids, class, packet0, interfaces, rest, name) = match self.chip {
            Chip::Ch340 => {
                let eps = vec![endpoint(0x82, 2, 32, 0), endpoint(0x02, 2, 32, 0), endpoint(0x81, 3, 8, 1)];
                ((0x1a86, 0x7523, 0x0264), [0xff, 0, 0], 8, 1, vendor(1, 2, eps), "USB Serial")
            }
            Chip::Ftdi => {
                let eps = vec![endpoint(0x81, 2, 64, 0), endpoint(0x02, 2, 64, 0)];
                ((0x0403, 0x6001, 0x0600), [0; 3], 8, 1, vendor(0xff, 0xff, eps), "FT232R USB UART")
            }
            Chip::Cp210x => {
                let eps = vec![endpoint(0x82, 2, 64, 0), endpoint(0x01, 2, 64, 0)];
                ((0x10c4, 0xea60, 0x0100), [0; 3], 64, 1, vendor(0, 0, eps), "CP2102 USB to UART Bridge Controller")
            }
            Chip::Pl2303 => {
                let eps = vec![endpoint(0x81, 3, 10, 1), endpoint(0x02, 2, 64, 0), endpoint(0x83, 2, 64, 0)];
                ((0x067b, 0x2303, 0x0300), [0; 3], 64, 1, vendor(0, 0, eps), "USB-Serial Controller")
            }
            Chip::CdcAcm => {
                let rest = vec![
                    vec![8, 11, 0, 2, 2, 2, 1, 0],
                    interface(0, 1, [2, 2, 1]),
                    vec![5, 0x24, 0, 0x10, 0x01],
                    vec![5, 0x24, 1, 0, 1],
                    vec![4, 0x24, 2, 2],
                    vec![5, 0x24, 6, 0, 1],
                    endpoint(0x83, 3, 8, 16),
                    interface(1, 2, [10, 0, 0]),
                    endpoint(0x01, 2, 64, 0),
                    endpoint(0x82, 2, 64, 0),
                ];
                ((0x0483, 0x5740, 0x0200), [0xef, 2, 1], 64, 2, rest, "Virtual COM Port")
            }
        };
        let rest: Vec<&[u8]> = rest.iter().map(Vec::as_slice).collect();
        let strings = ["crate".into(), name.into(), self.serial_number.clone()];
        Descriptors::new(ids, class, packet0, interfaces, &rest, Speed::Full, strings)
    }

    fn control(&mut self, setup: [u8; 8], data: &[u8]) -> Option<Vec<u8>> {
        let length = usize::from(u16::from_le_bytes([setup[6], setup[7]]));
        if setup[0] & 0x80 == 0 {
            // SET_LINE_CODING, which the PL2303 shares with the modem class.
            if setup[1] == 0x20 && setup[0] == 0x21 && data.len() == 7 {
                self.line_coding = data.to_vec();
            }
            return Some(Vec::new());
        }
        Some(match (self.chip, setup[1]) {
            (Chip::Ch340, 0x5f) => vec![0x31, 0x00],
            // Modem lines and line status: ready, nothing pending.
            (Chip::Ch340, 0x95) => vec![0x9f, 0xee],
            (Chip::Ftdi, 0x05) => vec![0x31, 0x60],
            (Chip::Ftdi, 0x0a) => vec![16],
            (Chip::Cp210x, 0xff) => vec![0x02; 1],
            (Chip::Cp210x, 0x08) => vec![0x30],
            (Chip::Pl2303 | Chip::CdcAcm, 0x21) => self.line_coding.clone(),
            _ => vec![0; length.min(64)],
        })
    }

    fn packet(&mut self, endpoint: u8, size: usize, now: Instant) -> Answer {
        self.advance(now);
        let (bulk, notify) = match self.chip {
            Chip::Ch340 | Chip::Cp210x => (0x82, 0x81),
            Chip::Ftdi => (0x81, 0),
            Chip::Pl2303 => (0x83, 0x81),
            Chip::CdcAcm => (0x82, 0x83),
        };
        if endpoint == notify {
            return Answer::Nak;
        }
        if endpoint != bulk {
            return Answer::Stall;
        }
        if self.chip == Chip::Ftdi {
            if self.received.is_empty() && now - self.reported < FTDI_LATENCY {
                return Answer::Nak;
            }
            self.reported = now;
            let mut packet = vec![0x01, 0x60];
            packet.extend(self.take(size - 2));
            return Answer::Data(packet);
        }
        if self.received.is_empty() && !self.empty {
            return Answer::Nak;
        }
        let packet = self.take(size);
        self.empty = packet.len() == size && self.received.is_empty();
        Answer::Data(packet)
    }

    fn write(&mut self, _endpoint: u8, data: &[u8], now: Instant) -> Option<usize> {
        if self.sent.is_empty() {
            self.moved = now;
        }
        let n = data.len().min(FIFO.saturating_sub(self.sent.len() + self.received.len()));
        self.sent.extend(&data[..n]);
        self.advance(now);
        Some(n)
    }

    fn next(&self, now: Instant) -> Option<Duration> {
        let line = (!self.sent.is_empty()).then_some(Duration::from_millis(1));
        let status = (self.chip == Chip::Ftdi).then(|| FTDI_LATENCY.saturating_sub(now - self.reported));
        line.into_iter().chain(status).min()
    }
}
