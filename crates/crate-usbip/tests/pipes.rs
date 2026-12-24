// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Cancels on top of a USB stack that can only abort a whole pipe: nothing is
//! lost, doubled or out of order.

use std::collections::VecDeque;
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};

use crate_usbip::{Buffer, Completion, Device, Pipe, PipeDone, Pipes, Request, Status};

const MAX: usize = 64;
const PACKET: usize = 16;

/// A device with a stream of numbered bytes to read, and a log of what was
/// written. Its transfers move only when the test says so.
#[derive(Default)]
struct Bus {
    reads: VecDeque<(Request, PipeDone, Vec<u8>)>,
    writes: VecDeque<(Request, PipeDone, usize)>,
    next: u32,
    written: Vec<u8>,
    empty: usize,
}

#[derive(Clone, Default)]
struct Slow(Arc<Mutex<Bus>>);

impl Slow {
    fn read_packet(&self, len: usize) {
        let mut b = self.0.lock().unwrap();
        let Some((r, _, got)) = b.reads.front() else { return };
        let (Request::Read { length, .. }, had) = (r.clone(), got.len()) else { unreachable!() };
        let len = len.min(length - had);
        let data: Vec<u8> = (0..len as u32).map(|i| (b.next + i) as u8).collect();
        b.next += len as u32;
        let front = b.reads.front_mut().unwrap();
        front.2.extend(data);
        if len < PACKET || front.2.len() >= length {
            let (_, done, got) = b.reads.pop_front().unwrap();
            drop(b);
            done.read(Status::Ok, got);
        }
    }
    fn write_packet(&self) {
        let mut b = self.0.lock().unwrap();
        let Some((r, _, at)) = b.writes.front() else { return };
        let (Request::Write { data, .. }, at) = (r.clone(), *at) else { unreachable!() };
        let n = (data.len() - at).min(PACKET);
        b.written.extend(&data[at..at + n]);
        b.empty += usize::from(data.is_empty());
        b.writes.front_mut().unwrap().2 += n;
        if at + n == data.len() {
            let (_, done, _) = b.writes.pop_front().unwrap();
            drop(b);
            done.wrote(Status::Ok, data.len());
        }
    }
}

impl Pipe for Slow {
    fn max_length(&self) -> usize {
        MAX
    }
    fn packet(&self, _: u8) -> usize {
        PACKET
    }
    fn start(&self, _: usize, request: Request, done: PipeDone) {
        let mut b = self.0.lock().unwrap();
        match request {
            Request::Write { .. } => b.writes.push_back((request, done, 0)),
            _ => b.reads.push_back((request, done, Vec::new())),
        }
    }
    fn abort(&self, pipe: u8) {
        let mut b = self.0.lock().unwrap();
        if pipe & 0x80 != 0 {
            let all = std::mem::take(&mut b.reads);
            drop(b);
            all.into_iter().for_each(|(_, d, got)| d.read(Status::Cancelled, got));
        } else {
            let all = std::mem::take(&mut b.writes);
            drop(b);
            all.into_iter().for_each(|(_, d, n)| d.wrote(Status::Cancelled, n));
        }
    }
}

type End = (u64, Status, usize, Vec<u8>);

fn submit(p: &Pipes<Slow>, id: u64, r: Request, tx: &Sender<End>) {
    let tx = tx.clone();
    p.submit(id, r, Completion::new(move |s, n, d| tx.send((id, s, n, d)).unwrap()));
}

#[test]
fn random_cancels_lose_nothing() {
    for seed in 1..400u32 {
        let mut x = seed.wrapping_mul(0x9e37_79b9);
        let mut rnd = |n: u32| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x % n
        };
        let bus = Slow::default();
        let p = Pipes::new(bus.clone());
        let (tx, rx) = channel();
        let (mut id, mut live, mut sent) = (0u64, Vec::new(), Vec::<(u64, Vec<u8>)>::new());
        let mut byte = 0u8;
        for _ in 0..300 {
            match rnd(6) {
                0 => {
                    id += 1;
                    let length = (1 + rnd(12) as usize) * PACKET;
                    submit(&p, id, Request::Read { endpoint: 0x81, length }, &tx);
                    live.push(id);
                }
                1 => {
                    id += 1;
                    let data: Vec<u8> = (0..rnd(150)).map(|_| { byte = byte.wrapping_add(1); byte }).collect();
                    sent.push((id, data.clone()));
                    submit(&p, id, Request::Write { endpoint: 1, data: Buffer::new(data), zero_packet: rnd(2) == 0 }, &tx);
                    live.push(id);
                }
                2 if !live.is_empty() => p.cancel(live[rnd(live.len() as u32) as usize]),
                3 => bus.read_packet(rnd(PACKET as u32) as usize),
                4 => bus.read_packet(PACKET),
                _ => bus.write_packet(),
            }
        }
        while !bus.0.lock().unwrap().writes.is_empty() {
            bus.write_packet();
        }
        while !bus.0.lock().unwrap().reads.is_empty() {
            bus.read_packet(PACKET);
        }
        drop(p);
        drop(tx);
        let ends: Vec<End> = rx.iter().collect();
        let mut ids: Vec<u64> = ends.iter().map(|e| e.0).collect();
        ids.sort_unstable();
        assert_eq!(ids, (1..=id).collect::<Vec<_>>(), "seed {seed}: each ends once");
        // What was read, in the order it was handed over, is what was sent.
        let read: Vec<u8> = ends.iter().flat_map(|e| e.3.clone()).collect();
        let b = bus.0.lock().unwrap();
        assert_eq!(read.len(), b.next as usize, "seed {seed}");
        assert!(read.iter().enumerate().all(|(i, v)| *v == i as u8), "seed {seed}");
        // What each write says it wrote is what arrived.
        let mut want: Vec<u8> = Vec::new();
        for (id, data) in &sent {
            let e = ends.iter().find(|e| e.0 == *id).unwrap();
            assert!(e.1 != Status::Ok || e.2 == data.len(), "seed {seed}");
            want.extend(&data[..e.2]);
        }
        assert_eq!(want, b.written, "seed {seed}");
    }
}

#[test]
fn an_empty_packet_follows_only_full_ones() {
    for (len, empty) in [(PACKET, 1), (PACKET + 1, 0), (MAX, 1), (3 * MAX, 1), (3 * MAX + 5, 0)] {
        let bus = Slow::default();
        let p = Pipes::new(bus.clone());
        let (tx, rx) = channel();
        let data = Buffer::new(vec![1; len]);
        submit(&p, 1, Request::Write { endpoint: 1, data, zero_packet: true }, &tx);
        while rx.try_recv().map_err(|_| bus.write_packet()).is_err() {}
        assert_eq!(bus.0.lock().unwrap().empty, empty, "{len}");
    }
}
