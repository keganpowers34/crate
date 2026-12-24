// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The server as a client sees it, over TCP, with emulated devices.
#![cfg(feature = "fake")]

use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate_usbip::fake::{Chip, Disk, Fake, Serial};
use crate_usbip::{Completion, Device, Pipes, Request, Server, server, wire};

struct Client {
    stream: TcpStream,
    devid: u32,
    seq: u32,
}

#[derive(Debug, PartialEq)]
struct Reply {
    command: u32,
    seq: u32,
    status: i32,
    actual: u32,
    data: Vec<u8>,
}

fn connect(server: &Server) -> TcpStream {
    let s = TcpStream::connect((Ipv4Addr::LOCALHOST, server.port())).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    s
}

fn import(server: &Server, busid: &str) -> Result<Client, u32> {
    let mut stream = connect(server);
    let mut b = wire::op_reply(wire::OP_REQ_IMPORT, 0);
    b.extend(busid.as_bytes());
    b.resize(8 + wire::BUSID, 0);
    stream.write_all(&b).unwrap();
    let mut h = [0; 8];
    stream.read_exact(&mut h).unwrap();
    assert_eq!(&h[..4], [1, 0x11, 0, 3]);
    let status = u32::from_be_bytes(h[4..].try_into().unwrap());
    if status != 0 {
        return Err(status);
    }
    let mut d = [0; wire::DEVICE];
    stream.read_exact(&mut d).unwrap();
    let n = |at: usize| u32::from_be_bytes(d[at..at + 4].try_into().unwrap());
    Ok(Client { stream, devid: n(288) << 16 | n(292), seq: 0 })
}

/// Imports a device a client before may not have quite let go of.
fn reimport(server: &Server, busid: &str) -> Client {
    let start = Instant::now();
    loop {
        match import(server, busid) {
            Ok(c) => return c,
            Err(_) if start.elapsed() < Duration::from_secs(15) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => panic!("{busid} not to be had: {e}"),
        }
    }
}

impl Client {
    fn raw(&mut self, words: [u32; 10], setup: [u8; 8], data: &[u8]) {
        let mut b: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
        b.extend(setup);
        b.extend(data);
        self.stream.write_all(&b).unwrap();
    }
    fn submit(&mut self, dir_in: bool, ep: u32, flags: u32, len: usize, setup: [u8; 8], data: &[u8]) -> u32 {
        self.seq += 1;
        let w = [1, self.seq, self.devid, u32::from(dir_in), ep, flags, len as u32, 0, u32::MAX, 0];
        self.raw(w, setup, data);
        self.seq
    }
    fn read(&mut self, ep: u32, len: usize) -> u32 {
        self.submit(true, ep, 0, len, [0; 8], &[])
    }
    fn write(&mut self, ep: u32, data: &[u8]) -> u32 {
        self.submit(false, ep, 0, data.len(), [0; 8], data)
    }
    fn unlink(&mut self, target: u32) -> u32 {
        self.seq += 1;
        self.raw([2, self.seq, self.devid, 0, 0, target, 0, 0, 0, 0], [0; 8], &[]);
        self.seq
    }
    fn control(&mut self, setup: [u8; 8], data: &[u8]) -> Reply {
        let len = usize::from(u16::from_le_bytes([setup[6], setup[7]]));
        self.submit(setup[0] & 0x80 != 0, 0, 0, len, setup, data);
        self.reply(setup[0] & 0x80 != 0)
    }
    fn try_reply(&mut self, read: impl Fn(u32) -> bool) -> std::io::Result<Reply> {
        let mut h = [0; 48];
        self.stream.read_exact(&mut h)?;
        let n = |at: usize| u32::from_be_bytes(h[at..at + 4].try_into().unwrap());
        let mut data = Vec::new();
        if n(0) == 3 && read(n(4)) {
            data.resize(n(24) as usize, 0);
            self.stream.read_exact(&mut data)?;
        }
        Ok(Reply { command: n(0), seq: n(4), status: n(20) as i32, actual: n(24), data })
    }
    fn reply(&mut self, read: bool) -> Reply {
        self.try_reply(|_| read).unwrap()
    }
    /// The server hung up.
    fn closed(&mut self) -> bool {
        let mut b = [0; 4096];
        loop {
            match self.stream.read(&mut b) {
                Ok(0) => return true,
                Ok(_) => {}
                Err(e) => return e.kind() == std::io::ErrorKind::ConnectionReset,
            }
        }
    }
}

fn fake(chip: Chip) -> (Arc<Pipes<Fake>>, crate_usbip::DeviceInfo) {
    let f = Fake::new(Serial::new(chip, "1", None), 16 << 10);
    let info = f.descriptors().info();
    (Arc::new(Pipes::new(f)), info)
}

fn with(chip: Chip) -> (Server, Arc<Pipes<Fake>>, u16) {
    let server = Server::new(0, |_| {}).unwrap();
    let (device, info) = fake(chip);
    let n = server.add(info, device.clone()).unwrap();
    (server, device, n)
}

#[test]
fn lists_and_imports_once() {
    let (server, _d, n) = with(Chip::CdcAcm);
    let (d2, i2) = fake(Chip::Ch340);
    server.add(i2, d2).unwrap();
    let mut s = connect(&server);
    s.write_all(&wire::op_reply(wire::OP_REQ_DEVLIST, 0)).unwrap();
    let mut all = Vec::new();
    s.read_to_end(&mut all).unwrap();
    assert_eq!(all.len(), 12 + 2 * wire::DEVICE + 4 * (2 + 1));
    assert_eq!(all[8..12], [0, 0, 0, 2]);
    let d = &all[12..];
    assert!(d[256..].starts_with(b"1-1\0"));
    assert_eq!(d[300..312], [0x04, 0x83, 0x57, 0x40, 2, 0, 0xef, 2, 1, 1, 1, 2]);
    assert_eq!(d[312..320], [2, 2, 1, 0, 10, 0, 0, 0]);

    let mut c = import(&server, "1-1").ok().unwrap();
    assert_eq!(c.devid, 1 << 16 | u32::from(n));
    assert_eq!(import(&server, "1-1").err(), Some(1));
    assert_eq!(import(&server, "9-9").err(), Some(1));
    let r = c.control([0x80, 6, 0, 1, 0, 0, 18, 0], &[]);
    assert_eq!((r.status, r.data.len(), r.data[1]), (0, 18, 1));
    let r = c.control([0x21, 0x20, 0, 0, 0, 0, 7, 0], &[0; 7]);
    assert_eq!((r.status, r.actual), (0, 7));
    drop(c);
    reimport(&server, "1-1");
}

#[test]
fn data_goes_round_and_unlink_ends_only_its_own_read() {
    for chip in [Chip::Ch340, Chip::CdcAcm] {
        let (server, device, _) = with(chip);
        let mut c = import(&server, "1-1").ok().unwrap();
        // Five reads: four are started, the last one waits.
        let reads: Vec<u32> = (0..5).map(|_| c.read(2, 256)).collect();
        for cancelled in [2, 4] {
            let u = c.unlink(reads[cancelled]);
            let r = c.reply(true);
            assert_eq!((r.command, r.seq, r.status), (4, u, -104));
        }
        // One that isn't there (any more).
        let u = c.unlink(reads[2]);
        let r = c.reply(true);
        assert_eq!((r.command, r.seq, r.status), (4, u, 0));
        let mut got = Vec::new();
        for (i, read) in [0, 1, 3].into_iter().enumerate() {
            let text = vec![i as u8 + 65; 9 + i];
            let w = c.write(if chip == Chip::CdcAcm { 1 } else { 2 }, &text);
            // Either may come first.
            for _ in 0..2 {
                let r = c.try_reply(|s| reads.contains(&s)).unwrap();
                assert_eq!((r.command, r.status), (3, 0));
                if r.seq == w {
                    assert_eq!(r.actual as usize, text.len());
                } else {
                    assert_eq!(r.seq, reads[read]);
                    got.push(r.data);
                }
            }
            assert_eq!(got[i], text);
        }
        assert!(device.backend().counts().1 > 0, "nothing was aborted");
    }
}

#[test]
fn a_client_that_leaves_leaves_nothing_behind() {
    let (server, device, _) = with(Chip::Ch340);
    for _ in 0..20 {
        let mut c = reimport(&server, "1-1");
        for _ in 0..8 {
            c.read(2, 64);
        }
        c.read(1, 8);
        c.control([0x80, 6, 0, 1, 0, 0, 18, 0], &[]);
    }
    let mut c = reimport(&server, "1-1");
    let r = c.read(2, 64);
    c.write(2, b"hello");
    let mut seen = 0;
    while seen < 2 {
        let x = c.try_reply(|s| s == r).unwrap();
        if x.seq == r {
            assert_eq!(x.data, b"hello");
        }
        seen += 1;
    }
    assert!(device.backend().counts().1 >= 20 * 5);
}

#[test]
fn unplug_ends_the_connection_and_a_replug_has_a_new_name() {
    let (server, device, n) = with(Chip::Pl2303);
    let mut c = import(&server, "1-1").ok().unwrap();
    c.read(3, 64);
    device.backend().pull();
    assert!(server.remove(n));
    assert!(c.closed());
    assert!(!server.remove(n));
    let (d, i) = fake(Chip::Pl2303);
    assert_eq!(server.add(i, d), Ok(2));
    assert_eq!(import(&server, "1-1").err(), Some(1));
    assert!(import(&server, "1-2").is_ok());
}

#[test]
fn a_disk_with_long_transfers_and_a_stall() {
    let server = Server::new(0, |_| {}).unwrap();
    let f = Fake::new(Disk::new(4 << 20), 16 << 10);
    let info = f.descriptors().info();
    server.add(info, Arc::new(Pipes::new(f))).unwrap();
    let mut c = import(&server, "1-1").ok().unwrap();
    let cbw = |tag: u8, len: u32, dir: u8, cmd: &[u8]| {
        let mut b = b"USBC".to_vec();
        b.extend([tag, 0, 0, 0]);
        b.extend(len.to_le_bytes());
        b.extend([dir, 0, cmd.len() as u8]);
        b.extend(cmd);
        b.resize(31, 0);
        b
    };
    let blocks = 1000u32;
    let len = blocks as usize * 512;
    let data: Vec<u8> = (0..len).map(|i| (i * 7 + i / 512) as u8).collect();
    let [h, l] = (blocks as u16).to_be_bytes();
    c.write(2, &cbw(1, len as u32, 0, &[0x2a, 0, 0, 0, 0, 9, 0, h, l, 0]));
    assert_eq!(c.reply(false).status, 0);
    c.write(2, &data);
    assert_eq!(c.reply(false).actual as usize, len);
    c.read(1, 13);
    assert_eq!(c.reply(true).data[12], 0);
    c.write(2, &cbw(2, len as u32, 0x80, &[0x28, 0, 0, 0, 0, 9, 0, h, l, 0]));
    c.reply(false);
    c.read(1, len);
    let r = c.reply(true);
    assert!(r.data == data, "{} of {len}", r.data.len());
    c.read(1, 13);
    assert_eq!(c.reply(true).data[12], 0);
    // A command it doesn't know: the read stalls until the halt is cleared.
    c.write(2, &cbw(3, 64, 0x80, &[0xaa]));
    c.reply(false);
    c.read(1, 64);
    assert_eq!(c.reply(true).status, -32);
    c.read(1, 13);
    assert_eq!(c.reply(true).status, -32);
    assert_eq!(c.control([2, 1, 0, 0, 0x81, 0, 0, 0], &[]).status, 0);
    c.read(1, 13);
    let r = c.reply(true);
    assert_eq!((r.status, r.data[12]), (0, 1));
}

/// A device that never ends anything, and one that answers with too much.
struct Bad {
    held: std::sync::Mutex<Vec<Completion>>,
    big: bool,
    cancels: AtomicUsize,
}

impl Device for Bad {
    fn submit(&self, _: u64, _: Request, done: Completion) {
        if self.big {
            done.read(crate_usbip::Status::Ok, vec![7; 1 << 20]);
        } else {
            self.held.lock().unwrap().push(done);
        }
    }
    fn cancel(&self, _: u64) {
        self.cancels.fetch_add(1, Ordering::SeqCst);
    }
}

fn bad(server: &Server, big: bool) -> Arc<Bad> {
    let d = Arc::new(Bad { held: Default::default(), big, cancels: AtomicUsize::new(0) });
    server.add(fake(Chip::Ch340).1, d.clone()).unwrap();
    d
}

#[test]
fn a_bad_device_can_neither_flood_nor_block_the_guest() {
    let server = Server::new(0, |_| {}).unwrap();
    bad(&server, true);
    let mut c = import(&server, "1-1").ok().unwrap();
    c.read(1, 64);
    let r = c.reply(true);
    assert_eq!((r.status, r.actual), (-75, 64));
    let silent = bad(&server, false);
    let mut c = import(&server, "1-2").ok().unwrap();
    let s = c.read(1, 64);
    let u = c.unlink(s);
    let start = Instant::now();
    let r = c.reply(true);
    assert_eq!((r.command, r.seq, r.status), (4, u, -104));
    assert!(start.elapsed() < Duration::from_secs(10));
    assert_eq!(silent.cancels.load(Ordering::SeqCst), 1);
    // Its late completion goes nowhere.
    silent.held.lock().unwrap().clear();
    let r = c.control([0, 5, 1, 0, 0, 0, 0, 0], &[]);
    assert_eq!(r.status, -22);
}

#[test]
fn limits_are_errors_and_nonsense_hangs_up() {
    let server = Server::new(0, |_| {}).unwrap();
    bad(&server, false);
    let mut c = import(&server, "1-1").ok().unwrap();
    // Too long, but skipped: the next command is understood.
    let long = server::MAX_TRANSFER + 1;
    c.write(1, &vec![0; long]);
    assert_eq!(c.reply(false).status, -12);
    c.submit(true, 16, 0, 1, [0; 8], &[]);
    assert_eq!(c.reply(false).status, -22);
    // An isochronous read of two packets.
    c.seq += 1;
    let (seq, devid) = (c.seq, c.devid);
    c.raw([1, seq, devid, 1, 1, 0, 64, 0, 2, 1], [0; 8], &[0; 32]);
    assert_eq!(c.reply(false).status, -38);
    let mut packets = [0; 32];
    c.stream.read_exact(&mut packets).unwrap();
    // Setup and header that contradict each other.
    c.submit(true, 0, 0, 8, [0x40, 1, 0, 0, 0, 0, 8, 0], &[]);
    assert_eq!(c.reply(false).status, -22);
    c.submit(false, 0, 0, 2, [0x40, 1, 0, 0, 0, 0, 8, 0], &[1, 2]);
    assert_eq!(c.reply(false).status, -22);
    // More than may be in flight.
    let per = server::MAX_TRANSFER;
    for _ in 0..server::MAX_IN_FLIGHT_BYTES / per {
        c.read(1, per);
    }
    let over = c.read(1, 1);
    let r = c.reply(false);
    assert_eq!((r.seq, r.status), (over, -12));
    drop(c);

    let devid = 1 << 16 | 1;
    let nonsense: [[u32; 10]; 7] = [
        [3, 1, devid, 0, 0, 0, 0, 0, 0, 0],
        [u32::MAX; 10],
        [1, 1, 99, 1, 1, 0, 8, 0, 0, 0],
        [2, 1, 99, 1, 1, 0, 8, 0, 0, 0],
        [1, 1, devid, 1, 1, 0, 0x8000_0000, 0, 0, 0],
        [1, 1, devid, 0, 1, 0, 0x7fff_ffff, 0, 0, 0],
        [1, 1, devid, 1, 1, 0, 8, 0, 100_000, 0],
    ];
    for words in nonsense {
        let mut c = reimport(&server, "1-1");
        c.raw(words, [0; 8], &[]);
        assert!(c.closed(), "{words:x?}");
    }
    // The same number twice.
    let mut c = reimport(&server, "1-1");
    c.read(1, 8);
    c.seq -= 1;
    c.read(1, 8);
    assert!(c.closed());
}

#[test]
fn tells_a_waiting_client_of_changes() {
    let server = Server::new(0, |_| {}).unwrap();
    let ask = |known: u32| {
        let mut s = connect(&server);
        let mut b = wire::op_reply(wire::OP_REQ_CHANGE, 0);
        b.extend(known.to_be_bytes());
        s.write_all(&b).unwrap();
        s
    };
    let answer = |mut s: TcpStream| {
        let mut b = [0; 12];
        s.read_exact(&mut b).unwrap();
        u32::from_be_bytes(b[8..].try_into().unwrap())
    };
    let waiting = ask(0);
    std::thread::sleep(Duration::from_millis(100));
    let (d, i) = fake(Chip::Ch340);
    server.add(i, d).unwrap();
    assert_eq!(answer(waiting), 1);
    assert_eq!(answer(ask(0)), 1);
    let c = import(&server, "1-1").ok().unwrap();
    let waiting = ask(1);
    drop(c);
    assert_eq!(answer(waiting), 2);
    let start = Instant::now();
    let waiting = ask(2);
    std::thread::sleep(Duration::from_millis(100));
    drop(server);
    assert_eq!(answer(waiting), 2);
    assert!(start.elapsed() < Duration::from_secs(5));
}

/// Ends a transfer as done when it is told to cancel it: the result is not
/// lost, and the unlink learns that it came too late.
struct Late(std::sync::Mutex<Vec<(u64, Completion)>>);

impl Device for Late {
    fn submit(&self, id: u64, _: Request, done: Completion) {
        self.0.lock().unwrap().push((id, done));
    }
    fn cancel(&self, id: u64) {
        let mut held = self.0.lock().unwrap();
        if let Some(at) = held.iter().position(|h| h.0 == id) {
            held.remove(at).1.read(crate_usbip::Status::Ok, b"late".to_vec());
        }
    }
}

#[test]
fn a_transfer_done_before_its_unlink_is_answered_first() {
    let server = Server::new(0, |_| {}).unwrap();
    server.add(fake(Chip::Ch340).1, Arc::new(Late(Default::default()))).unwrap();
    let mut c = import(&server, "1-1").ok().unwrap();
    let r = c.read(2, 64);
    let u = c.unlink(r);
    let x = c.reply(true);
    assert_eq!((x.command, x.seq, x.status, x.data), (3, r, 0, b"late".to_vec()));
    let x = c.reply(true);
    assert_eq!((x.command, x.seq, x.status), (4, u, 0));
}

/// Random commands, valid or nearly, with random devices: the server lives.
#[test]
fn survives_random_clients() {
    let server = Server::new(0, |_| {}).unwrap();
    for chip in [Chip::Ch340, Chip::Ftdi, Chip::Cp210x, Chip::CdcAcm] {
        let (d, i) = fake(chip);
        server.add(i, d).unwrap();
    }
    let rounds: u32 = std::env::var("ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(150);
    std::thread::scope(|scope| {
        for t in 0..4u32 {
            let server = &server;
            scope.spawn(move || {
                let mut x = 0x9e37_79b9u32.wrapping_mul(t + 1);
                let mut rnd = move || {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    x
                };
                for _ in 0..rounds {
                    let mut c = reimport(server, &format!("1-{}", t + 1));
                    let mut drain = c.stream.try_clone().unwrap();
                    let d = std::thread::spawn(move || {
                        let mut b = [0; 65536];
                        while drain.read(&mut b).is_ok_and(|n| n > 0) {}
                    });
                    for _ in 0..rnd() % 60 {
                        c.seq += 1;
                        let len = rnd() % 700;
                        let dir = rnd() % 2;
                        let mut w = [1, c.seq, c.devid, dir, rnd() % 5, rnd() & 0x41, len, 0, u32::MAX, 0];
                        let mut setup = [0u8; 8];
                        setup[..4].copy_from_slice(&rnd().to_le_bytes());
                        setup[4..].copy_from_slice(&(rnd() & 0x03ff_00ff).to_le_bytes());
                        if rnd() % 3 == 0 {
                            w = [2, c.seq, c.devid, 0, 0, c.seq.saturating_sub(rnd() % 20), 0, 0, 0, 0];
                        }
                        if rnd() % 97 == 0 {
                            w[(rnd() % 10) as usize] = rnd();
                        }
                        let mut b: Vec<u8> = w.iter().flat_map(|w| w.to_be_bytes()).collect();
                        b.extend(setup);
                        if w[0] == 1 && dir == 0 {
                            b.resize(b.len() + len as usize, 0x55);
                        }
                        if c.stream.write_all(&b).is_err() {
                            break;
                        }
                    }
                    let _ = c.stream.shutdown(std::net::Shutdown::Both);
                    d.join().unwrap();
                }
            });
        }
    });
    let start = Instant::now();
    let mut c = reimport(&server, "1-1");
    let r = c.control([0x80, 6, 0, 1, 0, 0, 18, 0], &[]);
    assert_eq!((r.status, r.data.len()), (0, 18));
    drop(c);
    drop(server);
    assert!(start.elapsed() < Duration::from_secs(5));
}

/// Data that fills its last packet ends a longer read all the same.
#[test]
fn a_full_last_packet_ends_a_read() {
    let (server, _d, _) = with(Chip::CdcAcm);
    let mut c = import(&server, "1-1").ok().unwrap();
    for size in [64, 128, 192] {
        c.write(1, &vec![9; size]);
        c.reply(false);
        c.read(2, 256);
        assert_eq!(c.reply(true).data.len(), size);
    }
}
