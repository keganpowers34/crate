// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A virtio block device (VIRTIO 1.2, section 5.2) on a [`BlockBackend`]: one
//! request queue, 512-byte sectors, reads, writes, flushes and the device ID.
//!
//! Reads and writes run on the vCPU that notifies the queue, reading and
//! writing guest memory in place: they mostly meet the host's page cache, and
//! handing them to a thread would cost more than they do.
//!
//! A flush waits for the storage itself, for milliseconds, so it runs on the
//! disk's own thread (`crate-blk`). On the vCPU it would hold more than that
//! CPU: every other CPU that touched the disk's registers would wait for the
//! transport's lock, and every TLB invalidation another CPU broadcasts would
//! wait for this one to leave guest code. Requests may complete in any order,
//! and a flush only promises that writes completed before it was made are
//! durable: those are all in the file by the time the flush begins. Neither
//! APFS nor ext4 holds up reads and writes of a file during its fsync.
//!
//! `CRATE_BLK_THREAD=0` flushes on the vCPU instead. Every 10 s of use the log
//! gets a line of counts and longest times (`CRATE_BLK_STATS=0`: none).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate_core::block::BlockBackend;
use crate_core::memory::GuestMemory;
use crate_core::{info, warn};

use super::queue::{Chain, Descriptor};
use super::{
    Activation, F_INDIRECT_DESC, F_VERSION_1, ID_BLOCK, Interrupt, Queue, VirtioDevice,
    read_config_bytes,
};

const F_SEG_MAX: u64 = 1 << 2;
const F_RO: u64 = 1 << 5;
const F_FLUSH: u64 = 1 << 9;

const T_IN: u32 = 0;
const T_OUT: u32 = 1;
const T_FLUSH: u32 = 4;
const T_GET_ID: u32 = 8;

const S_OK: u8 = 0;
const S_IOERR: u8 = 1;
const S_UNSUPP: u8 = 2;

const SECTOR: u64 = 512;
const QUEUE_SIZE: u16 = 256;
const HEADER: u64 = 16;
const ID_LEN: usize = 20;

const STATS_EVERY: Duration = Duration::from_secs(10);

/// The queue while the driver has the device running. Taken for moments only,
/// never across an access to the disk.
struct Ring {
    queue: Queue,
    interrupt: Arc<Interrupt>,
}

impl Ring {
    /// Returns a request to the driver.
    fn complete(&mut self, head: u16, written: u32) {
        if self.queue.add_used(head, written).is_ok() && self.queue.needs_interrupt() {
            self.interrupt.signal_used();
        }
    }
}

/// A flush the disk's thread is to do, and where its status goes.
struct Flush {
    head: u16,
    status_at: u64,
}

#[derive(Default)]
struct Work {
    flushes: VecDeque<Flush>,
    /// The thread is flushing, or returning what it flushed.
    busy: bool,
    exit: bool,
}

/// What the vCPUs and the disk's thread share.
struct Shared {
    disk: Arc<dyn BlockBackend>,
    name: String,
    ring: Mutex<Option<Ring>>,
    work: Mutex<Work>,
    wake: Condvar,
    idle: Condvar,
    stats: Stats,
}

impl Shared {
    fn flush(&self) -> u8 {
        let start = Instant::now();
        let status = match self.disk.flush() {
            Ok(()) => S_OK,
            Err(e) => {
                warn!("virtio-blk: flush failed: {e}");
                S_IOERR
            }
        };
        self.stats.flushes.add(0, start.elapsed());
        status
    }

    /// The disk's thread.
    fn serve(&self) {
        loop {
            let flush = {
                let mut work = self.work.lock().unwrap();
                loop {
                    if work.exit {
                        return;
                    }
                    if let Some(f) = work.flushes.pop_front() {
                        work.busy = true;
                        break f;
                    }
                    work = self.wake.wait(work).unwrap();
                }
            };
            let status = self.flush();
            // `reset` waits for `busy` to clear before it lets go of the ring,
            // so this is still the ring the flush came from.
            if let Some(ring) = self.ring.lock().unwrap().as_mut() {
                let written = ring.queue.memory().write(flush.status_at, &[status]);
                ring.complete(flush.head, written.is_ok() as u32);
            }
            self.work.lock().unwrap().busy = false;
            self.idle.notify_all();
            self.stats.log(&self.name);
        }
    }

    /// Forgets the flushes not begun, which the driver no longer waits for,
    /// and waits for the one under way: after it nothing touches the ring.
    fn quiesce(&self) {
        let mut work = self.work.lock().unwrap();
        work.flushes.clear();
        while work.busy {
            work = self.idle.wait(work).unwrap();
        }
    }
}

/// How many requests of a kind, their bytes and the longest in microseconds,
/// since the last line in the log.
#[derive(Default)]
struct Kind {
    count: AtomicU64,
    bytes: AtomicU64,
    total_us: AtomicU64,
    longest_us: AtomicU64,
}

impl Kind {
    fn add(&self, bytes: u64, took: Duration) {
        let us = took.as_micros() as u64;
        self.count.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
        self.total_us.fetch_add(us, Ordering::Relaxed);
        self.longest_us.fetch_max(us, Ordering::Relaxed);
    }

    /// (count, MB, average ms, longest ms), starting again from nothing.
    fn take(&self) -> (u64, f64, f64, f64) {
        let n = self.count.swap(0, Ordering::Relaxed);
        let bytes = self.bytes.swap(0, Ordering::Relaxed);
        let total = self.total_us.swap(0, Ordering::Relaxed);
        let longest = self.longest_us.swap(0, Ordering::Relaxed);
        let average = total as f64 / n.max(1) as f64;
        (n, bytes as f64 / 1e6, average / 1e3, longest as f64 / 1e3)
    }
}

struct Stats {
    reads: Kind,
    writes: Kind,
    flushes: Kind,
    /// When the last line was logged; `None` if none are wanted.
    logged: Option<Mutex<Instant>>,
}

impl Stats {
    fn new() -> Self {
        let off = std::env::var("CRATE_BLK_STATS").is_ok_and(|v| v.trim() == "0");
        Stats {
            reads: Kind::default(),
            writes: Kind::default(),
            flushes: Kind::default(),
            logged: (!off).then(|| Mutex::new(Instant::now())),
        }
    }

    /// Logs a line if one is due. A CPU that finds another at it goes on.
    fn log(&self, name: &str) {
        let Some(mut logged) = self.logged.as_ref().and_then(|l| l.try_lock().ok()) else {
            return;
        };
        let since = logged.elapsed();
        if since < STATS_EVERY {
            return;
        }
        *logged = Instant::now();
        drop(logged);
        let (reads, read_mb, _, read_max) = self.reads.take();
        let (writes, write_mb, _, write_max) = self.writes.take();
        let (flushes, _, flush_avg, flush_max) = self.flushes.take();
        info!(
            "virtio-blk: {name}: last {:.1} s: {flushes} flushes avg {flush_avg:.2} \
             longest {flush_max:.2} ms; {reads} reads {read_mb:.2} MB longest {read_max:.2} ms; \
             {writes} writes {write_mb:.2} MB longest {write_max:.2} ms",
            since.as_secs_f64()
        );
    }
}

pub struct Block {
    shared: Arc<Shared>,
    id: [u8; ID_LEN],
    /// Does the flushes; without one they are done on the vCPU.
    thread: Option<JoinHandle<()>>,
}

impl Block {
    /// `id` is what the guest reads as the device's serial number
    /// (/sys/block/vda/serial), up to 20 bytes.
    pub fn new(disk: Arc<dyn BlockBackend>, id: &str) -> Self {
        let threaded = !std::env::var("CRATE_BLK_THREAD").is_ok_and(|v| v.trim() == "0");
        Self::with_thread(disk, id, threaded)
    }

    fn with_thread(disk: Arc<dyn BlockBackend>, id: &str, threaded: bool) -> Self {
        let mut bytes = [0; ID_LEN];
        let n = id.len().min(ID_LEN);
        bytes[..n].copy_from_slice(&id.as_bytes()[..n]);
        let shared = Arc::new(Shared {
            disk,
            name: id.to_string(),
            ring: Mutex::new(None),
            work: Mutex::new(Work::default()),
            wake: Condvar::new(),
            idle: Condvar::new(),
            stats: Stats::new(),
        });
        let theirs = shared.clone();
        let thread = threaded
            .then(|| {
                std::thread::Builder::new()
                    .name("crate-blk".into())
                    .spawn(move || theirs.serve())
                    .inspect_err(|e| warn!("virtio-blk: no thread for {id}'s flushes: {e}"))
                    .ok()
            })
            .flatten();
        Block {
            shared,
            id: bytes,
            thread,
        }
    }

    fn sectors(&self) -> u64 {
        self.shared.disk.len() / SECTOR
    }

    /// Runs one request; returns how many bytes it wrote into the chain, or
    /// `None` if the disk's thread will return it.
    fn process(&self, memory: &GuestMemory, chain: &Chain) -> Option<u32> {
        let readable: Vec<Descriptor> = chain.readable().copied().collect();
        let writable: Vec<Descriptor> = chain.writable().copied().collect();
        let Some(status_at) = last_byte(&writable) else {
            warn!("virtio-blk: a request with nowhere to put its status");
            return Some(0);
        };
        let mut header = [0u8; HEADER as usize];
        let header_ok = chain.read_all(memory, HEADER as usize).is_ok_and(|h| {
            let ok = h.len() == HEADER as usize;
            header[..h.len()].copy_from_slice(&h);
            ok
        });
        let (status, written) = if header_ok {
            let kind = u32::from_le_bytes(header[0..4].try_into().unwrap());
            let sector = u64::from_le_bytes(header[8..16].try_into().unwrap());
            if kind == T_FLUSH && self.thread.is_some() {
                let head = chain.head;
                let mut work = self.shared.work.lock().unwrap();
                work.flushes.push_back(Flush { head, status_at });
                drop(work);
                self.shared.wake.notify_one();
                return None;
            }
            self.run(memory, kind, sector, &readable, &writable)
        } else {
            (S_IOERR, 0)
        };
        if memory.write(status_at, &[status]).is_err() {
            return Some(0);
        }
        Some(written + 1)
    }

    fn run(
        &self,
        memory: &GuestMemory,
        kind: u32,
        sector: u64,
        readable: &[Descriptor],
        writable: &[Descriptor],
    ) -> (u8, u32) {
        match kind {
            T_IN => {
                let data = trim(writable, 0, 1);
                match self.transfer(memory, sector, &data, false) {
                    Ok(n) => (S_OK, n as u32),
                    Err(()) => (S_IOERR, 0),
                }
            }
            T_OUT if self.shared.disk.read_only() => (S_IOERR, 0),
            T_OUT => {
                let data = trim(readable, HEADER, 0);
                match self.transfer(memory, sector, &data, true) {
                    Ok(_) => (S_OK, 0),
                    Err(()) => (S_IOERR, 0),
                }
            }
            T_FLUSH => (self.shared.flush(), 0),
            T_GET_ID => {
                let data = trim(writable, 0, 1);
                let chain = Chain {
                    head: 0,
                    descriptors: data,
                };
                match chain.write_all(memory, &self.id) {
                    Ok(n) => (S_OK, n as u32),
                    Err(_) => (S_IOERR, 0),
                }
            }
            _ => (S_UNSUPP, 0),
        }
    }

    /// Moves the bytes of `buffers` to or from the disk from `sector`.
    fn transfer(
        &self,
        memory: &GuestMemory,
        sector: u64,
        buffers: &[Descriptor],
        write: bool,
    ) -> Result<u64, ()> {
        let disk = &self.shared.disk;
        let began = Instant::now();
        let total: u64 = buffers.iter().map(|d| d.len as u64).sum();
        let start = sector.checked_mul(SECTOR).ok_or(())?;
        if start.checked_add(total).is_none_or(|end| end > disk.len()) {
            warn!("virtio-blk: request past the end of the disk (sector {sector}, {total} bytes)");
            return Err(());
        }
        let mut offset = start;
        for d in buffers {
            let len = d.len as u64;
            let host = memory.host_range(d.addr, len).map_err(|_| ())?;
            // SAFETY: host_range checked that the span lies in guest RAM, which
            // outlives this call. The guest may touch these bytes meanwhile, as
            // it could during a real device's DMA; they are only copied.
            let buf = unsafe { std::slice::from_raw_parts_mut(host, len as usize) };
            let result = if write {
                disk.write_at(buf, offset)
            } else {
                disk.read_at(buf, offset)
            };
            if let Err(e) = result {
                warn!(
                    "virtio-blk: {} at {offset:#x} failed: {e}",
                    if write { "write" } else { "read" }
                );
                return Err(());
            }
            offset += len;
        }
        let stats = &self.shared.stats;
        let kind = if write { &stats.writes } else { &stats.reads };
        kind.add(total, began.elapsed());
        Ok(total)
    }
}

/// The guest address of the last byte of `buffers`.
fn last_byte(buffers: &[Descriptor]) -> Option<u64> {
    let last = buffers.iter().rev().find(|d| d.len > 0)?;
    Some(last.addr + last.len as u64 - 1)
}

/// `buffers` without the first `front` and last `back` bytes.
fn trim(buffers: &[Descriptor], front: u64, back: u64) -> Vec<Descriptor> {
    let total: u64 = buffers.iter().map(|d| d.len as u64).sum();
    let end = total.saturating_sub(back);
    let mut out = Vec::new();
    let mut at = 0u64;
    for d in buffers {
        let (lo, hi) = (at, at + d.len as u64);
        at = hi;
        let start = lo.max(front);
        let stop = hi.min(end);
        if start < stop {
            out.push(Descriptor {
                addr: d.addr + (start - lo),
                len: (stop - start) as u32,
                writable: d.writable,
            });
        }
    }
    out
}

impl VirtioDevice for Block {
    fn device_id(&self) -> u32 {
        ID_BLOCK
    }

    fn features(&self) -> u64 {
        let ro = if self.shared.disk.read_only() {
            F_RO
        } else {
            0
        };
        F_VERSION_1 | F_INDIRECT_DESC | F_SEG_MAX | F_FLUSH | ro
    }

    fn queue_max_sizes(&self) -> &[u16] {
        &[QUEUE_SIZE]
    }

    fn read_config(&self, offset: u64, data: &mut [u8]) {
        // capacity, size_max, seg_max.
        let mut config = [0u8; 16];
        config[0..8].copy_from_slice(&self.sectors().to_le_bytes());
        config[12..16].copy_from_slice(&(QUEUE_SIZE as u32 - 2).to_le_bytes());
        read_config_bytes(&config, offset, data);
    }

    fn activate(&mut self, mut activation: Activation) {
        *self.shared.ring.lock().unwrap() = Some(Ring {
            queue: activation.queues.remove(0),
            interrupt: activation.interrupt,
        });
    }

    fn notify(&mut self, index: u16) {
        if index != 0 {
            return;
        }
        // The ring is only taken around `pop` and `complete`, so the disk's
        // thread can return a flush while a request runs here.
        let mut used = false;
        loop {
            let next = match self.shared.ring.lock().unwrap().as_mut() {
                None => return,
                Some(ring) => ring.queue.pop().map(|c| (c, ring.queue.memory().clone())),
            };
            let (chain, memory) = match next {
                Ok((Some(chain), memory)) => (chain, memory),
                Ok((None, _)) => break,
                Err(e) => {
                    warn!("virtio-blk: {e}");
                    break;
                }
            };
            if let Some(written) = self.process(&memory, &chain) {
                let mut ring = self.shared.ring.lock().unwrap();
                let Some(ring) = ring.as_mut() else { return };
                if ring.queue.add_used(chain.head, written).is_err() {
                    break;
                }
                used = true;
            }
        }
        if used {
            // One interrupt for everything done here.
            if let Some(ring) = self.shared.ring.lock().unwrap().as_ref() {
                if ring.queue.needs_interrupt() {
                    ring.interrupt.signal_used();
                }
            }
        }
        self.shared.stats.log(&self.shared.name);
    }

    fn reset(&mut self) {
        // The driver may reuse the ring's memory once this returns.
        self.shared.quiesce();
        *self.shared.ring.lock().unwrap() = None;
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        self.shared.quiesce();
        self.shared.work.lock().unwrap().exit = true;
        self.shared.wake.notify_one();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::queue::testing::*;
    use super::*;
    use crate_core::block::MemoryDisk;
    use crate_core::irq::{IrqLine, LevelRecorder};
    use std::time::{Duration, Instant};

    fn block(disk: Vec<u8>) -> (Block, Driver, Arc<GuestMemory>, Arc<LevelRecorder>) {
        let memory = memory();
        let chip = Arc::new(LevelRecorder::default());
        let mut dev = Block::new(Arc::new(MemoryDisk::new(disk)), "crate-test-disk");
        dev.activate(Activation {
            memory: memory.clone(),
            queues: vec![Queue::new(memory.clone(), config(16))],
            interrupt: Interrupt::new(IrqLine::new(chip.clone(), 0)),
            features: dev.features(),
        });
        (dev, Driver::new(memory.clone(), 16), memory, chip)
    }

    fn header(memory: &GuestMemory, at: u64, kind: u32, sector: u64) {
        memory.write_u32(at, kind).unwrap();
        memory.write_u32(at + 4, 0).unwrap();
        memory.write_u64(at + 8, sector).unwrap();
    }

    fn status(memory: &GuestMemory, at: u64) -> u8 {
        let mut s = [0xff];
        memory.read(at, &mut s).unwrap();
        s[0]
    }

    #[test]
    fn reports_capacity_and_segments() {
        let (dev, ..) = block(vec![0; 4096]);
        let mut cap = [0; 8];
        dev.read_config(0, &mut cap);
        assert_eq!(u64::from_le_bytes(cap), 8);
        let mut seg = [0; 4];
        dev.read_config(12, &mut seg);
        assert_eq!(u32::from_le_bytes(seg), 254);
        assert_eq!(dev.features() & F_RO, 0);
    }

    #[test]
    fn reads_sectors_across_buffers() {
        let disk: Vec<u8> = (0..4096u32).map(|i| (i / 512) as u8 + 1).collect();
        let (mut dev, mut driver, memory, chip) = block(disk);
        header(&memory, DATA, T_IN, 2);
        // Header and status in one chain with the data split in two buffers.
        let head = driver.offer(&[
            (DATA, 16, false),
            (DATA + 0x1000, 512, true),
            (DATA + 0x2000, 512, true),
            (DATA + 0x3000, 1, true),
        ]);
        dev.notify(0);
        assert_eq!(driver.take_used(), Some((head, 1025)));
        assert_eq!(status(&memory, DATA + 0x3000), S_OK);
        let mut a = [0; 512];
        memory.read(DATA + 0x1000, &mut a).unwrap();
        assert!(a.iter().all(|&b| b == 3));
        memory.read(DATA + 0x2000, &mut a).unwrap();
        assert!(a.iter().all(|&b| b == 4));
        assert!(chip.level(0));
    }

    #[test]
    fn writes_sectors_and_flushes() {
        let (mut dev, mut driver, memory, _) = block(vec![0; 4096]);
        header(&memory, DATA, T_OUT, 1);
        memory.write(DATA + 16, &[0xab; 512]).unwrap();
        // Header and data in one buffer, as some drivers lay it out.
        driver.offer(&[(DATA, 16 + 512, false), (DATA + 0x3000, 1, true)]);
        header(&memory, DATA + 0x4000, T_FLUSH, 0);
        driver.offer(&[(DATA + 0x4000, 16, false), (DATA + 0x3001, 1, true)]);
        dev.notify(0);
        assert_eq!(driver.take_used().unwrap().1, 1);
        assert_eq!(wait_used(&mut driver).1, 1);
        assert_eq!(status(&memory, DATA + 0x3000), S_OK);
        assert_eq!(status(&memory, DATA + 0x3001), S_OK);
        let mut back = [0; 4];
        dev.shared.disk.read_at(&mut back, 510).unwrap();
        assert_eq!(back, [0, 0, 0xab, 0xab]);
    }

    /// A disk whose flush takes until `open` (or 2 s), and which notes what
    /// was done to it in which order.
    struct GatedDisk {
        data: MemoryDisk,
        open: std::sync::Mutex<bool>,
        opened: std::sync::Condvar,
        done: std::sync::Mutex<Vec<&'static str>>,
    }

    impl GatedDisk {
        fn new() -> Arc<Self> {
            Arc::new(GatedDisk {
                data: MemoryDisk::new(vec![5; 4096]),
                open: std::sync::Mutex::new(false),
                opened: std::sync::Condvar::new(),
                done: std::sync::Mutex::new(Vec::new()),
            })
        }
        fn release(&self) {
            *self.open.lock().unwrap() = true;
            self.opened.notify_all();
        }
        fn done(&self) -> Vec<&'static str> {
            self.done.lock().unwrap().clone()
        }
    }

    impl BlockBackend for GatedDisk {
        fn len(&self) -> u64 {
            self.data.len()
        }
        fn read_only(&self) -> bool {
            false
        }
        fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
            self.done.lock().unwrap().push("read");
            self.data.read_at(buf, offset)
        }
        fn write_at(&self, buf: &[u8], offset: u64) -> std::io::Result<()> {
            self.done.lock().unwrap().push("write");
            self.data.write_at(buf, offset)
        }
        fn flush(&self) -> std::io::Result<()> {
            self.done.lock().unwrap().push("flush begins");
            let open = self.open.lock().unwrap();
            let _open = self
                .opened
                .wait_timeout_while(open, Duration::from_secs(2), |o| !*o)
                .unwrap();
            self.done.lock().unwrap().push("flush ends");
            Ok(())
        }
    }

    fn gated() -> (
        Block,
        Driver,
        Arc<GuestMemory>,
        Arc<LevelRecorder>,
        Arc<GatedDisk>,
    ) {
        let memory = memory();
        let chip = Arc::new(LevelRecorder::default());
        let disk = GatedDisk::new();
        let mut dev = Block::new(disk.clone(), "gated");
        dev.activate(Activation {
            memory: memory.clone(),
            queues: vec![Queue::new(memory.clone(), config(16))],
            interrupt: Interrupt::new(IrqLine::new(chip.clone(), 0)),
            features: dev.features(),
        });
        let driver = Driver::new(memory.clone(), 16);
        (dev, driver, memory, chip, disk)
    }

    /// The next used entry, waiting for the disk's thread to return it.
    fn wait_used(driver: &mut Driver) -> (u16, u32) {
        let end = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(used) = driver.take_used() {
                return used;
            }
            assert!(Instant::now() < end, "the request never came back");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn offer_flush(driver: &mut Driver, memory: &GuestMemory, at: u64) -> u16 {
        header(memory, at, T_FLUSH, 0);
        driver.offer(&[(at, 16, false), (at + 0x20, 1, true)])
    }

    #[test]
    fn a_flush_does_not_hold_the_cpu_or_other_reads() {
        let (mut dev, mut driver, memory, chip, disk) = gated();
        let flush = offer_flush(&mut driver, &memory, DATA);
        let start = Instant::now();
        dev.notify(0);
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "notify waited for the flush"
        );
        assert_eq!(driver.take_used(), None);
        // A read made meanwhile is served at once.
        header(&memory, DATA + 0x100, T_IN, 1);
        let read = driver.offer(&[
            (DATA + 0x100, 16, false),
            (DATA + 0x1000, 512, true),
            (DATA + 0x3000, 1, true),
        ]);
        dev.notify(0);
        assert_eq!(driver.take_used(), Some((read, 513)));
        assert_eq!(status(&memory, DATA + 0x3000), S_OK);
        assert!(!disk.done().contains(&"flush ends"));
        disk.release();
        assert_eq!(wait_used(&mut driver), (flush, 1));
        assert_eq!(status(&memory, DATA + 0x20), S_OK);
        let end = Instant::now() + Duration::from_secs(5);
        while !chip.level(0) {
            assert!(Instant::now() < end, "no interrupt for the flush");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_flush_follows_the_writes_made_before_it() {
        let (mut dev, mut driver, memory, _, disk) = gated();
        disk.release();
        for i in 0..4u64 {
            let at = DATA + 0x400 * i;
            header(&memory, at, T_OUT, i);
            driver.offer(&[
                (at, 16, false),
                (DATA + 0x2000, 512, false),
                (at + 0x20, 1, true),
            ]);
        }
        offer_flush(&mut driver, &memory, DATA + 0x3000);
        dev.notify(0);
        for _ in 0..5 {
            assert_eq!(wait_used(&mut driver).1, 1);
        }
        let mut expected = vec!["write"; 4];
        expected.extend(["flush begins", "flush ends"]);
        assert_eq!(disk.done(), expected);
    }

    #[test]
    fn reset_waits_for_a_flush_under_way_and_forgets_the_rest() {
        let (mut dev, mut driver, memory, _, disk) = gated();
        offer_flush(&mut driver, &memory, DATA);
        offer_flush(&mut driver, &memory, DATA + 0x100);
        memory.write(DATA + 0x120, &[0xee]).unwrap();
        dev.notify(0);
        while disk.done().is_empty() {
            std::thread::sleep(Duration::from_millis(1));
        }
        let theirs = disk.clone();
        let opener = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            theirs.release();
        });
        dev.reset();
        assert_eq!(disk.done(), ["flush begins", "flush ends"]);
        opener.join().unwrap();
        // The second was never begun, and nothing is written after the reset.
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(disk.done().len(), 2);
        assert_eq!(status(&memory, DATA + 0x120), 0xee);
        // The device works again on a new ring.
        memory.write(DATA + 0x20, &[0xee]).unwrap();
        dev.activate(Activation {
            memory: memory.clone(),
            queues: vec![Queue::new(memory.clone(), config(16))],
            interrupt: Interrupt::new(IrqLine::new(Arc::new(LevelRecorder::default()), 0)),
            features: 0,
        });
    }

    #[test]
    fn dropping_the_disk_ends_its_thread() {
        let (mut dev, mut driver, memory, _, disk) = gated();
        offer_flush(&mut driver, &memory, DATA);
        dev.notify(0);
        disk.release();
        let shared = Arc::downgrade(&dev.shared);
        drop(dev);
        assert!(
            shared.upgrade().is_none(),
            "the thread still holds the disk"
        );
    }

    #[test]
    fn without_a_thread_a_flush_is_done_by_notify() {
        let memory = memory();
        let disk = GatedDisk::new();
        disk.release();
        let mut dev = Block::with_thread(disk.clone(), "inline", false);
        dev.activate(Activation {
            memory: memory.clone(),
            queues: vec![Queue::new(memory.clone(), config(16))],
            interrupt: Interrupt::new(IrqLine::new(Arc::new(LevelRecorder::default()), 0)),
            features: 0,
        });
        let mut driver = Driver::new(memory.clone(), 16);
        let head = offer_flush(&mut driver, &memory, DATA);
        dev.notify(0);
        assert_eq!(driver.take_used(), Some((head, 1)));
        assert_eq!(disk.done(), ["flush begins", "flush ends"]);
    }

    #[test]
    fn refuses_requests_past_the_end_or_unknown() {
        let (mut dev, mut driver, memory, _) = block(vec![0; 4096]);
        header(&memory, DATA, T_IN, 8);
        driver.offer(&[
            (DATA, 16, false),
            (DATA + 0x1000, 512, true),
            (DATA + 0x3000, 1, true),
        ]);
        header(&memory, DATA + 0x100, 99, 0);
        driver.offer(&[(DATA + 0x100, 16, false), (DATA + 0x3001, 1, true)]);
        dev.notify(0);
        assert_eq!(status(&memory, DATA + 0x3000), S_IOERR);
        assert_eq!(status(&memory, DATA + 0x3001), S_UNSUPP);
    }

    #[test]
    fn read_only_disks_refuse_writes() {
        let memory = memory();
        let disk = MemoryDisk {
            data: std::sync::Mutex::new(vec![0; 1024]),
            read_only: true,
        };
        let mut dev = Block::new(Arc::new(disk), "ro");
        assert_ne!(dev.features() & F_RO, 0);
        dev.activate(Activation {
            memory: memory.clone(),
            queues: vec![Queue::new(memory.clone(), config(16))],
            interrupt: Interrupt::new(IrqLine::new(Arc::new(LevelRecorder::default()), 0)),
            features: 0,
        });
        let mut driver = Driver::new(memory.clone(), 16);
        header(&memory, DATA, T_OUT, 0);
        driver.offer(&[
            (DATA, 16, false),
            (DATA + 0x1000, 512, false),
            (DATA + 0x3000, 1, true),
        ]);
        dev.notify(0);
        assert_eq!(status(&memory, DATA + 0x3000), S_IOERR);
    }

    #[test]
    fn returns_its_id() {
        let (mut dev, mut driver, memory, _) = block(vec![0; 512]);
        header(&memory, DATA, T_GET_ID, 0);
        driver.offer(&[
            (DATA, 16, false),
            (DATA + 0x1000, 20, true),
            (DATA + 0x3000, 1, true),
        ]);
        dev.notify(0);
        assert_eq!(driver.take_used().unwrap().1, 21);
        let mut id = [0; 20];
        memory.read(DATA + 0x1000, &mut id).unwrap();
        assert_eq!(&id[..15], b"crate-test-disk");
    }

    #[test]
    fn trims_buffers() {
        let d = |addr, len| Descriptor {
            addr,
            len,
            writable: true,
        };
        assert_eq!(
            trim(&[d(0, 10), d(100, 10)], 4, 3),
            vec![d(4, 6), d(100, 7)]
        );
        assert_eq!(
            trim(&[d(0, 16), d(100, 512), d(700, 1)], 16, 1),
            vec![d(100, 512)]
        );
        assert!(trim(&[d(0, 4)], 4, 0).is_empty());
    }
}
