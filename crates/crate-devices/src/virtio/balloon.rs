// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A traditional memory balloon (VIRTIO 1.2, section 5.5) with free page
//! reporting: how guest RAM the guest is not using goes back to the host.
//!
//! Guest RAM is anonymous host memory that costs nothing until touched, but
//! a Linux guest touches all of it sooner or later (the page cache) and
//! never says when it frees a page, so without this the host's footprint
//! only grows, up to the whole VM's size. Two ways back:
//!
//! - Free page reporting (`VIRTIO_BALLOON_F_REPORTING`): the guest hands the
//!   device large free blocks (2 MiB on a 4 KiB-page Linux) a couple of
//!   seconds after they come free, and gets them back at once; the device
//!   releases their host pages. The guest loses nothing: the pages stay its
//!   own and fault back in when it next uses them.
//! - Inflating: the host asks for `num_pages` 4 KiB pages; the driver takes
//!   them from its allocator and lists them on the inflate queue, and the
//!   device releases them. Deflating hands them back. With
//!   `VIRTIO_BALLOON_F_DEFLATE_ON_OOM` the guest deflates by itself rather
//!   than kill a process, so asking costs the guest cache, not programs.
//!
//! - Statistics (`VIRTIO_BALLOON_F_STATS_VQ`): the guest's free, available
//!   and cache memory, so the host can size an inflation to reach past the
//!   free memory (which reporting has already given back) into the cache.
//!   The device holds the guest's stats buffer and hands it back when the
//!   host wants fresh numbers (`BalloonControl::request_stats`).
//!
//! `VIRTIO_BALLOON_F_MUST_TELL_HOST` is not offered: releasing never unmaps
//! anything, so a guest may reuse a deflated page before the device hears
//! of it. `VIRTIO_BALLOON_F_PAGE_POISON` is not offered either: a guest that
//! poisons or zeroes its free pages (page_poison=1, init_on_free=1) then
//! turns reporting off by itself, since released pages may come back zeroed.
//!
//! Every page number and range is the guest's word and is checked: it must
//! lie in guest RAM, or it is skipped.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate_core::memory::GuestMemory;
use crate_core::{debug, warn};

use super::{Activation, F_VERSION_1, Interrupt, Queue, VirtioDevice, read_config_bytes};

pub const ID_BALLOON: u32 = 5;

pub const F_MUST_TELL_HOST: u64 = 1 << 0;
pub const F_STATS_VQ: u64 = 1 << 1;
pub const F_DEFLATE_ON_OOM: u64 = 1 << 2;
pub const F_FREE_PAGE_HINT: u64 = 1 << 3;
pub const F_PAGE_POISON: u64 = 1 << 4;
pub const F_REPORTING: u64 = 1 << 5;

/// Balloon page numbers count 4 KiB pages whatever the guest's page size.
pub const PAGE_SHIFT: u32 = 12;
pub const PAGE_SIZE: u64 = 1 << PAGE_SHIFT;

/// Linux needs at least 32 entries (PAGE_REPORTING_CAPACITY) on the
/// reporting queue.
const QUEUE_SIZE: u16 = 128;
/// Linux lists at most 256 page numbers per inflate or deflate buffer.
const MAX_PFN_BYTES: usize = 64 << 10;

const INFLATE: u16 = 0;
const DEFLATE: u16 = 1;
// Then statsq if STATS_VQ was negotiated, then reportq if REPORTING was:
// queues of features that are off take no number (free_page_vq, between
// them, is never offered).

/// Statistics tags (VIRTIO 1.2, 5.5.6.3).
const S_MEMFREE: u16 = 4;
const S_MEMTOT: u16 = 5;
const S_AVAIL: u16 = 6;
const S_CACHES: u16 = 7;
/// Stats buffers are a few dozen bytes; anything past this is ignored.
const MAX_STATS_BYTES: usize = 4096;

/// What the guest last said of its memory, in bytes (0: not said).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestMemoryStats {
    pub total: u64,
    pub free: u64,
    /// What it could have without swapping (MemAvailable).
    pub available: u64,
    /// Page cache it can drop.
    pub caches: u64,
    /// How many times the guest has sent statistics.
    pub updates: u64,
}

/// What the balloon has done, for the app's logs and UI.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BalloonStats {
    /// The driver is up.
    pub active: bool,
    /// The driver took free page reporting.
    pub reporting: bool,
    /// Pages asked for and pages the guest says it has given (4 KiB each).
    pub target_pages: u32,
    pub actual_pages: u32,
    /// Bytes the guest reported free, all told.
    pub reported_bytes: u64,
    /// Bytes of host memory released (reported or inflated), all told.
    pub released_bytes: u64,
    /// The guest's last statistics, if it sends them.
    pub guest: GuestMemoryStats,
}

#[derive(Default)]
struct Shared {
    target: AtomicU32,
    actual: AtomicU32,
    active: AtomicBool,
    reporting: AtomicBool,
    reported: AtomicU64,
    released: AtomicU64,
    /// Set while the driver is up, to tell it the target changed.
    interrupt: Mutex<Option<Arc<Interrupt>>>,
    stats: Mutex<StatsQueue>,
}

/// The stats queue, shared with the control so it can ask for new numbers.
#[derive(Default)]
struct StatsQueue {
    queue: Option<(Queue, Arc<Interrupt>)>,
    /// The guest's buffer, held until the host wants fresh numbers.
    held: Option<u16>,
    latest: GuestMemoryStats,
}

impl StatsQueue {
    /// Takes the guest's new statistics and holds its buffer.
    fn receive(&mut self) {
        let Some((queue, _)) = &mut self.queue else {
            return;
        };
        loop {
            let chain = match queue.pop() {
                Ok(Some(chain)) => chain,
                Ok(None) => break,
                Err(e) => {
                    warn!("virtio-balloon: {e}");
                    break;
                }
            };
            if let Ok(bytes) = chain.read_all(queue.memory(), MAX_STATS_BYTES) {
                let mut s = GuestMemoryStats {
                    updates: self.latest.updates + 1,
                    ..self.latest
                };
                for entry in bytes.chunks_exact(10) {
                    let tag = u16::from_le_bytes([entry[0], entry[1]]);
                    let value = u64::from_le_bytes(entry[2..10].try_into().unwrap());
                    match tag {
                        S_MEMFREE => s.free = value,
                        S_MEMTOT => s.total = value,
                        S_AVAIL => s.available = value,
                        S_CACHES => s.caches = value,
                        _ => {}
                    }
                }
                self.latest = s;
            }
            // The spec has one buffer in flight; a second one replaces it.
            if let Some(old) = self.held.replace(chain.head) {
                let _ = queue.add_used(old, 0);
            }
        }
    }

    /// Hands the held buffer back, which asks the guest for new numbers.
    fn request(&mut self) {
        let (Some((queue, interrupt)), Some(head)) = (&mut self.queue, self.held) else {
            return;
        };
        self.held = None;
        if queue.add_used(head, 0).is_ok() && queue.needs_interrupt() {
            interrupt.signal_used();
        }
    }
}

/// The host's side of the balloon: how much memory to ask the guest for.
#[derive(Clone)]
pub struct BalloonControl {
    shared: Arc<Shared>,
    /// Guest RAM in balloon pages, the most that can be asked for.
    ram_pages: u32,
}

impl BalloonControl {
    /// Asks the guest to give `bytes` of its RAM back (rounded down to
    /// 4 KiB pages, and to what the guest has); 0 gives everything back. The
    /// guest does it when it can and as far as it can.
    pub fn set_target(&self, bytes: u64) {
        let pages = (bytes >> PAGE_SHIFT).min(self.ram_pages as u64) as u32;
        if self.shared.target.swap(pages, Ordering::AcqRel) == pages {
            return;
        }
        debug!(
            "virtio-balloon: target {} MiB",
            (pages as u64 * PAGE_SIZE) >> 20
        );
        if let Some(interrupt) = &*self.shared.interrupt.lock().unwrap() {
            interrupt.signal_config();
        }
    }

    /// Asks the guest for fresh statistics; `stats` has them once it sends
    /// them (`GuestMemoryStats::updates` counts up). Linux answers at once.
    pub fn request_stats(&self) {
        self.shared.stats.lock().unwrap().request();
    }

    pub fn stats(&self) -> BalloonStats {
        let s = &self.shared;
        BalloonStats {
            guest: s.stats.lock().unwrap().latest,
            active: s.active.load(Ordering::Acquire),
            reporting: s.reporting.load(Ordering::Acquire),
            target_pages: s.target.load(Ordering::Acquire),
            actual_pages: s.actual.load(Ordering::Acquire),
            reported_bytes: s.reported.load(Ordering::Relaxed),
            released_bytes: s.released.load(Ordering::Relaxed),
        }
    }
}

/// Which balloon pages are inflated, so that a host page larger than 4 KiB
/// is released once all of it is in the balloon.
struct Inflated {
    base: u64,
    bits: Vec<u64>,
}

impl Inflated {
    fn new(memory: &GuestMemory) -> Self {
        let base = memory
            .regions()
            .iter()
            .map(|r| r.guest_base())
            .min()
            .unwrap_or(0);
        let end = memory
            .regions()
            .iter()
            .map(|r| r.guest_base() + r.size())
            .max()
            .unwrap_or(0);
        let pages = (end - base).div_ceil(PAGE_SIZE);
        Inflated {
            base,
            bits: vec![0; pages.div_ceil(64) as usize],
        }
    }

    /// The bit for the page at `addr`, which is in RAM.
    fn index(&self, addr: u64) -> usize {
        ((addr - self.base) >> PAGE_SHIFT) as usize
    }

    fn set(&mut self, addr: u64, on: bool) {
        let i = self.index(addr);
        if on {
            self.bits[i / 64] |= 1 << (i % 64);
        } else {
            self.bits[i / 64] &= !(1 << (i % 64));
        }
    }

    /// Every page of `[addr, addr + len)` is inflated.
    fn all(&self, addr: u64, len: u64) -> bool {
        (0..len / PAGE_SIZE).all(|k| {
            let i = self.index(addr + k * PAGE_SIZE);
            self.bits[i / 64] & (1 << (i % 64)) != 0
        })
    }
}

struct Active {
    stats_index: Option<u16>,
    report_index: Option<u16>,
    memory: Arc<GuestMemory>,
    interrupt: Arc<Interrupt>,
    inflate: Queue,
    deflate: Queue,
    reporting: Option<Queue>,
    inflated: Inflated,
}

pub struct Balloon {
    shared: Arc<Shared>,
    ram_pages: u32,
    active: Option<Active>,
}

impl Balloon {
    /// A balloon for a guest with `ram_bytes` of RAM.
    pub fn new(ram_bytes: u64) -> Self {
        Balloon {
            shared: Arc::default(),
            ram_pages: (ram_bytes >> PAGE_SHIFT).min(u32::MAX as u64) as u32,
            active: None,
        }
    }

    pub fn control(&self) -> BalloonControl {
        BalloonControl {
            shared: self.shared.clone(),
            ram_pages: self.ram_pages,
        }
    }

    fn config(&self) -> [u8; 16] {
        let mut c = [0; 16];
        c[0..4].copy_from_slice(&self.shared.target.load(Ordering::Acquire).to_le_bytes());
        c[4..8].copy_from_slice(&self.shared.actual.load(Ordering::Acquire).to_le_bytes());
        // free_page_hint_cmd_id and poison_val: their features are not offered.
        c
    }
}

/// Releases `len` bytes of guest RAM at `addr`; returns the bytes released,
/// or None if the range is not guest RAM.
fn release(memory: &GuestMemory, shared: &Shared, addr: u64, len: u64) -> Option<u64> {
    let released = memory.discard(addr, len).ok()?;
    shared.released.fetch_add(released, Ordering::Relaxed);
    Some(released)
}

/// The page numbers in an inflate or deflate buffer, as guest addresses.
fn page_addresses(bytes: &[u8]) -> impl Iterator<Item = u64> + '_ {
    bytes
        .chunks_exact(4)
        .map(|b| (u32::from_le_bytes(b.try_into().unwrap()) as u64) << PAGE_SHIFT)
}

impl Active {
    fn inflate_or_deflate(&mut self, shared: &Shared, inflate: bool) {
        let mut used = false;
        loop {
            let queue = if inflate {
                &mut self.inflate
            } else {
                &mut self.deflate
            };
            let chain = match queue.pop() {
                Ok(Some(chain)) => chain,
                Ok(None) => break,
                Err(e) => {
                    warn!("virtio-balloon: {e}");
                    break;
                }
            };
            let bytes = match chain.read_all(&self.memory, MAX_PFN_BYTES) {
                Ok(bytes) => bytes,
                Err(e) => {
                    warn!("virtio-balloon: {e}");
                    Vec::new()
                }
            };
            if queue.add_used(chain.head, 0).is_err() {
                break;
            }
            used = true;
            let granule = self
                .memory
                .discard_granule(self.inflated.base)
                .max(PAGE_SIZE);
            let mut bad = 0;
            for addr in page_addresses(&bytes) {
                if self.memory.host_range(addr, PAGE_SIZE).is_err() {
                    bad += 1;
                    continue;
                }
                self.inflated.set(addr, inflate);
                if !inflate {
                    // The page comes back when the guest touches it.
                    continue;
                }
                let host_page = addr / granule * granule;
                if self.memory.host_range(host_page, granule).is_ok()
                    && self.inflated.all(host_page, granule)
                {
                    release(&self.memory, shared, host_page, granule);
                }
            }
            if bad > 0 {
                warn!("virtio-balloon: {bad} page numbers outside guest RAM ignored");
            }
        }
        let queue = if inflate {
            &self.inflate
        } else {
            &self.deflate
        };
        if used && queue.needs_interrupt() {
            self.interrupt.signal_used();
        }
    }

    fn report(&mut self, shared: &Shared) {
        let Some(queue) = &mut self.reporting else {
            return;
        };
        let mut used = false;
        loop {
            let chain = match queue.pop() {
                Ok(Some(chain)) => chain,
                Ok(None) => break,
                Err(e) => {
                    warn!("virtio-balloon: {e}");
                    break;
                }
            };
            // Linux posts the free blocks as device-writable buffers; take
            // either kind.
            for d in &chain.descriptors {
                let len = d.len as u64;
                match release(&self.memory, shared, d.addr, len) {
                    Some(_) => {
                        shared.reported.fetch_add(len, Ordering::Relaxed);
                    }
                    None => warn!(
                        "virtio-balloon: reported {len:#x} bytes at {:#x}, not guest RAM",
                        d.addr
                    ),
                }
            }
            if queue.add_used(chain.head, 0).is_err() {
                break;
            }
            used = true;
        }
        if used && queue.needs_interrupt() {
            self.interrupt.signal_used();
        }
    }
}

impl VirtioDevice for Balloon {
    fn device_id(&self) -> u32 {
        ID_BALLOON
    }

    fn features(&self) -> u64 {
        F_VERSION_1 | F_STATS_VQ | F_DEFLATE_ON_OOM | F_REPORTING
    }

    fn queue_max_sizes(&self) -> &[u16] {
        &[QUEUE_SIZE; 4]
    }

    fn read_config(&self, offset: u64, data: &mut [u8]) {
        read_config_bytes(&self.config(), offset, data);
    }

    fn write_config(&mut self, offset: u64, data: &[u8]) {
        // The driver writes `actual` (offset 4) and nothing else.
        if offset == 4 && data.len() == 4 {
            let actual = u32::from_le_bytes(data.try_into().unwrap());
            self.shared.actual.store(actual, Ordering::Release);
        }
    }

    fn activate(&mut self, activation: Activation) {
        let mut queues = activation.queues.into_iter();
        let (Some(inflate), Some(deflate)) = (queues.next(), queues.next()) else {
            return;
        };
        let mut next = 2;
        let mut take = |feature: u64| {
            if activation.features & feature == 0 {
                return None;
            }
            let index = next;
            next += 1;
            queues.next().map(|q| (index, q))
        };
        let stats_queue = take(F_STATS_VQ);
        let report_queue = take(F_REPORTING);
        let reporting = report_queue.as_ref().is_some_and(|(_, q)| q.ready());
        let stats_index = stats_queue.as_ref().map(|(i, _)| *i);
        let report_index = report_queue.as_ref().map(|(i, _)| *i);
        {
            let mut stats = self.shared.stats.lock().unwrap();
            stats.queue = stats_queue.map(|(_, q)| (q, activation.interrupt.clone()));
            stats.held = None;
            // Linux posts its first stats buffer and kicks during probe,
            // before DRIVER_OK, when the transport has no device to tell.
            stats.receive();
        }
        *self.shared.interrupt.lock().unwrap() = Some(activation.interrupt.clone());
        self.shared.active.store(true, Ordering::Release);
        self.shared.reporting.store(reporting, Ordering::Release);
        debug!("virtio-balloon: up, free page reporting {reporting}");
        self.active = Some(Active {
            stats_index,
            report_index,
            inflated: Inflated::new(&activation.memory),
            memory: activation.memory,
            interrupt: activation.interrupt,
            inflate,
            deflate,
            reporting: report_queue.map(|(_, q)| q),
        });
    }

    fn notify(&mut self, index: u16) {
        let Some(active) = &mut self.active else {
            return;
        };
        match index {
            INFLATE => active.inflate_or_deflate(&self.shared, true),
            DEFLATE => active.inflate_or_deflate(&self.shared, false),
            i if Some(i) == active.report_index => active.report(&self.shared),
            i if Some(i) == active.stats_index => self.shared.stats.lock().unwrap().receive(),
            _ => {}
        }
    }

    fn reset(&mut self) {
        // A driver going away deflates first; a reset guest starts over with
        // every page its own.
        self.active = None;
        *self.shared.interrupt.lock().unwrap() = None;
        {
            let mut stats = self.shared.stats.lock().unwrap();
            stats.queue = None;
            stats.held = None;
        }
        self.shared.active.store(false, Ordering::Release);
        self.shared.reporting.store(false, Ordering::Release);
        self.shared.actual.store(0, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::super::queue::QueueConfig;
    use super::super::queue::testing::*;
    use super::*;
    use crate_core::irq::{IrqLine, LevelRecorder};

    /// Four queues in the test RAM, a page apart each.
    fn queue_config(n: u64) -> QueueConfig {
        QueueConfig {
            size: 8,
            ready: true,
            desc: DESC + 0x20000 + n * 0x3000,
            driver: AVAIL + 0x20000 + n * 0x3000,
            device: USED + 0x20000 + n * 0x3000,
        }
    }

    struct Rig {
        memory: Arc<GuestMemory>,
        dev: Balloon,
        drivers: Vec<Driver>,
        irq: Arc<LevelRecorder>,
    }

    fn rig(features: u64) -> Rig {
        let memory = memory();
        let mut dev = Balloon::new(0x10_0000);
        let irq = Arc::new(LevelRecorder::default());
        dev.activate(Activation {
            memory: memory.clone(),
            queues: (0..4)
                .map(|n| Queue::new(memory.clone(), queue_config(n)))
                .collect(),
            interrupt: Interrupt::new(IrqLine::new(irq.clone(), 0)),
            features,
        });
        let drivers = (0..4)
            .map(|n| Driver::at(memory.clone(), queue_config(n)))
            .collect();
        Rig {
            memory,
            dev,
            drivers,
            irq,
        }
    }

    /// RAM the tests fill and watch: 0x4008_0000.. (above the rings).
    const POOL: u64 = RAM_BASE + 0x8_0000;

    fn pfns(rig: &Rig, at: u64, addrs: &[u64]) -> (u64, u32) {
        for (i, a) in addrs.iter().enumerate() {
            rig.memory
                .write_u32(at + 4 * i as u64, (a >> PAGE_SHIFT) as u32)
                .unwrap();
        }
        (at, 4 * addrs.len() as u32)
    }

    #[test]
    fn offers_stats_reporting_and_oom_deflate() {
        let dev = Balloon::new(1 << 30);
        assert_eq!(dev.device_id(), 5);
        assert_eq!(
            dev.features(),
            F_VERSION_1 | F_STATS_VQ | F_DEFLATE_ON_OOM | F_REPORTING,
            "no MUST_TELL_HOST, hinting or poison"
        );
        assert_eq!(dev.queue_max_sizes().len(), 4);
        assert!(dev.queue_max_sizes()[3] >= 32, "Linux wants 32 on reportq");
    }

    #[test]
    fn target_and_actual_live_in_config_space() {
        let mut r = rig(F_VERSION_1 | F_REPORTING);
        let control = r.dev.control();
        control.set_target(512 << 10);
        let mut c = [0; 8];
        r.dev.read_config(0, &mut c);
        assert_eq!(u32::from_le_bytes(c[0..4].try_into().unwrap()), 128);
        assert!(r.irq.level(0), "the driver hears of a new target");
        r.dev.write_config(4, &100u32.to_le_bytes());
        r.dev.write_config(0, &7u32.to_le_bytes());
        r.dev.read_config(0, &mut c);
        assert_eq!(
            u32::from_le_bytes(c[0..4].try_into().unwrap()),
            128,
            "num_pages is the host's"
        );
        assert_eq!(u32::from_le_bytes(c[4..8].try_into().unwrap()), 100);
        control.set_target(u64::MAX);
        assert_eq!(control.stats().target_pages, 0x100, "no more than RAM");
        assert_eq!(control.stats().actual_pages, 100);
        assert!(control.stats().active && control.stats().reporting);
    }

    #[test]
    fn reported_ranges_are_released() {
        let mut r = rig(F_VERSION_1 | F_REPORTING);
        r.memory.fill(POOL, 0x4_0000, 0xee).unwrap();
        let free = POOL + 0x1_0000;
        r.drivers[2].offer(&[(free, 0x8000, true), (POOL + 0x3_0000, 0x1000, true)]);
        r.dev.notify(2);
        assert_eq!(r.drivers[2].take_used(), Some((0, 0)));
        assert_eq!(r.memory.read_u32(free).unwrap(), 0);
        assert_eq!(r.memory.read_u32(free + 0x7ffc).unwrap(), 0);
        assert_eq!(r.memory.read_u32(free + 0x8000).unwrap(), 0xeeee_eeee);
        assert_eq!(r.memory.read_u32(free - 4).unwrap(), 0xeeee_eeee);
        assert_eq!(r.memory.read_u32(POOL + 0x3_0000).unwrap(), 0);
        let stats = r.dev.control().stats();
        assert_eq!(stats.reported_bytes, 0x9000);
        assert_eq!(stats.released_bytes, 0x9000);
        assert!(r.irq.level(0));
    }

    #[test]
    fn reported_ranges_outside_ram_are_ignored() {
        let mut r = rig(F_VERSION_1 | F_REPORTING);
        r.memory.fill(POOL, 0x4_0000, 0xee).unwrap();
        r.drivers[2].offer(&[
            (0x1000, 0x1000, true),              // below RAM
            (RAM_BASE + 0xf_f000, 0x2000, true), // runs off the end
            (u64::MAX - 0xfff, 0x1000, true),    // wraps
            (POOL + 0x800, 0x1000, true),        // no whole page in it
            (POOL + 0x2000, u32::MAX, true),     // far too long
        ]);
        r.dev.notify(2);
        assert_eq!(r.drivers[2].take_used(), Some((0, 0)), "still completed");
        assert_eq!(r.dev.control().stats().released_bytes, 0);
        assert_eq!(r.dev.control().stats().reported_bytes, 0x1000);
        let mut all = vec![0; 0x4_0000];
        r.memory.read(POOL, &mut all).unwrap();
        assert!(all.iter().all(|&b| b == 0xee), "nothing released");
    }

    #[test]
    fn no_reporting_queue_without_the_feature() {
        let mut r = rig(F_VERSION_1);
        r.memory.fill(POOL, 0x1000, 0xee).unwrap();
        r.drivers[2].offer(&[(POOL, 0x1000, true)]);
        r.dev.notify(2);
        assert_eq!(r.drivers[2].take_used(), None);
        assert_eq!(r.memory.read_u32(POOL).unwrap(), 0xeeee_eeee);
        assert!(!r.dev.control().stats().reporting);
    }

    #[test]
    fn inflated_pages_are_released_and_bad_ones_skipped() {
        let mut r = rig(F_VERSION_1 | F_REPORTING);
        r.memory.fill(POOL, 0x4_0000, 0xee).unwrap();
        let list = pfns(
            &r,
            POOL + 0x3_f000,
            &[
                POOL,
                POOL + 0x5000,
                0x2000,
                0xffff_f000 << 12,
                RAM_BASE + 0x10_0000,
            ],
        );
        r.drivers[0].offer(&[(list.0, list.1, false)]);
        r.dev.notify(INFLATE);
        assert_eq!(r.drivers[0].take_used(), Some((0, 0)));
        assert_eq!(r.memory.read_u32(POOL).unwrap(), 0);
        assert_eq!(r.memory.read_u32(POOL + 0x5000).unwrap(), 0);
        assert_eq!(r.memory.read_u32(POOL + 0x1000).unwrap(), 0xeeee_eeee);
        assert_eq!(r.dev.control().stats().released_bytes, 0x2000);

        // Deflating releases nothing more; the page is the guest's again.
        r.memory.fill(POOL, 0x1000, 0x11).unwrap();
        let list = pfns(&r, POOL + 0x3_e000, &[POOL]);
        r.drivers[1].offer(&[(list.0, list.1, false)]);
        r.dev.notify(DEFLATE);
        assert_eq!(r.drivers[1].take_used(), Some((0, 0)));
        assert_eq!(r.memory.read_u32(POOL).unwrap(), 0x1111_1111);
        assert_eq!(r.dev.control().stats().released_bytes, 0x2000);
    }

    #[test]
    fn a_truncated_page_list_is_read_whole_entries_only() {
        let mut r = rig(F_VERSION_1);
        r.memory.fill(POOL, 0x2000, 0xee).unwrap();
        let list = pfns(&r, POOL + 0x3_f000, &[POOL + 0x1000]);
        // Six bytes: one whole page number and two stray bytes.
        r.drivers[0].offer(&[(list.0, 6, false)]);
        r.dev.notify(INFLATE);
        assert_eq!(r.memory.read_u32(POOL + 0x1000).unwrap(), 0);
        assert_eq!(r.memory.read_u32(POOL).unwrap(), 0xeeee_eeee);
    }

    #[test]
    fn host_pages_go_once_wholly_inflated() {
        let r = rig(F_VERSION_1);
        let mut inflated = Inflated::new(&r.memory);
        inflated.set(POOL, true);
        inflated.set(POOL + 0x2000, true);
        assert!(!inflated.all(POOL, 0x4000));
        inflated.set(POOL + 0x1000, true);
        inflated.set(POOL + 0x3000, true);
        assert!(inflated.all(POOL, 0x4000));
        inflated.set(POOL + 0x3000, false);
        assert!(!inflated.all(POOL, 0x4000));
    }

    #[test]
    fn reset_forgets_the_driver() {
        let mut r = rig(F_VERSION_1 | F_REPORTING);
        r.dev.write_config(4, &9u32.to_le_bytes());
        r.dev.reset();
        let stats = r.dev.control().stats();
        assert!(!stats.active && !stats.reporting);
        assert_eq!(stats.actual_pages, 0);
        r.dev.notify(2);
        r.dev.control().set_target(4096);
    }

    fn stat(tag: u16, value: u64) -> [u8; 10] {
        let mut e = [0; 10];
        e[..2].copy_from_slice(&tag.to_le_bytes());
        e[2..].copy_from_slice(&value.to_le_bytes());
        e
    }

    #[test]
    fn stats_come_in_and_go_back_when_asked_for() {
        let all = F_VERSION_1 | F_STATS_VQ | F_REPORTING;
        let mut r = rig(all);
        let control = r.dev.control();
        let buf = POOL + 0x3_0000;
        let mut bytes = Vec::new();
        for (tag, value) in [
            (S_MEMFREE, 100 << 20),
            (S_MEMTOT, 2 << 30),
            (99, 5),
            (S_AVAIL, 300 << 20),
            (S_CACHES, 150 << 20),
        ] {
            bytes.extend_from_slice(&stat(tag, value));
        }
        bytes.extend_from_slice(&[1, 2, 3]); // a stray partial entry
        r.memory.write(buf, &bytes).unwrap();
        r.drivers[2].offer(&[(buf, bytes.len() as u32, false)]);
        r.dev.notify(2);
        let g = control.stats().guest;
        assert_eq!(
            (g.free, g.total, g.available, g.caches, g.updates),
            (100 << 20, 2 << 30, 300 << 20, 150 << 20, 1)
        );
        assert_eq!(r.drivers[2].take_used(), None, "held until asked for");
        control.request_stats();
        assert_eq!(r.drivers[2].take_used(), Some((0, 0)));
        assert!(r.irq.level(0));
        control.request_stats();
        assert_eq!(r.drivers[2].take_used(), None, "nothing held");

        // With stats on, reporting is the fourth queue.
        r.memory.fill(POOL, 0x2000, 0xee).unwrap();
        r.drivers[3].offer(&[(POOL, 0x2000, true)]);
        r.dev.notify(3);
        assert_eq!(r.drivers[3].take_used(), Some((0, 0)));
        assert_eq!(r.memory.read_u32(POOL).unwrap(), 0);
        assert_eq!(control.stats().reported_bytes, 0x2000);
    }

    #[test]
    fn a_stats_buffer_posted_before_driver_ok_is_read_at_activation() {
        let memory = memory();
        let all = F_VERSION_1 | F_STATS_VQ | F_REPORTING;
        let mut driver = Driver::at(memory.clone(), queue_config(2));
        memory.write(POOL, &stat(S_MEMFREE, 7 << 20)).unwrap();
        driver.offer(&[(POOL, 10, false)]);
        let mut dev = Balloon::new(0x10_0000);
        dev.activate(Activation {
            memory: memory.clone(),
            queues: (0..4)
                .map(|n| Queue::new(memory.clone(), queue_config(n)))
                .collect(),
            interrupt: Interrupt::new(IrqLine::new(Arc::new(LevelRecorder::default()), 0)),
            features: all,
        });
        assert_eq!(dev.control().stats().guest.free, 7 << 20);
        assert_eq!(dev.control().stats().guest.updates, 1);
    }

    #[test]
    fn a_stats_buffer_outside_ram_is_held_but_read_as_nothing() {
        let mut r = rig(F_VERSION_1 | F_STATS_VQ);
        r.drivers[2].offer(&[(0x1000, 40, false)]);
        r.dev.notify(2);
        let control = r.dev.control();
        assert_eq!(control.stats().guest, GuestMemoryStats::default());
        control.request_stats();
        assert_eq!(r.drivers[2].take_used(), Some((0, 0)));
    }
}
