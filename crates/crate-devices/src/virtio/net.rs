// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A virtio network device (VIRTIO 1.2, section 5.1) on a [`NetBackend`]:
//! one receive and one transmit queue and a MAC address, plus the offloads
//! that make a user-mode backend fast. Every one is offered, never required:
//! a driver that accepts none of them gets plain 1500-byte Ethernet.
//!
//! - MTU: the backend's (libslirp's is raised to 65520), so a TCP stream
//!   moves in ~64 KiB frames instead of 1500-byte ones: ~40x fewer frames,
//!   interrupts and trips through both network stacks.
//! - MRG_RXBUF: a big frame spreads over several receive buffers, so the
//!   guest needs no 64 KiB buffer per small packet.
//! - CSUM: the guest leaves its transmit checksums to the device, which
//!   fills them in natively before the backend (libslirp checks them).
//! - GUEST_CSUM: received frames are marked checksum-valid; the backend made
//!   every one itself, checksums included, so the guest need not check.
//!
//! Frames from the guest go to the backend on the vCPU that notified the
//! transmit queue. Frames for the guest arrive on the backend's thread and go
//! straight into receive buffers; the interrupt waits for the end of the
//! backend's burst when the backend says it ends them ([`FrameSink::flush`]).
//! When the guest has posted no buffers, frames wait in a backlog (by count
//! and bytes); past its limits the oldest are dropped, which TCP recovers
//! from, and from half of it the device asks the backend to pause.
//!
//! Switches, read when the device is built (`CRATE_NET_FAST=0` turns all of
//! them off, restoring the kegan13 device): `CRATE_NET_CSUM=0`,
//! `CRATE_NET_GUEST_CSUM=0`, `CRATE_NET_MRG=0`, `CRATE_NET_BATCH=0`,
//! `CRATE_NET_PAUSE=0`, `CRATE_NET_BACKLOG=<frames>`,
//! `CRATE_NET_BACKLOG_KB=<KiB>`. While traffic flows, a `virtio-net:` line
//! in the log every 10 s counts frames, sizes, interrupts, waits and drops
//! (`CRATE_NET_STATS=0` turns it off, `=2` adds the options and the totals).
//! The MTU is the backend's (`CRATE_NET_MTU` for libslirp).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate_core::memory::{GuestMemory, MemoryError};
use crate_core::net::{ETHERNET_MTU, FrameSink, NetBackend};
use crate_core::{info, warn};

use super::queue::Chain;
use super::{
    Activation, F_INDIRECT_DESC, F_VERSION_1, ID_NET, Interrupt, Queue, VirtioDevice,
    read_config_bytes,
};

const F_CSUM: u64 = 1 << 0;
const F_GUEST_CSUM: u64 = 1 << 1;
const F_MTU: u64 = 1 << 3;
const F_MAC: u64 = 1 << 5;
const F_MRG_RXBUF: u64 = 1 << 15;
const F_STATUS: u64 = 1 << 16;
const STATUS_LINK_UP: u16 = 1;

const HDR_F_NEEDS_CSUM: u8 = 1;
const HDR_F_DATA_VALID: u8 = 2;
const GSO_NONE: u8 = 0;

/// virtio_net_hdr as VERSION_1 lays it out, num_buffers included.
const HEADER: usize = 12;
const ETH_HLEN: usize = 14;
const QUEUE_SIZE: u16 = 256;
const MAX_FRAME: usize = 65536;
const STATS_EVERY: Duration = Duration::from_secs(10);

/// What the device offers and how it queues; [`NetOptions::from_env`] is the
/// default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetOptions {
    pub csum: bool,
    pub guest_csum: bool,
    pub mergeable: bool,
    /// Offer the backend's MTU when it is bigger than Ethernet's.
    pub mtu: bool,
    /// Hold the receive interrupt until the backend's burst ends.
    pub batch: bool,
    /// Ask the backend to pause while half the backlog is in use.
    pub pause: bool,
    pub backlog_frames: usize,
    pub backlog_bytes: usize,
    /// 0: no stats lines; 1: one every 10 s while traffic flows; 2: also
    /// the options and the totals.
    pub stats: u8,
}

impl NetOptions {
    /// The kegan13 device: no offloads, an interrupt per frame, 256 frames
    /// of backlog.
    pub const LEGACY: NetOptions = NetOptions {
        csum: false,
        guest_csum: false,
        mergeable: false,
        mtu: false,
        batch: false,
        pause: false,
        backlog_frames: 256,
        backlog_bytes: usize::MAX,
        stats: 1,
    };

    pub const FAST: NetOptions = NetOptions {
        csum: true,
        guest_csum: true,
        mergeable: true,
        mtu: true,
        batch: true,
        pause: true,
        backlog_frames: 4096,
        backlog_bytes: 32 << 20,
        stats: 1,
    };

    pub fn from_env() -> Self {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let off = |k: &str| get(k).is_some_and(|v| v.trim() == "0");
        let mut o = if off("CRATE_NET_FAST") {
            Self::LEGACY
        } else {
            Self::FAST
        };
        for (k, field) in [
            ("CRATE_NET_CSUM", &mut o.csum),
            ("CRATE_NET_GUEST_CSUM", &mut o.guest_csum),
            ("CRATE_NET_MRG", &mut o.mergeable),
            ("CRATE_NET_BATCH", &mut o.batch),
            ("CRATE_NET_PAUSE", &mut o.pause),
        ] {
            if let Some(v) = get(k) {
                *field = v.trim() != "0";
            }
        }
        if let Some(n) = get("CRATE_NET_BACKLOG").and_then(|v| v.trim().parse().ok()) {
            o.backlog_frames = usize::max(n, 1);
        }
        if let Some(n) = get("CRATE_NET_BACKLOG_KB").and_then(|v| v.trim().parse::<usize>().ok())
        {
            o.backlog_bytes = n.saturating_mul(1024).max(MAX_FRAME);
        }
        if let Some(n) = get("CRATE_NET_STATS").and_then(|v| v.trim().parse::<u8>().ok()) {
            o.stats = n.min(2);
        }
        o
    }
}

#[derive(Default, Debug, Clone, Copy)]
struct Stats {
    rx_frames: u64,
    rx_bytes: u64,
    rx_buffers: u64,
    rx_irqs: u64,
    rx_waited: u64,
    rx_dropped: u64,
    rx_too_big: u64,
    rx_fragmented: u64,
    max_backlog: usize,
    tx_frames: u64,
    tx_bytes: u64,
    tx_csums: u64,
    tx_irqs: u64,
}

/// Transmit counters, kept by the vCPUs without the receiver's lock.
#[derive(Default)]
struct TxCounters {
    frames: AtomicU64,
    bytes: AtomicU64,
    csums: AtomicU64,
    irqs: AtomicU64,
}

impl Stats {
    fn with_tx(mut self, tx: &TxCounters) -> Self {
        self.tx_frames = tx.frames.load(Ordering::Relaxed);
        self.tx_bytes = tx.bytes.load(Ordering::Relaxed);
        self.tx_csums = tx.csums.load(Ordering::Relaxed);
        self.tx_irqs = tx.irqs.load(Ordering::Relaxed);
        self
    }

    /// One log line for what changed since `before`, over `secs`.
    fn line(&self, before: &Stats, secs: f64) -> String {
        let rx = self.rx_frames - before.rx_frames;
        let rxb = self.rx_bytes - before.rx_bytes;
        let tx = self.tx_frames - before.tx_frames;
        let txb = self.tx_bytes - before.tx_bytes;
        let mb = |b: u64| b as f64 / 1e6;
        let avg = |b: u64, n: u64| if n == 0 { 0 } else { b / n };
        format!(
            "virtio-net: last {secs:.1} s: rx {rx} frames {:.2} MB (avg {} B, {:.2} buffers each), \
             {} irqs, {} waited, {} dropped, {} too big, {} fragmented, max backlog {}; \
             tx {tx} frames {:.2} MB (avg {} B), {} checksummed, {} irqs",
            mb(rxb),
            avg(rxb, rx),
            if rx == 0 {
                0.0
            } else {
                (self.rx_buffers - before.rx_buffers) as f64 / rx as f64
            },
            self.rx_irqs - before.rx_irqs,
            self.rx_waited - before.rx_waited,
            self.rx_dropped - before.rx_dropped,
            self.rx_too_big - before.rx_too_big,
            self.rx_fragmented - before.rx_fragmented,
            self.max_backlog,
            mb(txb),
            avg(txb, tx),
            self.tx_csums - before.tx_csums,
            self.tx_irqs - before.tx_irqs,
        )
    }
}

struct Receiver {
    queue: Option<(Queue, Arc<Interrupt>)>,
    /// What the driver accepted.
    features: u64,
    opts: NetOptions,
    backlog: VecDeque<Vec<u8>>,
    backlog_bytes: usize,
    /// Used buffers were published since the last interrupt decision.
    unsignalled: bool,
    congested: Arc<AtomicBool>,
    warned_too_big: bool,
    stats: Stats,
    tx: Arc<TxCounters>,
    /// The last stats line: when, and the counters then.
    logged: (Instant, Stats),
}

impl Receiver {
    /// Logs a stats line if one is due and something moved.
    fn maybe_log(&mut self) {
        if self.opts.stats == 0 {
            return;
        }
        let secs = self.logged.0.elapsed();
        if secs < STATS_EVERY {
            return;
        }
        let now = self.stats.with_tx(&self.tx);
        let before = self.logged.1;
        if now.rx_frames != before.rx_frames || now.tx_frames != before.tx_frames {
            info!("{}", now.line(&before, secs.as_secs_f64()));
        }
        self.stats.max_backlog = 0;
        self.logged = (Instant::now(), self.stats.with_tx(&self.tx));
    }

    fn update_congestion(&mut self) {
        let c = self.opts.pause
            && !self.backlog.is_empty()
            && (self.backlog.len() * 2 >= self.opts.backlog_frames
                || self.backlog_bytes * 2 >= self.opts.backlog_bytes);
        self.congested.store(c, Ordering::Relaxed);
    }

    /// Queues a frame for the guest, cut into IPv4 fragments if it is bigger
    /// than a guest without the MTU feature takes.
    fn enqueue(&mut self, frame: &[u8]) {
        if self.queue.is_none() {
            return;
        }
        let limit = ETH_HLEN + ETHERNET_MTU as usize;
        if frame.len() > limit && self.features & F_MTU == 0 {
            match fragment_ipv4(frame, ETHERNET_MTU as usize) {
                Some(pieces) => {
                    self.stats.rx_fragmented += 1;
                    for p in pieces {
                        self.push(p);
                    }
                }
                None => self.stats.rx_too_big += 1,
            }
            return;
        }
        self.push(frame.to_vec());
    }

    fn push(&mut self, frame: Vec<u8>) {
        while !self.backlog.is_empty()
            && (self.backlog.len() >= self.opts.backlog_frames
                || self.backlog_bytes + frame.len() > self.opts.backlog_bytes)
        {
            let old = self.backlog.pop_front().unwrap_or_default();
            self.backlog_bytes -= old.len();
            self.stats.rx_dropped += 1;
        }
        if !self.backlog.is_empty() {
            self.stats.rx_waited += 1;
        }
        self.backlog_bytes += frame.len();
        self.backlog.push_back(frame);
        self.stats.max_backlog = self.stats.max_backlog.max(self.backlog.len());
    }

    /// Puts as much of the backlog as fits into the guest's buffers and
    /// publishes them, without an interrupt.
    fn fill(&mut self) {
        let Some((queue, _)) = &mut self.queue else {
            self.backlog.clear();
            self.backlog_bytes = 0;
            self.update_congestion();
            return;
        };
        let mergeable = self.features & F_MRG_RXBUF != 0;
        let flags = if self.features & F_GUEST_CSUM != 0 {
            HDR_F_DATA_VALID
        } else {
            0
        };
        let mut used = false;
        let mut chains: Vec<Chain> = Vec::new();
        while let Some(frame) = self.backlog.front() {
            let need = (HEADER + frame.len()) as u64;
            chains.clear();
            let mut room = 0u64;
            let mut broken = false;
            loop {
                match queue.pop() {
                    Ok(Some(chain)) => {
                        room += chain.writable_len();
                        chains.push(chain);
                    }
                    Ok(None) => break,
                    Err(e) => {
                        warn!("virtio-net: receive queue: {e}");
                        broken = true;
                        break;
                    }
                }
                if !mergeable || room >= need || chains.len() >= queue.size() as usize {
                    break;
                }
            }
            if broken || chains.is_empty() {
                break;
            }
            if mergeable && room < need && chains.len() < queue.size() as usize {
                // More buffers may come: wait for them.
                queue.unpop(chains.len() as u16);
                break;
            }
            let frame = self.backlog.pop_front().unwrap_or_default();
            self.backlog_bytes -= frame.len();
            if room < need {
                if !self.warned_too_big {
                    self.warned_too_big = true;
                    warn!(
                        "virtio-net: a {} byte frame does not fit a receive buffer",
                        frame.len()
                    );
                }
                self.stats.rx_too_big += 1;
                for c in &chains {
                    if queue.push_used(c.head, 0).is_err() {
                        break;
                    }
                }
                used = true;
                continue;
            }
            let count = chains.len() as u16;
            let mut header = [0u8; HEADER];
            header[0] = flags;
            header[1] = GSO_NONE;
            header[HEADER - 2..].copy_from_slice(&count.to_le_bytes());
            let written = match write_chains(queue.memory(), &chains, &header, &frame) {
                Ok(w) => w,
                Err(e) => {
                    warn!("virtio-net: receive buffer: {e}");
                    vec![0; chains.len()]
                }
            };
            for (c, w) in chains.iter().zip(written) {
                if queue.push_used(c.head, w).is_err() {
                    break;
                }
            }
            self.stats.rx_frames += 1;
            self.stats.rx_bytes += frame.len() as u64;
            self.stats.rx_buffers += chains.len() as u64;
            used = true;
        }
        if used {
            let _ = queue.publish_used();
            self.unsignalled = true;
        }
        self.update_congestion();
        self.maybe_log();
    }

    /// Interrupts the guest for the buffers published since the last time,
    /// if it wants one.
    fn signal(&mut self) {
        if !self.unsignalled {
            return;
        }
        self.unsignalled = false;
        if let Some((queue, interrupt)) = &self.queue
            && queue.needs_interrupt()
        {
            interrupt.signal_used();
            self.stats.rx_irqs += 1;
        }
    }

    fn flush(&mut self) {
        self.fill();
        self.signal();
    }
}

/// Writes `header` then `frame` across the chains' device-writable buffers
/// in order; returns how many bytes went into each chain.
fn write_chains(
    memory: &GuestMemory,
    chains: &[Chain],
    header: &[u8],
    frame: &[u8],
) -> Result<Vec<u32>, MemoryError> {
    let mut parts = [header, frame];
    let mut part = 0;
    let mut out = Vec::with_capacity(chains.len());
    for chain in chains {
        let mut written = 0u32;
        for d in chain.writable() {
            let mut addr = d.addr;
            let mut room = d.len as usize;
            while room > 0 && part < parts.len() {
                let src = parts[part];
                let take = room.min(src.len());
                memory.write(addr, &src[..take])?;
                addr += take as u64;
                room -= take;
                written += take as u32;
                parts[part] = &src[take..];
                if parts[part].is_empty() {
                    part += 1;
                }
            }
        }
        out.push(written);
    }
    Ok(out)
}

/// The Internet checksum (RFC 1071) of `data` as an unfolded ones'-complement
/// sum, added to `initial`.
fn ones_sum(data: &[u8], initial: u64) -> u64 {
    let mut sum = initial;
    let mut words = data.chunks_exact(4);
    for w in &mut words {
        sum += u32::from_be_bytes([w[0], w[1], w[2], w[3]]) as u64;
    }
    let rest = words.remainder();
    let mut tail = [0u8; 4];
    tail[..rest.len()].copy_from_slice(rest);
    sum += u32::from_be_bytes(tail) as u64;
    sum
}

fn fold(mut sum: u64) -> u16 {
    while sum >> 16 != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    sum as u16
}

/// Completes a checksum the guest left to the device (NEEDS_CSUM): the
/// ones'-complement sum from `start` to the end, stored at `start + offset`
/// where the guest left the pseudo-header's sum. False if it does not fit.
fn complete_checksum(frame: &mut [u8], start: usize, offset: usize) -> bool {
    let at = start + offset;
    if start >= frame.len() || at + 2 > frame.len() {
        return false;
    }
    let mut csum = !fold(ones_sum(&frame[start..], 0));
    if csum == 0 {
        // UDP's "no checksum"; the same value as 0 to TCP's arithmetic.
        csum = 0xffff;
    }
    frame[at..at + 2].copy_from_slice(&csum.to_be_bytes());
    true
}

/// Cuts an IPv4 frame into fragments of at most `mtu` bytes of IP packet, or
/// None if it is not IPv4 or says not to fragment.
fn fragment_ipv4(frame: &[u8], mtu: usize) -> Option<Vec<Vec<u8>>> {
    if frame.len() < ETH_HLEN + 20 || frame[12..14] != [0x08, 0x00] {
        return None;
    }
    let ip = &frame[ETH_HLEN..];
    let ihl = (ip[0] & 0xf) as usize * 4;
    let total = u16::from_be_bytes([ip[2], ip[3]]) as usize;
    if ip[0] >> 4 != 4 || ihl < 20 || total < ihl || total > ip.len() || mtu <= ihl {
        return None;
    }
    let off = u16::from_be_bytes([ip[6], ip[7]]);
    if off & 0x4000 != 0 {
        return None;
    }
    let base = (off & 0x1fff) as usize * 8;
    let more = off & 0x2000 != 0;
    let payload = &ip[ihl..total];
    let chunk = (mtu - ihl) & !7;
    if chunk == 0 {
        return None;
    }
    let mut out = Vec::new();
    let mut start = 0;
    while start < payload.len() {
        let end = (start + chunk).min(payload.len());
        let mut f = Vec::with_capacity(ETH_HLEN + ihl + end - start);
        f.extend_from_slice(&frame[..ETH_HLEN]);
        f.extend_from_slice(&ip[..ihl]);
        f.extend_from_slice(&payload[start..end]);
        let h = &mut f[ETH_HLEN..ETH_HLEN + ihl];
        h[2..4].copy_from_slice(&((ihl + end - start) as u16).to_be_bytes());
        let mf = if more || end < payload.len() {
            0x2000
        } else {
            0
        };
        let fo = (((base + start) / 8) as u16 & 0x1fff) | mf;
        h[6..8].copy_from_slice(&fo.to_be_bytes());
        h[10..12].copy_from_slice(&[0, 0]);
        let csum = !fold(ones_sum(h, 0));
        h[10..12].copy_from_slice(&csum.to_be_bytes());
        out.push(f);
        start = end;
    }
    Some(out)
}

struct Sink {
    rx: Arc<Mutex<Receiver>>,
    congested: Arc<AtomicBool>,
    batch: bool,
}

impl FrameSink for Sink {
    fn deliver(&self, frame: &[u8]) {
        let mut rx = self.rx.lock().unwrap();
        if rx.queue.is_none() {
            return;
        }
        rx.enqueue(frame);
        rx.fill();
        if !self.batch {
            rx.signal();
        }
    }

    fn flush(&self) {
        self.rx.lock().unwrap().signal();
    }

    fn congested(&self) -> bool {
        self.congested.load(Ordering::Relaxed)
    }
}

pub struct Net {
    mac: [u8; 6],
    backend: Arc<dyn NetBackend>,
    opts: NetOptions,
    /// The MTU offered (VIRTIO_NET_F_MTU), if bigger than Ethernet's.
    mtu: Option<u16>,
    rx: Arc<Mutex<Receiver>>,
    congested: Arc<AtomicBool>,
    tx: Option<(Queue, Arc<Interrupt>)>,
    tx_counters: Arc<TxCounters>,
}

impl Net {
    pub fn new(backend: Arc<dyn NetBackend>, mac: [u8; 6]) -> Self {
        Self::with_options(backend, mac, NetOptions::from_env())
    }

    pub fn with_options(backend: Arc<dyn NetBackend>, mac: [u8; 6], opts: NetOptions) -> Self {
        let congested = Arc::new(AtomicBool::new(false));
        let tx_counters = Arc::new(TxCounters::default());
        let rx = Arc::new(Mutex::new(Receiver {
            queue: None,
            features: 0,
            opts,
            backlog: VecDeque::new(),
            backlog_bytes: 0,
            unsignalled: false,
            congested: congested.clone(),
            warned_too_big: false,
            stats: Stats::default(),
            tx: tx_counters.clone(),
            logged: (Instant::now(), Stats::default()),
        }));
        let mtu = backend.mtu();
        let mtu = (opts.mtu && mtu > ETHERNET_MTU)
            .then_some(mtu.min((MAX_FRAME - ETH_HLEN) as u16));
        let batch = opts.batch && backend.flushes();
        backend.start(Arc::new(Sink {
            rx: rx.clone(),
            congested: congested.clone(),
            batch,
        }));
        if opts.stats >= 2 {
            info!("virtio-net: options {opts:?}, mtu {mtu:?}, batched interrupts {batch}");
        }
        Net {
            mac,
            backend,
            opts,
            mtu,
            rx,
            congested,
            tx: None,
            tx_counters,
        }
    }

    fn transmit(&mut self) {
        let Some((queue, interrupt)) = &mut self.tx else {
            return;
        };
        let mut used = false;
        let mut stats = (0u64, 0u64, 0u64);
        loop {
            let chain = match queue.pop() {
                Ok(Some(chain)) => chain,
                Ok(None) => break,
                Err(e) => {
                    warn!("virtio-net: transmit queue: {e}");
                    break;
                }
            };
            match chain.read_all(queue.memory(), HEADER + MAX_FRAME) {
                Ok(mut packet) if packet.len() > HEADER => {
                    let (header, frame) = packet.split_at_mut(HEADER);
                    // No segmentation offload is offered, so GSO must be none.
                    let mut ok = header[1] == GSO_NONE;
                    if ok && header[0] & HDR_F_NEEDS_CSUM != 0 {
                        let start = u16::from_le_bytes([header[6], header[7]]) as usize;
                        let offset = u16::from_le_bytes([header[8], header[9]]) as usize;
                        ok = complete_checksum(frame, start, offset);
                        stats.2 += 1;
                    }
                    if ok {
                        stats.0 += 1;
                        stats.1 += frame.len() as u64;
                        self.backend.send(frame);
                    } else {
                        warn!("virtio-net: dropped a malformed frame from the guest");
                    }
                }
                Ok(_) => {}
                Err(e) => warn!("virtio-net: {e}"),
            }
            if queue.add_used(chain.head, 0).is_err() {
                break;
            }
            used = true;
        }
        let irq = used && queue.needs_interrupt();
        if irq {
            interrupt.signal_used();
        }
        let c = &self.tx_counters;
        c.frames.fetch_add(stats.0, Ordering::Relaxed);
        c.bytes.fetch_add(stats.1, Ordering::Relaxed);
        c.csums.fetch_add(stats.2, Ordering::Relaxed);
        c.irqs.fetch_add(irq as u64, Ordering::Relaxed);
    }

    fn log_stats(&self) {
        if self.opts.stats >= 2 {
            let rx = self.rx.lock().unwrap();
            info!("virtio-net: stats {:?}", rx.stats.with_tx(&self.tx_counters));
        }
    }
}

impl Drop for Net {
    fn drop(&mut self) {
        self.log_stats();
    }
}

impl VirtioDevice for Net {
    fn device_id(&self) -> u32 {
        ID_NET
    }

    fn features(&self) -> u64 {
        let mut f = F_VERSION_1 | F_INDIRECT_DESC | F_MAC | F_STATUS;
        if self.opts.csum {
            f |= F_CSUM;
        }
        if self.opts.guest_csum {
            f |= F_GUEST_CSUM;
        }
        if self.opts.mergeable {
            f |= F_MRG_RXBUF;
        }
        if self.mtu.is_some() {
            f |= F_MTU;
        }
        f
    }

    fn queue_max_sizes(&self) -> &[u16] {
        &[QUEUE_SIZE, QUEUE_SIZE]
    }

    fn read_config(&self, offset: u64, data: &mut [u8]) {
        // mac, status, max_virtqueue_pairs, mtu.
        let mut config = [0u8; 12];
        config[..6].copy_from_slice(&self.mac);
        config[6..8].copy_from_slice(&STATUS_LINK_UP.to_le_bytes());
        config[8..10].copy_from_slice(&1u16.to_le_bytes());
        config[10..12].copy_from_slice(&self.mtu.unwrap_or(ETHERNET_MTU).to_le_bytes());
        read_config_bytes(&config, offset, data);
    }

    fn activate(&mut self, activation: Activation) {
        let mut queues = activation.queues.into_iter();
        let (Some(rx), Some(tx)) = (queues.next(), queues.next()) else {
            return;
        };
        let features = activation.features;
        {
            let mut r = self.rx.lock().unwrap();
            r.queue = Some((rx, activation.interrupt.clone()));
            r.features = features;
        }
        self.tx = Some((tx, activation.interrupt));
        if self.opts.stats >= 1 {
            info!(
                "virtio-net: driver accepted features {features:#x} (mtu {}, mergeable {}, checksums tx {} rx {})",
                if features & F_MTU != 0 {
                    self.mtu.unwrap_or(ETHERNET_MTU)
                } else {
                    ETHERNET_MTU
                },
                features & F_MRG_RXBUF != 0,
                features & F_CSUM != 0,
                features & F_GUEST_CSUM != 0
            );
        }
    }

    fn notify(&mut self, index: u16) {
        match index {
            0 => {
                let was = self.congested.load(Ordering::Relaxed);
                self.rx.lock().unwrap().flush();
                if was && !self.congested.load(Ordering::Relaxed) {
                    self.backend.rx_ready();
                }
            }
            1 => self.transmit(),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.log_stats();
        let mut rx = self.rx.lock().unwrap();
        rx.queue = None;
        rx.features = 0;
        rx.backlog.clear();
        rx.backlog_bytes = 0;
        rx.unsignalled = false;
        rx.update_congestion();
        drop(rx);
        self.tx = None;
        self.backend.rx_ready();
    }
}

#[cfg(test)]
mod tests {
    use super::super::queue::QueueConfig;
    use super::super::queue::testing::*;
    use super::*;
    use crate_core::irq::{IrqLine, LevelRecorder};
    use std::sync::OnceLock;
    use std::sync::atomic::AtomicUsize;

    #[derive(Default)]
    struct Loop {
        sent: Mutex<Vec<Vec<u8>>>,
        sink: OnceLock<Arc<dyn FrameSink>>,
        mtu: Option<u16>,
        flushes: bool,
        ready: AtomicUsize,
    }

    impl NetBackend for Loop {
        fn start(&self, sink: Arc<dyn FrameSink>) {
            let _ = self.sink.set(sink);
        }
        fn send(&self, frame: &[u8]) {
            self.sent.lock().unwrap().push(frame.to_vec());
        }
        fn mtu(&self) -> u16 {
            self.mtu.unwrap_or(ETHERNET_MTU)
        }
        fn flushes(&self) -> bool {
            self.flushes
        }
        fn rx_ready(&self) {
            self.ready.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn rx_config() -> QueueConfig {
        let base = DATA + 0x8_0000;
        QueueConfig {
            size: 8,
            ready: true,
            desc: base,
            driver: base + 0x1000,
            device: base + 0x2000,
        }
    }

    struct Rig {
        dev: Net,
        backend: Arc<Loop>,
        memory: Arc<GuestMemory>,
        irq: Arc<LevelRecorder>,
    }

    /// A device whose driver accepted its offer masked by `accept`.
    fn rig(backend: Loop, opts: NetOptions, accept: u64) -> Rig {
        let memory = memory();
        let backend = Arc::new(backend);
        let mut dev = Net::with_options(backend.clone(), [2, 0x63, 0x72, 0x61, 0x74, 0x65], opts);
        let irq = Arc::new(LevelRecorder::default());
        let interrupt = Interrupt::new(IrqLine::new(irq.clone(), 0));
        let features = dev.features() & accept;
        dev.activate(Activation {
            memory: memory.clone(),
            queues: vec![
                Queue::new(memory.clone(), rx_config()),
                Queue::new(memory.clone(), config(8)),
            ],
            interrupt,
            features,
        });
        Rig {
            dev,
            backend,
            memory,
            irq,
        }
    }

    fn big_mtu() -> Loop {
        Loop {
            mtu: Some(65520),
            ..Loop::default()
        }
    }

    fn net() -> (Net, Arc<Loop>, Arc<GuestMemory>) {
        let r = rig(Loop::default(), NetOptions::LEGACY, !0);
        (r.dev, r.backend, r.memory)
    }

    #[test]
    fn reports_its_mac_and_link() {
        let (dev, ..) = net();
        let mut config = [0; 8];
        dev.read_config(0, &mut config);
        assert_eq!(config, [2, 0x63, 0x72, 0x61, 0x74, 0x65, 1, 0]);
    }

    #[test]
    fn transmits_frames_without_their_header() {
        let (mut dev, backend, memory) = net();
        let mut driver = Driver::new(memory.clone(), 8);
        memory.write(DATA, &[0; HEADER]).unwrap();
        memory.write(DATA + 0x100, b"frame").unwrap();
        driver.offer(&[(DATA, HEADER as u32, false), (DATA + 0x100, 5, false)]);
        dev.notify(1);
        assert_eq!(*backend.sent.lock().unwrap(), vec![b"frame".to_vec()]);
        assert_eq!(driver.take_used().map(|u| u.1), Some(0));
    }

    #[test]
    fn holds_frames_until_buffers_are_posted() {
        for opts in [NetOptions::LEGACY, NetOptions::FAST] {
            let r = rig(Loop::default(), opts, !0);
            let (mut dev, backend, memory) = (r.dev, r.backend, r.memory);
            let sink = backend.sink.get().unwrap().clone();
            sink.deliver(b"early");
            let mut driver = Driver::at(memory.clone(), rx_config());
            assert_eq!(driver.take_used(), None);
            let head = driver.offer(&[(DATA + 0x4000, 2048, true)]);
            dev.notify(0);
            assert_eq!(driver.take_used(), Some((head, (HEADER + 5) as u32)));
            let mut got = [0; HEADER + 5];
            memory.read(DATA + 0x4000, &mut got).unwrap();
            assert_eq!(&got[HEADER - 2..HEADER], &[1, 0], "num_buffers");
            assert_eq!(&got[HEADER..], b"early");
            assert_eq!(got[0] == HDR_F_DATA_VALID, opts.guest_csum);

            // With a buffer already posted, a frame goes straight in.
            let head = driver.offer(&[(DATA + 0x5000, 2048, true)]);
            sink.deliver(b"second");
            assert_eq!(driver.take_used(), Some((head, (HEADER + 6) as u32)));
            assert!(r.irq.level(0));
        }
    }

    #[test]
    fn options_come_from_the_environment() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            NetOptions::from_lookup(move |k| {
                pairs.iter().find(|p| p.0 == k).map(|p| p.1.to_string())
            })
        };
        assert_eq!(env(&[]), NetOptions::FAST);
        assert_eq!(env(&[("CRATE_NET_FAST", "0")]), NetOptions::LEGACY);
        let o = env(&[("CRATE_NET_CSUM", "0"), ("CRATE_NET_BACKLOG", "64")]);
        assert!(!o.csum && o.guest_csum && o.mergeable && o.batch);
        assert_eq!(o.backlog_frames, 64);
        let o = env(&[("CRATE_NET_FAST", "0"), ("CRATE_NET_MRG", "1")]);
        assert!(o.mergeable && !o.csum);
        assert_eq!(env(&[("CRATE_NET_STATS", "0")]).stats, 0);
        assert_eq!(env(&[("CRATE_NET_STATS", "7")]).stats, 2);
    }

    #[test]
    fn offers_the_backends_mtu_and_offloads() {
        const OFFLOADS: u64 = F_CSUM | F_GUEST_CSUM | F_MTU | F_MRG_RXBUF;
        let r = rig(big_mtu(), NetOptions::FAST, !0);
        assert_eq!(r.dev.features() & OFFLOADS, OFFLOADS);
        let mut config = [0; 12];
        r.dev.read_config(0, &mut config);
        assert_eq!(u16::from_le_bytes([config[10], config[11]]), 65520);
        // A backend at Ethernet's MTU gets no MTU feature; legacy offers nothing.
        let r = rig(Loop::default(), NetOptions::FAST, !0);
        assert_eq!(r.dev.features() & F_MTU, 0);
        let r = rig(big_mtu(), NetOptions::LEGACY, !0);
        assert_eq!(r.dev.features() & OFFLOADS, 0);
    }

    #[test]
    fn spreads_a_big_frame_over_mergeable_buffers() {
        let r = rig(big_mtu(), NetOptions::FAST, !0);
        let mut dev = r.dev;
        let sink = r.backend.sink.get().unwrap().clone();
        let mut driver = Driver::at(r.memory.clone(), rx_config());
        let frame: Vec<u8> = (0..5000u32).map(|i| (i * 7) as u8).collect();
        // Two 2 KiB buffers are not enough: the frame waits, nothing is used.
        let h0 = driver.offer(&[(DATA, 2048, true)]);
        let h1 = driver.offer(&[(DATA + 0x1000, 2048, true)]);
        sink.deliver(&frame);
        assert_eq!(driver.take_used(), None);
        let h2 = driver.offer(&[(DATA + 0x2000, 2048, true)]);
        dev.notify(0);
        assert_eq!(driver.take_used(), Some((h0, 2048)));
        assert_eq!(driver.take_used(), Some((h1, 2048)));
        assert_eq!(
            driver.take_used(),
            Some((h2, (HEADER + 5000 - 4096) as u32))
        );
        let mut got = vec![0; 2048 * 3];
        for i in 0..3 {
            r.memory
                .read(DATA + 0x1000 * i as u64, &mut got[2048 * i..2048 * (i + 1)])
                .unwrap();
        }
        assert_eq!(got[0], HDR_F_DATA_VALID, "checksum-valid");
        assert_eq!(&got[HEADER - 2..HEADER], &[3, 0], "num_buffers");
        assert_eq!(&got[HEADER..HEADER + 5000], &frame[..]);
        assert!(r.irq.level(0));
    }

    #[test]
    fn batches_interrupts_until_the_backend_flushes() {
        let backend = Loop {
            flushes: true,
            ..Loop::default()
        };
        let r = rig(backend, NetOptions::FAST, !0);
        let sink = r.backend.sink.get().unwrap().clone();
        let mut driver = Driver::at(r.memory.clone(), rx_config());
        driver.offer(&[(DATA, 2048, true)]);
        driver.offer(&[(DATA + 0x1000, 2048, true)]);
        sink.deliver(b"one");
        sink.deliver(b"two");
        assert!(driver.take_used().is_some(), "published at once");
        assert!(!r.irq.level(0), "but no interrupt yet");
        sink.flush();
        assert!(r.irq.level(0));
        assert!(driver.take_used().is_some());
    }

    /// The UDP/IPv4 pseudo-header's sum for 10.0.2.15 -> 10.0.2.2.
    fn pseudo(udp_len: usize) -> u64 {
        ones_sum(&[10, 0, 2, 15, 10, 0, 2, 2, 0, 17], udp_len as u64)
    }

    #[test]
    fn completes_transmit_checksums() {
        let r = rig(Loop::default(), NetOptions::FAST, !0);
        let mut dev = r.dev;
        let memory = r.memory;
        // A UDP/IPv4 frame with the pseudo-header's sum in the checksum field,
        // as Linux leaves it.
        let mut frame = vec![0u8; ETH_HLEN];
        frame[12..14].copy_from_slice(&[0x08, 0x00]);
        let payload = b"hello, checksum";
        let udp_len = 8 + payload.len();
        let mut ip = vec![
            0x45, 0, 0, 0, 0, 0, 0x40, 0, 64, 17, 0, 0, 10, 0, 2, 15, 10, 0, 2, 2,
        ];
        ip[2..4].copy_from_slice(&((20 + udp_len) as u16).to_be_bytes());
        frame.extend_from_slice(&ip);
        let mut udp = vec![0x30, 0x39, 0, 53, 0, 0, 0, 0];
        udp[4..6].copy_from_slice(&(udp_len as u16).to_be_bytes());
        udp.extend_from_slice(payload);
        udp[6..8].copy_from_slice(&fold(pseudo(udp_len)).to_be_bytes());
        frame.extend_from_slice(&udp);
        let mut header = [0u8; HEADER];
        header[0] = HDR_F_NEEDS_CSUM;
        header[6..8].copy_from_slice(&((ETH_HLEN + 20) as u16).to_le_bytes());
        header[8..10].copy_from_slice(&6u16.to_le_bytes());
        memory.write(DATA, &header).unwrap();
        memory.write(DATA + 0x100, &frame).unwrap();
        let mut driver = Driver::new(memory.clone(), 8);
        driver.offer(&[
            (DATA, HEADER as u32, false),
            (DATA + 0x100, frame.len() as u32, false),
        ]);
        dev.notify(1);
        let sent = r.backend.sent.lock().unwrap()[0].clone();
        // The receiver's check: pseudo-header + segment sums to all ones.
        let seg = &sent[ETH_HLEN + 20..];
        assert_eq!(fold(ones_sum(seg, pseudo(udp_len))), 0xffff);
        assert_eq!(&sent[..ETH_HLEN + 26], &frame[..ETH_HLEN + 26]);
        assert_eq!(&seg[8..], payload);

        // A checksum offset past the frame drops it.
        header[8..10].copy_from_slice(&600u16.to_le_bytes());
        memory.write(DATA, &header).unwrap();
        driver.offer(&[
            (DATA, HEADER as u32, false),
            (DATA + 0x100, frame.len() as u32, false),
        ]);
        dev.notify(1);
        assert_eq!(r.backend.sent.lock().unwrap().len(), 1);
    }

    #[test]
    fn fragments_big_ipv4_frames_for_a_guest_without_the_mtu() {
        // The driver accepts everything but the MTU.
        let r = rig(big_mtu(), NetOptions::FAST, !F_MTU);
        let sink = r.backend.sink.get().unwrap().clone();
        let mut driver = Driver::at(r.memory.clone(), rx_config());
        for i in 0..8 {
            driver.offer(&[(DATA + 0x1000 * i, 2048, true)]);
        }
        let mut frame = vec![0u8; ETH_HLEN];
        frame[12..14].copy_from_slice(&[0x08, 0x00]);
        let data: Vec<u8> = (0..3000u32).map(|i| i as u8).collect();
        let mut ip = vec![
            0x45, 0, 0, 0, 0x12, 0x34, 0, 0, 64, 17, 0, 0, 10, 0, 2, 2, 10, 0, 2, 15,
        ];
        ip[2..4].copy_from_slice(&((20 + data.len()) as u16).to_be_bytes());
        frame.extend_from_slice(&ip);
        frame.extend_from_slice(&data);
        sink.deliver(&frame);
        let mut joined = Vec::new();
        let mut n = 0;
        while let Some((head, len)) = driver.take_used() {
            let mut buf = vec![0; len as usize];
            r.memory
                .read(DATA + 0x1000 * head as u64, &mut buf)
                .unwrap();
            let f = &buf[HEADER..];
            assert!(f.len() <= ETH_HLEN + 1500);
            let h = &f[ETH_HLEN..ETH_HLEN + 20];
            assert_eq!(fold(ones_sum(h, 0)), 0xffff, "header checksum");
            let off = u16::from_be_bytes([h[6], h[7]]);
            assert_eq!((off & 0x1fff) as usize * 8, joined.len());
            assert_eq!(off & 0x2000 != 0, n < 2, "more fragments");
            joined.extend_from_slice(&f[ETH_HLEN + 20..]);
            n += 1;
        }
        assert_eq!(n, 3);
        assert_eq!(joined, data);
        // Don't-fragment frames are dropped rather than cut.
        frame[ETH_HLEN + 6] = 0x40;
        assert!(fragment_ipv4(&frame, 1500).is_none());
    }

    #[test]
    fn caps_the_backlog_and_asks_the_backend_to_pause() {
        let opts = NetOptions {
            backlog_frames: 4,
            ..NetOptions::FAST
        };
        let r = rig(Loop::default(), opts, !0);
        let mut dev = r.dev;
        let sink = r.backend.sink.get().unwrap().clone();
        for i in 0..6u8 {
            sink.deliver(&[i; 20]);
        }
        assert!(sink.congested());
        let mut driver = Driver::at(r.memory.clone(), rx_config());
        for i in 0..8 {
            driver.offer(&[(DATA + 0x1000 * i, 2048, true)]);
        }
        dev.notify(0);
        assert!(!sink.congested());
        assert_eq!(r.backend.ready.load(Ordering::Relaxed), 1);
        let mut firsts = Vec::new();
        while let Some((head, _)) = driver.take_used() {
            let mut b = [0u8; 1];
            r.memory
                .read(DATA + 0x1000 * head as u64 + HEADER as u64, &mut b)
                .unwrap();
            firsts.push(b[0]);
        }
        assert_eq!(firsts, vec![2, 3, 4, 5], "the oldest went first");
    }

    #[test]
    fn checksums_match_a_byte_at_a_time_sum() {
        let data: Vec<u8> = (0..1001u32).map(|i| (i * 131 + 7) as u8).collect();
        for len in [0, 1, 2, 3, 4, 5, 63, 1000, 1001] {
            let d = &data[..len];
            let mut s = 0u64;
            for pair in d.chunks(2) {
                s += ((pair[0] as u64) << 8) | pair.get(1).copied().unwrap_or(0) as u64;
            }
            assert_eq!(fold(ones_sum(d, 0)), fold(s), "len {len}");
        }
    }
}
