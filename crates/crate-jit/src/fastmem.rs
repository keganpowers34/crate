// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Fastmem (prototype, Linux, `CRATE_JIT_FASTMEM=1`): the host's MMU checks
//! EL0 loads and stores instead of the software TLB.
//!
//! Each CPU reserves a few windows of host address space, `WIN_SIZE` bytes
//! (the guest's whole 39-bit user range) each, followed by a guard, all
//! `PROT_NONE`. A window belongs to one guest address space (ASID and TTBR0,
//! as the jump cache's contexts); the running one's base is in
//! `CpuState::fm_base`. EL0 code translated with fastmem accesses guest VA
//! `va` at `fm_base + va` once `LSR #WIN_BITS` + `CBNZ` sent every `va` of
//! 2^WIN_BITS or more to the slow path (an address outside the guest's user
//! range, or a tagged one, which the guest's MMU faults or untags): a test
//! and the access, where the software TLB took a lookup of five or six
//! instructions. The test uses no flags (the host's hold the guest's).
//!
//! A window maps guest pages only: a page of guest RAM (a page of the memfd
//! that backs it, see `crate_host::ram::MemfdRam`) is mapped at its guest
//! VA's offset in the window once a walk of the guest's tables at EL0 found
//! it, read-only unless the guest's entry lets EL0 write it. Everything else
//! in a window is `PROT_NONE`: an access there faults, and the `SIGSEGV`
//! handler either maps the page (the walk allows the access: the host
//! instruction runs again) or sends the code to the access's slow path, the
//! same out-of-line call a software-TLB miss makes, which does the access or
//! raises the guest's exception.
//!
//! The windows follow the guest's TLB maintenance as the software TLBs do:
//! a TLBI of a VA unmaps that page (or the block that holds it) in the
//! windows of its ASID, a TLBI of an ASID empties that ASID's windows, and
//! VMALLE1 or an MMU change empties all. A context switch only changes
//! `fm_base`. So a window may hold a translation the guest changed without a
//! TLBI yet, exactly as a TLB may.
//!
//! Isolation (SECURITY.md): the only host pages ever mapped into the
//! reservation are pages of the guest RAM file, at offsets inside a RAM
//! region; the test keeps every address translated code forms within
//! `fm_base .. fm_base + WIN_SIZE + span` (span < 64 KiB), inside the window
//! and its guard; a window is never unmapped, only re-reserved with
//! `PROT_NONE` (`MAP_FIXED` replaces atomically), so no other host mapping can
//! land in it. TLBIs other CPUs post reach a window before its address space
//! runs again (`Smp::peek_tlb`). See docs/FASTMEM.md for the whole argument.

use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::cache::FastHasher;
use crate_core::memory::GuestMemory;

/// log2 of a window's size: the guest's EL0 range with TCR_EL1.T0SZ = 25
/// (CONFIG_ARM64_VA_BITS_39).
pub(crate) const WIN_BITS: u32 = 39;
pub(crate) const WIN_SIZE: u64 = 1 << WIN_BITS;
pub(crate) const WIN_MASK: u64 = WIN_SIZE - 1;
/// After each window: more than any access or group of accesses reaches past
/// its (masked) address.
const GUARD: u64 = 1 << 21;
const STRIDE: u64 = WIN_SIZE + GUARD;
const PAGE: u64 = 4096;
/// `MAP_POPULATE` where there is one (Linux; fastmem is Linux-only so far,
/// but the module builds everywhere).
#[cfg(target_os = "linux")]
const POPULATE: i32 = libc::MAP_POPULATE;
#[cfg(not(target_os = "linux"))]
const POPULATE: i32 = 0;

/// Whether fastmem is on (`CRATE_JIT_FASTMEM=1`, Linux, 4 KiB host pages).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("CRATE_JIT_FASTMEM").is_ok_and(|v| v == "1");
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
        asked && cfg!(target_os = "linux") && page == PAGE
    })
}

/// `CRATE_JIT_FASTMEM_MASK=1` (measurements only, not architectural):
/// translated code masks the address to the window (`va & WIN_MASK`)
/// instead of testing that bits 63..39 are clear, so an address outside
/// the guest's 39-bit user range reaches the page its low bits name in the
/// same window (the process's own memory) instead of faulting, and a
/// tagged pointer is served from the window. By default (the test) every
/// such address takes the slow path: the guest's MMU faults it, or the
/// walk serves the tagged access (TCR_EL1.TBI0).
pub(crate) fn mask_mode() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CRATE_JIT_FASTMEM_MASK").is_ok_and(|v| v == "1"))
}

/// `CRATE_JIT_FASTMEM_X18=1` (Linux): the running window's base lives in host
/// X18 (reloaded on every way back from Rust into translated code), so an
/// access needs no load of it. iOS reserves X18; there a port would give up
/// one of X15..X17 instead.
pub(crate) fn x18() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        enabled()
            && cfg!(target_os = "linux")
            && std::env::var("CRATE_JIT_FASTMEM_X18").is_ok_and(|v| v == "1")
    })
}

/// `CRATE_JIT_FASTMEM_AROUND=N` (a power of two, default 16; 0 or 1: off):
/// a fault that maps a page also maps the other pages of its aligned group
/// of N that the guest's tables let EL0 read now, saving their own faults.
pub(crate) fn around() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CRATE_JIT_FASTMEM_AROUND")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(16)
            .next_power_of_two()
            .min(512)
    })
}

/// `CRATE_JIT_FASTMEM_AFTER_MS=N` (default 20): an address space runs code
/// translated with fastmem only once it has run N ms of host time. Before,
/// it runs the software-TLB translation and has no window, so a short-lived
/// process (a fork, an exec of a small tool) never pays for mapping pages:
/// a page costs a fault (~1.4 us), a map (~2.5 us) and its share of the
/// window's clearing (~3.5 us) where the software TLB fills it in ~0.15 us.
pub(crate) fn after_ns() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CRATE_JIT_FASTMEM_AFTER_MS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map_or(20_000_000, |ms| (ms * 1e6) as u64)
    })
}

/// `CRATE_JIT_FASTMEM_HOT=N` (default 0: every page at once): a promoted
/// address space runs the fastmem translation of a block only once the guest
/// code page it is in is hot, that is, a timer kick found a promoted address
/// space running there N times. Code that runs once or twice (start-up,
/// imports) then keeps its software-TLB translation. Off by default: kicks
/// come too seldom to find the hot code of a flat profile (python's
/// interpreter), which then loses its gain.
pub(crate) fn hot_samples() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CRATE_JIT_FASTMEM_HOT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// Host pages mapped into windows, over every CPU, and the most there may be
/// (each may be a mapping of its own: the kernel's `vm.max_map_count`).
static MAPPED: AtomicUsize = AtomicUsize::new(0);

fn budget() -> usize {
    static B: OnceLock<usize> = OnceLock::new();
    *B.get_or_init(|| {
        if let Some(n) = std::env::var("CRATE_JIT_FASTMEM_PAGES")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            return n;
        }
        let max = std::fs::read_to_string("/proc/sys/vm/max_map_count")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(65530);
        max.saturating_sub(16384).max(4096)
    })
}

#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct FmStats {
    /// Faults in a window, pages mapped by the handler, faults sent to the
    /// slow path, pages mapped by a slow-path fill.
    pub faults: u64,
    pub fault_maps: u64,
    /// Pages mapped around a fault's (`around`).
    pub around_maps: u64,
    pub redirects: u64,
    pub fill_maps: u64,
    /// Pages unmapped by TLBIs, windows emptied, windows taken from another
    /// address space, context switches.
    pub unmaps: u64,
    pub clears: u64,
    pub evictions: u64,
    pub selects: u64,
    /// Address spaces that ran long enough to get a window.
    pub promotions: u64,
    /// After a TLBI of the running address space: pages kept as they were,
    /// and pages made read-only, by `revalidate`.
    pub kept: u64,
    pub downgrades: u64,
    /// Timer kicks that found a promoted address space at EL0, and guest
    /// code pages that became hot from them (`hot_samples`).
    pub samples: u64,
    pub hot_pages: u64,
    /// Times a fastmem address space started resting (it mapped pages too
    /// fast), and ran fastmem code again after.
    pub rests: u64,
    pub wakes: u64,
}

type FastSet = HashSet<u64, BuildHasherDefault<FastHasher>>;
type FastMap = HashMap<u64, (u64, bool), BuildHasherDefault<FastHasher>>;

/// How often (ns of its own run time, at the next timer kick) a running
/// fastmem address space's map rate is checked, and how long it rests from
/// fastmem when it was too high (doubling each time, halving per good check):
/// `CRATE_JIT_FASTMEM_CHECK_MS` (default 3) and `CRATE_JIT_FASTMEM_REST_MS`
/// (default 20; at most 32 times that).
fn env_ms(name: &str, default: f64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .map_or((default * 1e6) as u64, |ms| (ms * 1e6) as u64)
}

fn check_ns() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_ms("CRATE_JIT_FASTMEM_CHECK_MS", 3.0))
}

fn rest_min_ns() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_ms("CRATE_JIT_FASTMEM_REST_MS", 20.0).max(1))
}

/// `CRATE_JIT_FASTMEM_MAX_MAPS=N` (default 20; 0: no limit): the pages a ms
/// an address space may map into its window before it rests (see `tick`).
pub(crate) fn max_maps() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CRATE_JIT_FASTMEM_MAX_MAPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20)
    })
}

/// What a CPU knows of an address space (see `Fastmem::tick`).
#[derive(Default, Clone, Copy)]
struct Space {
    /// Host run time.
    ns: u64,
    /// Ran long enough to get a window.
    promoted: bool,
    /// Runs fastmem code (not resting).
    active: bool,
    /// The run time the current check started at, and the pages mapped
    /// and the lookups that left translated code since.
    from: u64,
    maps: u64,
    misses: u64,
    /// The current rest, and the run time it ends at.
    rest: u64,
    until: u64,
}

impl Space {
    fn promote(&mut self) {
        self.promoted = true;
        self.active = true;
        self.from = self.ns;
        self.maps = 0;
        self.misses = 0;
    }
}

/// `CRATE_JIT_FASTMEM_MAX_MISSES=N` (default 50; 0: no gate): an address
/// space starts (or, after a rest, resumes) running fastmem code only when,
/// over the last few ms of its run time, its EL0 lookups left translated code
/// fewer than N times a ms. A program starting or importing runs new code
/// all the time (every block is new to its jump cache), and touches new
/// memory as it goes; a loop runs the same blocks.
pub(crate) fn max_misses() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CRATE_JIT_FASTMEM_MAX_MISSES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(50)
    })
}

#[derive(Default)]
struct Win {
    key: Option<(u16, u64)>,
    /// Guest page numbers (VA >> 12) mapped: the physical page, and whether
    /// writable.
    pages: FastMap,
    /// Blocks (log2 size << 56 | VA >> size) pages were mapped from.
    blocks: FastSet,
    block_shifts: u64,
    stamp: u64,
}

/// One CPU's windows.
pub(crate) struct Fastmem {
    base: u64,
    len: u64,
    nwin: usize,
    wins: Vec<Win>,
    /// The window in use (`nwin`: the dead one, never mapped).
    current: usize,
    clock: u64,
    /// RAM regions: guest base, size, file, offset in the file.
    regions: Vec<(u64, u64, i32, u64)>,
    /// The guest's EL0 range fits a window (T0SZ >= 25).
    pub va_ok: bool,
    pub stats: FmStats,
    /// The last fault the handler mapped a page for, so one that repeats
    /// (the mapping did not help) goes to the slow path.
    pub last_fault: (u64, u64),
    /// Host run time per address space (`after_ns`), and whether it has
    /// been promoted to fastmem code; the running one and since when.
    contexts: HashMap<(u16, u64), Space, BuildHasherDefault<FastHasher>>,
    running: Option<(u16, u64)>,
    since: std::time::Instant,
    /// Pages mapped, and EL0 lookups that left translated code, since the
    /// last `account`.
    maps_now: u64,
    misses_now: u64,
    /// `max_maps`, `max_misses` (0 in tests: no limit).
    pub max_maps: u64,
    pub max_misses: u64,
    /// Run time needed (`after_ns`; 0 in tests: at once).
    pub after: u64,
    /// Samples a guest code page (physical page number) needs to be hot
    /// (`hot_samples`; 0: every page is), the samples so far, and the hot
    /// pages. Physical, so a library's hot code stays hot for the next
    /// process that runs it.
    pub hot_need: u32,
    samples: HashMap<u64, u32, BuildHasherDefault<FastHasher>>,
    hot: FastSet,
}

// SAFETY: the reservation is this value's own; a Cpu moves between threads
// only while no translated code of it runs.
unsafe impl Send for Fastmem {}

/// Host time spent (ns, with `CRATE_JIT_STATS`) re-reserving window pages
/// (unmaps), mapping pages, and in the fault handler as a whole.
pub(crate) static UNMAP_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static MAP_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static FAULT_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CRATE_JIT_STATS").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// Runs `f`, adding its host time to `to` when timing.
pub(crate) fn timed<T>(to: &AtomicU64, f: impl FnOnce() -> T) -> T {
    if !timing() {
        return f();
    }
    let t = std::time::Instant::now();
    let r = f();
    to.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

/// Reserves `len` bytes at `at` (or anywhere) with no access, or aborts: a
/// window must never be left unreserved, where another mapping could land.
fn reserve(at: u64, len: u64) -> u64 {
    timed(&UNMAP_NS, || reserve_now(at, len))
}

fn reserve_now(at: u64, len: u64) -> u64 {
    let fixed = if at != 0 { libc::MAP_FIXED } else { 0 };
    // SAFETY: a private, inaccessible anonymous mapping, at `at` only within
    // our own reservation.
    let p = unsafe {
        libc::mmap(
            at as *mut libc::c_void,
            len as usize,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | fixed,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        if at != 0 {
            crate_core::error!(
                "fastmem: re-reserving {len:#x} bytes at {at:#x} failed ({}): stopping",
                std::io::Error::last_os_error()
            );
            std::process::abort();
        }
        return 0;
    }
    p as u64
}

impl Fastmem {
    /// The windows for one CPU, if fastmem is on and guest RAM can be mapped.
    pub fn new(mem: &GuestMemory) -> Option<Box<Self>> {
        if !enabled() {
            return None;
        }
        Self::create(mem)
    }

    /// The windows, whatever the environment says (tests).
    pub fn create(mem: &GuestMemory) -> Option<Box<Self>> {
        let regions: Vec<_> = mem
            .regions()
            .iter()
            .filter_map(|r| {
                r.map_fd()
                    .map(|(fd, off)| (r.guest_base(), r.size(), fd, off))
            })
            .collect();
        if regions.is_empty() {
            crate_core::warn!("fastmem: guest RAM is not a file; off");
            return None;
        }
        let nwin = std::env::var("CRATE_JIT_FASTMEM_WINDOWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8usize)
            .clamp(1, 64);
        let len = (nwin as u64 + 1) * STRIDE;
        let base = reserve(0, len);
        if base == 0 {
            crate_core::warn!(
                "fastmem: reserving {} GiB failed ({}); off",
                len >> 30,
                std::io::Error::last_os_error()
            );
            return None;
        }
        install_handler();
        let mut wins = Vec::with_capacity(nwin);
        wins.resize_with(nwin, Win::default);
        Some(Box::new(Fastmem {
            base,
            len,
            nwin,
            wins,
            current: nwin,
            clock: 0,
            regions,
            va_ok: false,
            stats: FmStats::default(),
            last_fault: (0, 0),
            contexts: HashMap::default(),
            running: None,
            since: std::time::Instant::now(),
            maps_now: 0,
            misses_now: 0,
            max_maps: max_maps(),
            max_misses: max_misses(),
            after: after_ns(),
            hot_need: hot_samples(),
            samples: HashMap::default(),
            hot: FastSet::default(),
        }))
    }

    /// Whether code in the guest physical page `pa` runs its fastmem
    /// translation in a promoted address space.
    pub fn hot(&self, pa: u64) -> bool {
        self.hot_need == 0 || self.hot.contains(&(pa >> 12))
    }

    /// A timer kick found the running address space at EL0 in code at
    /// physical `pa`: counts it if the space is promoted. Returns whether
    /// the page just became hot.
    pub fn sample(&mut self, pa: u64) -> bool {
        if self.hot_need == 0 || !self.promoted() {
            return false;
        }
        self.stats.samples += 1;
        let page = pa >> 12;
        if self.hot.contains(&page) {
            return false;
        }
        if self.samples.len() > 65536 {
            self.samples.clear();
        }
        let n = self.samples.entry(page).or_insert(0);
        *n += 1;
        if *n < self.hot_need {
            return false;
        }
        self.samples.remove(&page);
        if self.hot.len() >= 16384 {
            // A hint only: start over rather than grow without bound.
            self.hot.clear();
        }
        self.hot.insert(page);
        self.stats.hot_pages += 1;
        true
    }

    fn win_base(&self, i: usize) -> u64 {
        self.base + i as u64 * STRIDE
    }

    /// The address space `key` runs from now (`None`: the MMU is off): the
    /// base translated code uses, a window if it is promoted, else the dead
    /// one.
    pub fn switch(&mut self, key: Option<(u16, u64)>) -> u64 {
        self.account();
        if self.contexts.len() > 4096 {
            // Many short-lived ones since the last VMALLE1: keep the
            // promoted.
            self.contexts.retain(|_, e| e.promoted);
        }
        self.running = key.filter(|_| self.va_ok);
        let promoted = match self.running {
            Some(k) => {
                let (after, gate) = (self.after, self.max_misses != 0);
                let e = self.contexts.entry(k).or_default();
                // With the gate on, only `tick` promotes (it needs a
                // stretch of the space's run time to judge).
                if !gate && !e.promoted && e.ns >= after {
                    e.promote();
                    self.stats.promotions += 1;
                }
                e.promoted
            }
            None => false,
        };
        self.select(if promoted { self.running } else { None })
    }

    /// Adds the time since the last switch to the running address space,
    /// and the pages mapped for it meanwhile.
    fn account(&mut self) {
        let now = std::time::Instant::now();
        let ns = now.duration_since(self.since).as_nanos() as u64;
        self.since = now;
        let maps = std::mem::take(&mut self.maps_now);
        let misses = std::mem::take(&mut self.misses_now);
        if let Some(k) = self.running {
            if let Some(e) = self.contexts.get_mut(&k) {
                e.ns = e.ns.saturating_add(ns);
                e.maps += maps;
                e.misses += misses;
            }
        }
    }

    /// Whether the running address space runs fastmem code: promoted, and
    /// not resting from it (see `tick`).
    pub fn promoted(&self) -> bool {
        self.running
            .and_then(|k| self.contexts.get(&k))
            .is_some_and(|e| e.promoted && e.active)
    }

    /// From the dispatcher, at each timer kick: the running address space if
    /// it has just started or stopped running fastmem code (its base is then
    /// in `fm_base`, and the caller makes its jump-cache entries go, so the
    /// next lookups find the blocks of the other kind).
    ///
    /// It starts once it has run `after` (a new process does not pay for
    /// mapping pages, nor for translating its code a second time), and rests
    /// for a while whenever it maps pages faster than `max_maps` a ms: a
    /// phase that touches new memory all the time (a program starting,
    /// importing, allocating) loses more on mapping pages (~2 us to map,
    /// ~3 us to unmap, a fault ~1.5 us) than fastmem saves it. Its window
    /// stays (the code it still runs uses it, and TLBIs keep it right).
    pub fn tick(&mut self, fm_base: &mut u64) -> Option<(u16, u64)> {
        let k = self.running?;
        self.account();
        let (after, max, misses, check) = (self.after, self.max_maps, self.max_misses, check_ns());
        let e = self.contexts.get_mut(&k)?;
        let span = e.ns.saturating_sub(e.from);
        // Over the last few ms of its own run time: few lookups that left
        // translated code (a jump-cache miss is code this address space has
        // not run yet, or has not run for long), and few pages mapped.
        let calm = |e: &Space| misses == 0 || e.misses * 1_000_000 <= misses * span;
        let restart = |e: &mut Space| {
            e.from = e.ns;
            e.maps = 0;
            e.misses = 0;
        };
        if !e.promoted || !e.active {
            if e.ns < after.max(e.until) || (misses != 0 && span < check) {
                return None;
            }
            let go = calm(e);
            restart(e);
            if !go {
                return None;
            }
            if !e.promoted {
                e.promote();
                self.stats.promotions += 1;
                *fm_base = self.select(Some(k));
            } else {
                e.active = true;
                self.stats.wakes += 1;
            }
            return Some(k);
        }
        if max == 0 || span < check {
            return None;
        }
        let over = e.maps * 1_000_000 > max * span;
        restart(e);
        if !over {
            e.rest = (e.rest / 2).max(rest_min_ns());
            return None;
        }
        e.active = false;
        e.rest = (e.rest * 2).clamp(rest_min_ns(), rest_min_ns() * 32);
        e.until = e.ns + e.rest;
        self.stats.rests += 1;
        Some(k)
    }

    /// A lookup of EL0 code left translated code (the dispatcher's, or a
    /// jump-cache miss's): counted for the running address space.
    pub fn note_miss(&mut self) {
        self.misses_now += 1;
    }

    /// Forgets every address space's run time (VMALLE1: ASIDs may be reused
    /// for other address spaces from now on).
    pub fn forget_contexts(&mut self) {
        self.contexts.clear();
    }

    /// The base translated code uses while the address space `key` runs
    /// (`None`: no window serves, the MMU is off).
    fn select(&mut self, key: Option<(u16, u64)>) -> u64 {
        self.stats.selects += 1;
        let Some(key) = key.filter(|_| self.va_ok) else {
            self.current = self.nwin;
            return self.win_base(self.nwin);
        };
        self.clock += 1;
        let i = match self.wins.iter().position(|w| w.key == Some(key)) {
            Some(i) => i,
            None => {
                let i = self
                    .wins
                    .iter()
                    .position(|w| w.key.is_none())
                    .unwrap_or_else(|| (0..self.nwin).min_by_key(|&i| self.wins[i].stamp).unwrap());
                if self.wins[i].key.is_some() {
                    self.stats.evictions += 1;
                }
                self.clear(i);
                self.wins[i].key = Some(key);
                i
            }
        };
        self.wins[i].stamp = self.clock;
        self.current = i;
        self.win_base(i)
    }

    /// Whether `addr` is anywhere in this CPU's windows or guards.
    pub fn owns(&self, addr: u64) -> bool {
        addr.wrapping_sub(self.base) < self.len
    }

    /// The guest VA a fault at host `addr` is for, if it is inside the
    /// running window (not its guard, not another window).
    pub fn va_of(&self, addr: u64) -> Option<u64> {
        if self.current >= self.nwin {
            return None;
        }
        let off = addr.wrapping_sub(self.win_base(self.current));
        (off < WIN_SIZE).then_some(off)
    }

    /// Maps the 4 KiB guest page at `va` (the running window), physical
    /// `pa`, from a mapping of 2^`size_shift` bytes. Returns whether it is
    /// mapped (`false`: not RAM, or no room).
    pub fn map(&mut self, va: u64, pa: u64, writable: bool, size_shift: u32) -> bool {
        let i = self.current;
        if i >= self.nwin || va >= WIN_SIZE {
            return false;
        }
        let (va, pa) = (va & !(PAGE - 1), pa & !(PAGE - 1));
        let Some(&(gbase, _, fd, foff)) = self
            .regions
            .iter()
            .find(|&&(b, s, _, _)| pa >= b && pa + PAGE <= b + s)
        else {
            return false;
        };
        let vpn = va >> 12;
        if let Some(&(p, w)) = self.wins[i].pages.get(&vpn) {
            if p == pa && (w || !writable) {
                return true; // already there, as writable as it needs
            }
        }
        if !self.wins[i].pages.contains_key(&vpn) && MAPPED.load(Ordering::Relaxed) >= budget() {
            // Room: empty the least recently used other window that has any.
            let victim = (0..self.nwin)
                .filter(|&j| j != i && !self.wins[j].pages.is_empty())
                .min_by_key(|&j| self.wins[j].stamp);
            match victim {
                Some(j) => self.clear(j),
                None => self.clear(i),
            }
            if MAPPED.load(Ordering::Relaxed) >= budget() {
                return false;
            }
        }
        let at = self.win_base(i) + va;
        let prot = libc::PROT_READ | if writable { libc::PROT_WRITE } else { 0 };
        // SAFETY: one page inside our own window (va < WIN_SIZE), replaced by
        // a page of the guest RAM file inside a RAM region.
        let p = timed(&MAP_NS, || unsafe {
            libc::mmap(
                at as *mut libc::c_void,
                PAGE as usize,
                prot,
                // Populated: the access that wanted it does not take a host
                // fault of its own after the mapping.
                libc::MAP_SHARED | libc::MAP_FIXED | POPULATE,
                fd,
                (foff + (pa - gbase)) as libc::off_t,
            )
        });
        if p == libc::MAP_FAILED {
            // Whatever the kernel left there, it is reserved again.
            reserve(at, PAGE);
            if self.wins[i].pages.remove(&vpn).is_some() {
                MAPPED.fetch_sub(1, Ordering::Relaxed);
            }
            return false;
        }
        let w = &mut self.wins[i];
        if w.pages.insert(vpn, (pa, writable)).is_none() {
            MAPPED.fetch_add(1, Ordering::Relaxed);
        }
        self.maps_now += 1;
        if size_shift > 12 && size_shift < 64 {
            w.blocks
                .insert((size_shift as u64) << 56 | va >> size_shift);
            w.block_shifts |= 1 << size_shift;
        }
        true
    }

    /// A TLBI of `va` (its whole guest page of 2^`page_shift` bytes) for
    /// `asid` (`None`: every address space).
    pub fn invalidate_va(&mut self, va: u64, asid: Option<u16>, page_shift: u32) {
        if va >> 55 & 1 != 0 || va >= WIN_SIZE {
            return;
        }
        let first = va >> page_shift << page_shift;
        for i in 0..self.nwin {
            let Some((a, _)) = self.wins[i].key else {
                continue;
            };
            if asid.is_some_and(|x| x != a) || self.wins[i].pages.is_empty() {
                continue;
            }
            for piece in (first..first + (1 << page_shift)).step_by(PAGE as usize) {
                if self.wins[i].pages.remove(&(piece >> 12)).is_some() {
                    MAPPED.fetch_sub(1, Ordering::Relaxed);
                    self.stats.unmaps += 1;
                    reserve(self.win_base(i) + piece, PAGE);
                }
            }
            let mut shifts = self.wins[i].block_shifts;
            while shifts != 0 {
                let shift = shifts.trailing_zeros();
                shifts &= shifts - 1;
                if self.wins[i]
                    .blocks
                    .remove(&((shift as u64) << 56 | va >> shift))
                {
                    let start = va >> shift << shift;
                    let end = (start + (1 << shift)).min(WIN_SIZE);
                    let w = &mut self.wins[i];
                    let before = w.pages.len();
                    w.pages.retain(|&p, _| !(start..end).contains(&(p << 12)));
                    MAPPED.fetch_sub(before - w.pages.len(), Ordering::Relaxed);
                    self.stats.unmaps += (before - self.wins[i].pages.len()) as u64;
                    reserve(self.win_base(i) + start, end - start);
                }
            }
        }
    }

    /// The running window's pages (VA, physical page, writable), if it
    /// belongs to `asid` and holds no more than `max` pages and no block.
    pub fn running_pages(&self, asid: u16, max: usize) -> Option<Vec<(u64, u64, bool)>> {
        let w = self.wins.get(self.current)?;
        if w.key.is_none_or(|(a, _)| a != asid) || w.pages.len() > max || !w.blocks.is_empty() {
            return None;
        }
        Some(
            w.pages
                .iter()
                .map(|(&vpn, &(pa, wr))| (vpn << 12, pa, wr))
                .collect(),
        )
    }

    /// A TLBI of `asid` for the running window, done as an immediate refill
    /// from the guest's tables (which a TLB may do at any time): `still`
    /// says for each page whether the tables still map it to the same
    /// physical page, and if so whether writable. Pages that changed go,
    /// pages that became read-only are made so; the rest stay.
    pub fn revalidate(&mut self, mut still: impl FnMut(u64) -> Option<(u64, bool)>) {
        let i = self.current;
        let base = self.win_base(i);
        let pages: Vec<(u64, (u64, bool))> =
            self.wins[i].pages.iter().map(|(&v, &e)| (v, e)).collect();
        for (vpn, (pa, wr)) in pages {
            let va = vpn << 12;
            match still(va) {
                Some((p, w)) if p == pa => {
                    if wr && !w {
                        // SAFETY: one page of our own window, mapped.
                        let ok = unsafe {
                            libc::mprotect(
                                (base + va) as *mut libc::c_void,
                                PAGE as usize,
                                libc::PROT_READ,
                            )
                        } == 0;
                        if ok {
                            self.wins[i].pages.insert(vpn, (pa, false));
                            self.stats.downgrades += 1;
                            continue;
                        }
                    } else {
                        self.stats.kept += 1;
                        continue;
                    }
                }
                _ => {}
            }
            self.wins[i].pages.remove(&vpn);
            MAPPED.fetch_sub(1, Ordering::Relaxed);
            self.stats.unmaps += 1;
            reserve(base + va, PAGE);
        }
    }

    /// A TLBI of every non-global translation of `asid` but in the running
    /// window (which `revalidate` does).
    pub fn invalidate_asid_others(&mut self, asid: u16) {
        for i in 0..self.nwin {
            if i != self.current && self.wins[i].key.is_some_and(|(a, _)| a == asid) {
                self.clear(i);
            }
        }
    }

    /// A TLBI of every non-global translation of `asid`.
    pub fn invalidate_asid(&mut self, asid: u16) {
        for i in 0..self.nwin {
            if self.wins[i].key.is_some_and(|(a, _)| a == asid) {
                self.clear(i);
            }
        }
    }

    /// Every translation (VMALLE1, an MMU or translation-control change).
    pub fn invalidate_all(&mut self) {
        for i in 0..self.nwin {
            self.clear(i);
        }
    }

    /// Empties window `i` (its address space stays its own).
    fn clear(&mut self, i: usize) {
        let w = &mut self.wins[i];
        if w.pages.is_empty() && w.blocks.is_empty() {
            return;
        }
        self.stats.clears += 1;
        let n = w.pages.len();
        MAPPED.fetch_sub(n, Ordering::Relaxed);
        let base = self.base + i as u64 * STRIDE;
        if n <= 16 && w.blocks.is_empty() {
            for &p in w.pages.keys() {
                reserve(base + (p << 12), PAGE);
            }
        } else {
            reserve(base, WIN_SIZE);
        }
        w.pages.clear();
        w.blocks.clear();
        w.block_shifts = 0;
    }

    /// Whether the running window has the page at `va`.
    pub fn has(&self, va: u64) -> bool {
        self.current < self.nwin && self.wins[self.current].pages.contains_key(&(va >> 12))
    }

    /// Pages mapped in this CPU's windows.
    pub fn mapped(&self) -> usize {
        self.wins.iter().map(|w| w.pages.len()).sum()
    }
}

impl Drop for Fastmem {
    fn drop(&mut self) {
        MAPPED.fetch_sub(self.mapped(), Ordering::Relaxed);
        // SAFETY: our own reservation; no translated code of this CPU runs.
        unsafe { libc::munmap(self.base as *mut libc::c_void, self.len as usize) };
    }
}

// ------------------------------------------------------------ the fault handler

#[cfg(target_os = "linux")]
mod handler {
    use std::cell::Cell;
    use std::sync::Once;

    use crate::backend::Cpu;

    thread_local! {
        /// The CPU whose translated code this thread runs, while it does.
        static CURRENT: Cell<*mut Cpu> = const { Cell::new(std::ptr::null_mut()) };
        static ALT_STACK: Cell<bool> = const { Cell::new(false) };
    }

    // SAFETY: all-zero is a valid sigaction (SIG_DFL, no flags).
    static mut PREV: [libc::sigaction; 2] = unsafe { std::mem::zeroed() };
    static INSTALL: Once = Once::new();

    const ALT_SIZE: usize = 256 << 10;

    pub(crate) fn install() {
        INSTALL.call_once(|| {
            // SAFETY: a handler that chains to the previous one for any
            // fault it does not own; PREV is written once, here, before the
            // handler can run.
            unsafe {
                let mut act: libc::sigaction = std::mem::zeroed();
                act.sa_sigaction = on_fault as *const () as usize;
                act.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
                libc::sigemptyset(&mut act.sa_mask);
                let prev = &raw mut PREV;
                libc::sigaction(libc::SIGSEGV, &act, &mut (*prev)[0]);
                libc::sigaction(libc::SIGBUS, &act, &mut (*prev)[1]);
            }
        });
    }

    /// Translated code of `cpu` is about to run on this thread (null: no
    /// more). The thread gets an alternate signal stack the first time:
    /// translated code's SP is the CPU state, not a stack.
    pub(crate) fn set_current(cpu: *mut Cpu) {
        if !cpu.is_null() && !ALT_STACK.with(Cell::get) {
            // SAFETY: a fresh private mapping for the signal stack, kept for
            // the thread's life.
            unsafe {
                let p = libc::mmap(
                    std::ptr::null_mut(),
                    ALT_SIZE,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                );
                if p != libc::MAP_FAILED {
                    let st = libc::stack_t {
                        ss_sp: p,
                        ss_flags: 0,
                        ss_size: ALT_SIZE,
                    };
                    libc::sigaltstack(&st, std::ptr::null_mut());
                }
            }
            ALT_STACK.with(|a| a.set(true));
        }
        CURRENT.with(|c| c.set(cpu));
    }

    extern "C" fn on_fault(sig: libc::c_int, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
        let cpu = CURRENT.with(Cell::get);
        if !cpu.is_null() {
            // SAFETY: the kernel's siginfo and ucontext for this signal; the
            // CPU runs translated code on this thread (it set CURRENT), which
            // is where the fault is (`fastmem_fault` checks the PC), so
            // nothing else of it is borrowed meanwhile.
            unsafe {
                let uc = &mut *(uc as *mut libc::ucontext_t);
                let addr = (*info).si_addr() as u64;
                let pc = uc.uc_mcontext.pc;
                if let Some(to) = crate::fastmem::timed(&crate::fastmem::FAULT_NS, || {
                    (*cpu).fastmem_fault(pc, addr)
                }) {
                    uc.uc_mcontext.pc = to;
                    return;
                }
            }
        }
        // Not ours: what was there before.
        let i = (sig == libc::SIGBUS) as usize;
        // SAFETY: PREV was set before this handler was installed.
        unsafe {
            let prev = (&raw const PREV).read()[i];
            if prev.sa_sigaction == libc::SIG_DFL || prev.sa_sigaction == libc::SIG_IGN {
                // Fault again with the default action: the crash it is.
                libc::signal(sig, libc::SIG_DFL);
            } else if prev.sa_flags & libc::SA_SIGINFO != 0 {
                let f: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) =
                    std::mem::transmute(prev.sa_sigaction);
                f(sig, info, uc);
            } else {
                let f: extern "C" fn(libc::c_int) = std::mem::transmute(prev.sa_sigaction);
                f(sig);
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod handler {
    use crate::backend::Cpu;
    pub(crate) fn install() {}
    pub(crate) fn set_current(_cpu: *mut Cpu) {}
}

use handler::install as install_handler;
pub(crate) use handler::set_current;

/// Whether the host instruction `word` (a fastmem access) writes memory.
pub(crate) fn host_insn_writes(word: u32) -> bool {
    use crate::decode::{self, MemKind, Op};
    match decode::decode(word, 0) {
        Op::Memory(m) => {
            !m.load
                || matches!(
                    m.kind,
                    MemKind::Cas | MemKind::CasPair | MemKind::Atomic | MemKind::StoreExclusive
                )
        }
        _ => false,
    }
}
