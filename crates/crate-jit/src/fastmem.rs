// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Fastmem (`CRATE_JIT_FASTMEM=1` on Linux, `crate_config_set_jit_fastmem`
//! anywhere): the host's MMU checks EL0 loads and stores instead of the
//! software TLB.
//!
//! Each CPU reserves a few windows of host address space, `win_size()`
//! bytes (2^`win_bits()`: the guest's 39-bit user range on Linux, less where
//! the host's address space is small, see `configure`) each, followed by a
//! guard, all inaccessible. A window belongs to one guest address space
//! (ASID and TTBR0, as the jump cache's contexts); the running one's base is
//! in `CpuState::fm_base`. EL0 code translated with fastmem accesses guest VA
//! `va` at `fm_base + va` once `LSR #win_bits` + `CBNZ` sent every `va` of
//! 2^win_bits or more to the slow path (an address outside the window, or a
//! tagged one, which the guest's MMU faults or untags): a test and the
//! access, where the software TLB took a lookup of five or six
//! instructions. The test uses no flags (the host's hold the guest's).
//!
//! A window maps guest pages only: a host page of the window is a host page
//! of the guest RAM object (a memfd on Linux, `crate_host::ram::MemfdRam`; a
//! Mach memory entry on Apple systems, `crate_host::ram::MachRam`), mapped at
//! its guest VA's offset once walks of the guest's tables at EL0 found every
//! 4 KiB piece of it physically contiguous, user, non-global and readable
//! (writable only if every piece is). With 16 KiB host pages (iOS) and a
//! 4 KiB-page guest, a host page whose four guest pages are not one
//! contiguous run is never mapped: its accesses take the slow path. A 16 KiB
//! page guest kernel makes every guest page a host page. Everything else in
//! a window is inaccessible: an access there faults, and the fault handler
//! (a signal handler, or on Apple systems a Mach exception port of the
//! thread, which comes before a debugger's) either maps the page (the walks
//! allow the access: the host instruction runs again) or sends the code to
//! the access's slow path, the same out-of-line call a software-TLB miss
//! makes, which does the access or raises the guest's exception.
//!
//! The windows follow the guest's TLB maintenance as the software TLBs do:
//! a TLBI of a VA unmaps the host pages of that guest page (or the block
//! that holds it) in the windows of its ASID, a TLBI of an ASID empties that
//! ASID's windows, and VMALLE1 or an MMU change empties all. A context switch
//! only changes `fm_base`. So a window may hold a translation the guest
//! changed without a TLBI yet, exactly as a TLB may.
//!
//! Isolation (SECURITY.md): the only host pages ever mapped into the
//! reservations are pages of the guest RAM object, at offsets inside a RAM
//! region; the test keeps every address translated code forms within
//! `fm_base .. fm_base + win_size() + span` (span < 64 KiB), inside the
//! window and its guard; a window is never unmapped while code may use it,
//! only re-reserved inaccessible in one atomic step (`MAP_FIXED`,
//! `VM_FLAGS_OVERWRITE`), so no other host mapping can land in it. The
//! window size is fixed for the process before any fastmem code exists.
//! TLBIs other CPUs post reach a window before its address space runs again
//! (`Smp::peek_tlb`). See docs/FASTMEM.md for the whole argument.

use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::cache::FastHasher;
use crate_core::memory::GuestMemory;

/// log2 of a window's size (default: the guest's EL0 range with TCR_EL1.T0SZ
/// = 25, CONFIG_ARM64_VA_BITS_39). Set by `configure` before any fastmem
/// code is translated, and never changed after (`BITS_FIXED`): translated
/// code tests addresses against it.
static WIN_BITS: AtomicU32 = AtomicU32::new(39);
static BITS_FIXED: AtomicBool = AtomicBool::new(false);

pub(crate) fn win_bits() -> u32 {
    WIN_BITS.load(Ordering::Relaxed)
}
pub(crate) fn win_size() -> u64 {
    1 << win_bits()
}
pub(crate) fn win_mask() -> u64 {
    win_size() - 1
}
/// After each window: more than any access or group of accesses reaches past
/// its address.
const GUARD: u64 = 1 << 21;
fn stride() -> u64 {
    win_size() + GUARD
}
/// The guest's smallest page (and the software TLB's).
const PIECE: u64 = 4096;
/// `MAP_POPULATE` where there is one (Linux).
#[cfg(target_os = "linux")]
const POPULATE: i32 = libc::MAP_POPULATE;

/// log2 of the host page: what one window mapping covers. The host's page
/// size; on Linux `CRATE_JIT_FASTMEM_HOST_PAGE` may make it larger (tests:
/// iOS's 16 KiB on a 4 KiB host).
pub(crate) fn host_shift() -> u32 {
    static S: OnceLock<u32> = OnceLock::new();
    *S.get_or_init(|| {
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
        let want = std::env::var("CRATE_JIT_FASTMEM_HOST_PAGE")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&p| {
                cfg!(target_os = "linux") && p.is_power_of_two() && p >= page && p <= 1 << 16
            })
            .unwrap_or(page);
        want.trailing_zeros()
    })
}

/// 0: not configured (the environment decides, Linux), 1: off, 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether fastmem is on: `configure` said so, or (not configured, Linux)
/// `CRATE_JIT_FASTMEM=1`.
pub(crate) fn enabled() -> bool {
    match STATE.load(Ordering::Acquire) {
        2 => true,
        1 => false,
        _ => env_asked() && cfg!(target_os = "linux") && host_shift() <= 16,
    }
}

fn env_asked() -> bool {
    std::env::var("CRATE_JIT_FASTMEM").is_ok_and(|v| v == "1")
}

/// EL1 fastmem (`CRATE_JIT_FASTMEM_EL1=1`, or `set_el1`; default off): the
/// kernel's own loads and stores of its half of the address space (bits
/// 63..`kbits()` all set: the linear map, vmalloc, the kernel image,
/// vmemmap, fixmap with the 36-bit fast-memory kernel) go through a kernel
/// window of each CPU, `kwin`, instead of the software TLB. Kernel pages are
/// global and the kernel half is the same in every address space, so the
/// window belongs to no ASID: it follows TLBIs of kernel VAs (any ASID), and
/// VMALLE1 or an MMU/TCR/TTBR1-table change empties it. Only global pages
/// of guest RAM that a walk at EL1 allows are mapped (writable only if
/// EL1 may write them); everything else (device memory, unmapped, faults)
/// takes the access's slow path. 0: the environment decides, 1 off, 2 on.
static EL1_STATE: AtomicU8 = AtomicU8::new(0);

/// Turns EL1 fastmem on or off for machines made from now on (it needs
/// fastmem itself on). For the app, before `configure`.
pub fn set_el1(want: bool) {
    EL1_STATE.store(if want { 2 } else { 1 }, Ordering::Release);
}

/// Whether CPUs get a kernel window (see `EL1_STATE`).
pub(crate) fn el1() -> bool {
    enabled()
        && match EL1_STATE.load(Ordering::Acquire) {
            2 => true,
            1 => false,
            _ => std::env::var("CRATE_JIT_FASTMEM_EL1").is_ok_and(|v| v == "1"),
        }
}

/// log2 of the kernel window (0: not chosen yet). 36 (`KHALF`): all of the
/// 36-bit fast-memory kernel's half (a 39-bit kernel's top 64 GiB), tested
/// with EON. Less (`kbottom`): only the bottom 2^kbits of a 36-bit kernel's
/// half, where its linear map has guest RAM (iOS, whose address space
/// cannot hold 64 GiB windows), tested with EOR + LSR; the rest of the
/// kernel's accesses (image, vmalloc, vmemmap, fixmap) take the software
/// TLB's inline check. `configure` picks it (Apple: from the RAM size), or
/// `CRATE_JIT_FASTMEM_EL1_BITS` (30..=36); set before any CPU exists.
static KBITS: AtomicU32 = AtomicU32::new(0);

/// log2 of the kernel half the kernel window's offsets count from: window
/// offset `va + 2^KHALF` holds kernel VA `va`.
pub(crate) const KHALF: u32 = 36;

fn env_kbits() -> Option<u32> {
    std::env::var("CRATE_JIT_FASTMEM_EL1_BITS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|b| (30..=KHALF).contains(b))
}

pub(crate) fn kbits() -> u32 {
    match KBITS.load(Ordering::Relaxed) {
        0 => {
            let b = env_kbits().unwrap_or(KHALF);
            let _ = KBITS.compare_exchange(0, b, Ordering::Relaxed, Ordering::Relaxed);
            KBITS.load(Ordering::Relaxed)
        }
        b => b,
    }
}

/// Whether the kernel window serves only the bottom of the kernel half
/// (`kbits` < 36 and not `CRATE_JIT_FASTMEM_EL1_TOP=1`, which makes a
/// smaller window serve the top 2^kbits instead: image, vmalloc, vmemmap,
/// fixmap of the fast-memory kernel with 35).
pub(crate) fn kbottom() -> bool {
    static TOP: OnceLock<bool> = OnceLock::new();
    kbits() < KHALF && !*TOP.get_or_init(|| std::env::var("CRATE_JIT_FASTMEM_EL1_TOP").is_ok_and(|v| v == "1"))
}

/// log2 of what the window offsets count from: window offset
/// `va + 2^korigin()` holds kernel VA `va` (the bottom mode: the 36-bit
/// half's start; else the window's own size, it ends at 2^64).
pub(crate) fn korigin() -> u32 {
    if kbottom() {
        KHALF
    } else {
        kbits()
    }
}

/// `EOR`'s logical immediate for the bottom mode: bits 63..36.
pub(crate) const KHALF_MASK: u64 = !((1u64 << KHALF) - 1);

/// The kernel window offset of kernel VA `va` (wrapping: anything at or
/// above `ksize()` is outside).
fn koff(va: u64) -> u64 {
    va.wrapping_add(1 << korigin())
}

/// Guest code pages (physical, hashed into a bitmap: a collision only costs
/// a page its kernel-window code) whose EL1 code is translated without the
/// kernel window from now on: their accesses kept going to the slow path
/// through faults (device memory, pages the guest remaps all the time such
/// as fixmap slots, accesses the guest expects to fault), each a host
/// fault, where the software TLB's inline check is cheap. Never cleared.
static DEMOTED: [AtomicU64; 1024] = [const { AtomicU64::new(0) }; 1024];

fn demoted_bit(pa: u64) -> (usize, u64) {
    let h = ((pa >> 12).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 48) as usize;
    (h >> 6, 1 << (h & 63))
}

/// Translates the EL1 code of guest physical page `pa` without the kernel
/// window from now on (the caller drops its current code).
pub(crate) fn demote(pa: u64) {
    let (i, b) = demoted_bit(pa);
    DEMOTED[i].fetch_or(b, Ordering::Relaxed);
}

/// Whether EL1 code of guest physical page `pa` uses no kernel window.
pub(crate) fn demoted(pa: u64) -> bool {
    let (i, b) = demoted_bit(pa);
    DEMOTED[i].load(Ordering::Relaxed) & b != 0
}

/// A kernel VA page whose window mapping TLBIs removed this many times is
/// not mapped again (`KWin::no_map`).
const CHURN: u32 = 8;

fn dbg() -> bool {
    static B: OnceLock<bool> = OnceLock::new();
    *B.get_or_init(|| std::env::var("CRATE_JIT_FASTMEM_EL1_DEBUG").is_ok())
}

fn ksize() -> u64 {
    1 << kbits()
}

/// Bytes a kernel-window fault maps around the faulting page (guest pages
/// the walk allows, in physically contiguous runs, one host mapping each):
/// `CRATE_JIT_FASTMEM_EL1_AROUND`, a power of two, default 1 MiB.
pub(crate) fn el1_around() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CRATE_JIT_FASTMEM_EL1_AROUND")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(1 << 20)
            .next_power_of_two()
            .clamp(1 << 12, 1 << 25)
    })
}

/// What `configure` found, for logs and the app (`crate_jit_fastmem_status`).
static STATUS: Mutex<String> = Mutex::new(String::new());

/// The last status line: "on: ..." or "off: why".
pub fn status() -> String {
    let s = STATUS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if s.is_empty() {
        "off: not asked for".into()
    } else {
        s
    }
}

fn set_status(s: String) {
    *STATUS.lock().unwrap_or_else(|e| e.into_inner()) = s;
}

/// Appends a note to the status (what the guest kernel turned out to be).
pub(crate) fn note_status(note: &str) {
    let mut s = STATUS.lock().unwrap_or_else(|e| e.into_inner());
    if s.starts_with("on") && !s.contains(note) {
        s.push_str("; ");
        s.push_str(note);
    }
}

/// Whether the windows serve a guest whose user range is 2^(64 - `t0sz`)
/// bytes: one that fits a window, or a 36-bit one (the fast-memory kernel,
/// which keeps processes below its mmap window, 4 GiB by default) when
/// windows are at least 4 GiB. Larger ranges (stock 48-bit kernels) put
/// processes at the top, where every access would take the slow path.
/// Logged when it changes, and noted in the status.
pub(crate) fn guest_va_ok(t0sz: u32, mmu_on: bool, page_shift: u32) -> bool {
    let bits = 64u32.saturating_sub(t0sz);
    let w = win_bits();
    let ok = bits <= w || (bits <= 36 && w >= 32);
    if mmu_on && t0sz != 0 {
        static TOLD: AtomicU32 = AtomicU32::new(0);
        let key = t0sz | page_shift << 8 | 1 << 16;
        if TOLD.swap(key, Ordering::Relaxed) != key {
            let msg = if ok {
                format!(
                    "guest kernel: {bits}-bit user addresses, {} KiB pages: windows of 2^{w} serve it",
                    (1u64 << page_shift) >> 10
                )
            } else {
                format!(
                    "guest kernel: {bits}-bit user addresses, too large for windows of 2^{w}: \
                     fastmem stays idle (boot the fast-memory kernel)"
                )
            };
            crate_core::info!("fastmem: {msg}");
            note_status(&msg);
        }
    }
    ok
}

/// The shared dead window, once there is one: a base that is never mapped,
/// for CPUs without windows of their own.
pub(crate) fn dead_window() -> Option<u64> {
    DEAD.get().copied()
}

/// What pcache translations depend on: whether fastmem code may exist, and
/// its window size and host page.
pub(crate) fn fingerprint() -> String {
    format!(
        "fastmem={} bits={} hshift={} el1={} kbits={}",
        enabled(),
        win_bits(),
        host_shift(),
        el1(),
        kbits()
    )
}

/// `CRATE_JIT_FASTMEM_MASK=1` (measurements only, not architectural):
/// translated code masks the address to the window (`va & win_mask()`)
/// instead of testing that bits 63..win_bits are clear, so an address
/// outside the window reaches the page its low bits name in the same window
/// (the process's own memory) instead of faulting, and a tagged pointer is
/// served from the window. By default (the test) every such address takes
/// the slow path: the guest's MMU faults it, or the walk serves the tagged
/// access (TCR_EL1.TBI0).
pub(crate) fn mask_mode() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CRATE_JIT_FASTMEM_MASK").is_ok_and(|v| v == "1"))
}

/// `CRATE_JIT_FASTMEM_X18=1` (Linux): the running window's base lives in host
/// X18 (reloaded on every way back from Rust into translated code), so an
/// access needs no load of it. Apple systems reserve X18: never there.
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
/// of N 4 KiB pieces (at least one host page) that the guest's tables let
/// EL0 read now, saving their own faults.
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
        if cfg!(target_vendor = "apple") {
            // No small map-entry limit there; each entry costs the kernel a
            // little memory.
            return 65536;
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
    /// Faults in a host page that cannot be mapped (its guest pages are
    /// not one physically contiguous run with one set of permissions).
    pub unmappable: u64,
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
    /// The kernel window: faults, of them mapped (and runs mapped with
    /// the pages in them), sent to the slow path (of those, not guest RAM),
    /// runs unmapped by TLBIs, times emptied.
    pub kfaults: u64,
    pub kfault_maps: u64,
    pub kruns: u64,
    pub kpages: u64,
    pub kredirects: u64,
    pub knot_ram: u64,
    pub kunmaps: u64,
    pub kclears: u64,
    /// Kernel VA pages left to the slow path for churning, and guest code
    /// pages demoted to the software TLB (`demote`).
    pub kchurny: u64,
    pub kdemoted: u64,
}

type FastSet = HashSet<u64, BuildHasherDefault<FastHasher>>;
type FastMap = HashMap<u64, (u64, bool), BuildHasherDefault<FastHasher>>;

/// How often (ns of its own run time, at the next timer kick) a running
/// fastmem address space's map rate is checked, and how long it rests from
/// fastmem when it was too high (doubling each time, halving per good check):
/// `CRATE_JIT_FASTMEM_CHECK_MS` (default 8) and `CRATE_JIT_FASTMEM_REST_MS`
/// (default 20; at most 32 times that).
fn env_ms(name: &str, default: f64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .map_or((default * 1e6) as u64, |ms| (ms * 1e6) as u64)
}

fn check_ns() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_ms("CRATE_JIT_FASTMEM_CHECK_MS", 8.0))
}

fn rest_min_ns() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_ms("CRATE_JIT_FASTMEM_REST_MS", 20.0).max(1))
}

/// `CRATE_JIT_FASTMEM_MAX_MAPS=N` (default 20; 0: no limit): the pages a ms
/// an address space may map into its window (or fault on without a mapping
/// it can have) before it rests (see `tick`).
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

struct Win {
    /// The window's host address (2^win_bits bytes and a guard).
    base: u64,
    key: Option<(u16, u64)>,
    /// Host page numbers (VA >> host shift) mapped: the guest physical
    /// address of the host page, and whether writable.
    pages: FastMap,
    /// Blocks (log2 size << 56 | VA >> size) pages were mapped from.
    blocks: FastSet,
    block_shifts: u64,
    stamp: u64,
}

impl Win {
    fn new(base: u64) -> Self {
        Win {
            base,
            key: None,
            pages: FastMap::default(),
            blocks: FastSet::default(),
            block_shifts: 0,
            stamp: 0,
        }
    }
}

/// A CPU's kernel window (see `el1`): `ksize()` bytes and a guard at `base`;
/// window offset `va + 2^kbits` (wrapping) holds kernel VA `va`.
struct KWin {
    base: u64,
    /// Mapped runs, by window offset of their first byte: (bytes, guest
    /// physical address, writable). One host mapping each.
    runs: std::collections::BTreeMap<u64, (u64, u64, bool)>,
    /// Guest block mappings runs were mapped from (log2 size << 56 | offset
    /// >> size), and the sizes among them: a TLBI of any page of one drops
    /// every run in it.
    blocks: FastSet,
    block_shifts: u64,
    /// Times a TLBI removed a mapping of each kernel VA page (VA >> 12), and
    /// the pages that churned so (`CHURN`): those are left to the slow path.
    churn: HashMap<u64, u32, BuildHasherDefault<FastHasher>>,
    no_map: FastSet,
}

/// A RAM region of the guest: guest base, size, what maps it (a file
/// descriptor on Linux, a memory entry port on Apple systems), offset.
type Region = (u64, u64, u64, u64);

/// One CPU's windows.
pub(crate) struct Fastmem {
    wins: Vec<Win>,
    nwin: usize,
    /// The shared window no page is ever mapped into (`dead`), used while
    /// the running address space has no window.
    dead: u64,
    /// The window in use (`nwin`: the dead one).
    current: usize,
    clock: u64,
    regions: Vec<Region>,
    /// log2 of the host page every mapping is made of.
    hshift: u32,
    /// The guest's EL0 range is one the windows serve (see
    /// `Cpu::context_changed`).
    pub va_ok: bool,
    /// Serve guests whose pages are smaller than a host page (4 KiB pages
    /// on 16 KiB iOS pages): `CRATE_JIT_FASTMEM_SMALL_PAGES=1`. Off by
    /// default: measured on the arm64 runner with emulated 16 KiB host pages
    /// and a 4 KiB-page guest, gzip ran 0.52x and python 0.74x of fastmem
    /// with matching pages (most host pages hold guest pages that are not
    /// one physical run, so they fault every time and take the slow path).
    pub small_pages: bool,
    /// The kernel window (EL1 fastmem), if this CPU has one.
    kwin: Option<KWin>,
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

// SAFETY: the reservations are this value's own; a Cpu moves between threads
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

// ------------------------------------------------------- host VM operations

/// `len` bytes with no access at `at` (replacing what is there, atomically)
/// or anywhere; `None` if the host refused.
fn os_reserve(at: Option<u64>, len: u64) -> Option<u64> {
    #[cfg(target_vendor = "apple")]
    {
        crate_mach::reserve(at, len).ok()
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let fixed = if at.is_some() { libc::MAP_FIXED } else { 0 };
        // SAFETY: a private, inaccessible anonymous mapping, at `at` only
        // within our own reservation.
        let p = unsafe {
            libc::mmap(
                at.unwrap_or(0) as *mut libc::c_void,
                len as usize,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | fixed,
                -1,
                0,
            )
        };
        (p != libc::MAP_FAILED).then_some(p as u64)
    }
}

fn os_release(at: u64, len: u64) {
    #[cfg(target_vendor = "apple")]
    crate_mach::release(at, len);
    #[cfg(not(target_vendor = "apple"))]
    // SAFETY: our own reservation, no longer used.
    unsafe {
        libc::munmap(at as *mut libc::c_void, len as usize);
    }
}

/// Maps `len` bytes of the RAM object `handle` from `off` at `at`, replacing
/// what is there in one step.
fn os_map(at: u64, len: u64, handle: u64, off: u64, writable: bool) -> bool {
    #[cfg(target_vendor = "apple")]
    {
        crate_mach::map_entry(handle as u32, off, len, Some(at), writable).is_ok()
    }
    #[cfg(target_os = "linux")]
    {
        let prot = libc::PROT_READ | if writable { libc::PROT_WRITE } else { 0 };
        // SAFETY: inside our own window, replaced by pages of the guest RAM
        // file inside a RAM region.
        let p = unsafe {
            libc::mmap(
                at as *mut libc::c_void,
                len as usize,
                prot,
                // Populated: the access that wanted it does not take a host
                // fault of its own after the mapping.
                libc::MAP_SHARED | libc::MAP_FIXED | POPULATE,
                handle as i32,
                off as libc::off_t,
            )
        };
        p != libc::MAP_FAILED
    }
    #[cfg(not(any(target_vendor = "apple", target_os = "linux")))]
    {
        let _ = (at, len, handle, off, writable);
        false
    }
}

/// `os_map` without populating the mapping (Linux: no `MAP_POPULATE`; the
/// first touch of each host page then takes a minor fault of the host's own,
/// and pages never touched get no host memory).
fn os_map_lazy(at: u64, len: u64, handle: u64, off: u64, writable: bool) -> bool {
    #[cfg(target_os = "linux")]
    {
        let prot = libc::PROT_READ | if writable { libc::PROT_WRITE } else { 0 };
        // SAFETY: as `os_map`: inside our own window, replaced by pages of
        // the guest RAM file inside a RAM region.
        let p = unsafe {
            libc::mmap(
                at as *mut libc::c_void,
                len as usize,
                prot,
                libc::MAP_SHARED | libc::MAP_FIXED,
                handle as i32,
                off as libc::off_t,
            )
        };
        p != libc::MAP_FAILED
    }
    #[cfg(not(target_os = "linux"))]
    {
        os_map(at, len, handle, off, writable)
    }
}

fn os_read_only(at: u64, len: u64) -> bool {
    #[cfg(target_vendor = "apple")]
    {
        crate_mach::make_read_only(at, len)
    }
    #[cfg(not(target_vendor = "apple"))]
    // SAFETY: pages of our own window, mapped.
    unsafe {
        libc::mprotect(at as *mut libc::c_void, len as usize, libc::PROT_READ) == 0
    }
}

/// Reserves `len` bytes at `at` with no access, or aborts: a window must
/// never be left unreserved, where another mapping could land.
fn reserve(at: u64, len: u64) {
    timed(&UNMAP_NS, || {
        if os_reserve(Some(at), len).is_none() {
            crate_core::error!(
                "fastmem: re-reserving {len:#x} bytes at {at:#x} failed ({}): stopping",
                std::io::Error::last_os_error()
            );
            std::process::abort();
        }
    })
}

// ------------------------------------------- the layout (window size, count)

/// The shared dead window (one per process, never mapped, never freed), and
/// window reservations made by `configure` for the next machine's CPUs.
static DEAD: OnceLock<u64> = OnceLock::new();
static POOL: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Kernel window reservations `configure` made for the next machine's CPUs.
static KPOOL: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Windows per CPU for the next machine (0: `CRATE_JIT_FASTMEM_WINDOWS` or
/// 8).
static NWIN: AtomicUsize = AtomicUsize::new(0);

fn dead() -> Option<u64> {
    if let Some(&d) = DEAD.get() {
        return Some(d);
    }
    let d = os_reserve(None, stride())?;
    if DEAD.set(d).is_err() {
        os_release(d, stride()); // another thread won
    }
    DEAD.get().copied()
}

fn env_windows() -> Option<usize> {
    std::env::var("CRATE_JIT_FASTMEM_WINDOWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .map(|n: usize| n.clamp(1, 64))
}

/// The layouts to try, best first: (window bits, windows per CPU).
pub(crate) fn candidates() -> Vec<(u32, usize)> {
    if let Some(b) = std::env::var("CRATE_JIT_FASTMEM_BITS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|b| (30..=39).contains(b))
    {
        let n = env_windows().unwrap_or(1);
        return (1..=n).rev().map(|n| (b, n)).collect();
    }
    if cfg!(target_vendor = "apple") {
        // iOS gives an app with the JIT or extended VA entitlements 64 GiB
        // of address space at most (xnu's "jumbo" map); macOS 128 TiB.
        APPLE_CANDIDATES.to_vec()
    } else {
        vec![(39, env_windows().unwrap_or(8))]
    }
}

const APPLE_CANDIDATES: [(u32, usize); 13] = [
    (39, 8),
    (39, 2),
    (39, 1),
    (36, 2),
    (36, 1),
    (35, 1),
    (34, 2),
    (34, 1),
    (33, 2),
    (33, 1),
    (32, 4),
    (32, 2),
    (32, 1),
];

/// The first layout of `candidates` (window bits, windows per CPU) for which
/// `cpus` CPUs' windows (and a dead window, unless one exists) can all be
/// reserved, with `headroom` bytes still free after: their reservations, or
/// `None`. `reserve` and `release` are the host's (tests: a fake budget).
/// With `fixed_bits`, only layouts of that window size qualify.
pub(crate) fn choose_layout(
    cpus: usize,
    candidates: &[(u32, usize)],
    headroom: u64,
    fixed_bits: Option<u32>,
    have_dead: bool,
    reserve: &mut dyn FnMut(u64) -> Option<u64>,
    release: &mut dyn FnMut(u64, u64),
) -> Option<(u32, usize, Vec<u64>)> {
    for &(bits, nwin) in candidates {
        if fixed_bits.is_some_and(|b| b != bits) {
            continue;
        }
        let stride = (1u64 << bits) + GUARD;
        let need = cpus * nwin + (!have_dead) as usize;
        let mut got = Vec::with_capacity(need);
        for _ in 0..need {
            match reserve(stride) {
                Some(at) => got.push(at),
                None => break,
            }
        }
        let room = got.len() == need
            && match headroom {
                0 => true,
                h => match reserve(h) {
                    Some(at) => {
                        release(at, h);
                        true
                    }
                    None => false,
                },
            };
        if room {
            return Some((bits, nwin, got));
        }
        for at in got {
            release(at, stride);
        }
    }
    None
}

/// How faults reach the handler (Apple systems): 0 not set up, 1 a Mach
/// exception port per vCPU thread, 2 signals.
#[cfg(target_vendor = "apple")]
static DELIVERY: AtomicU8 = AtomicU8::new(0);

/// Sets fastmem up for the next machine (`cpus` CPUs, `memory` bytes of RAM
/// still to allocate), or turns it off: whether it is on. Off when not
/// `want`ed, and whenever anything it needs fails: the host page, fault
/// delivery (proved by `crate_mach::self_test` on Apple systems), the
/// address space for the windows. Every outcome is logged and kept for
/// `status`. Call before the machine's RAM and CPUs are made.
pub fn configure(want: bool, cpus: usize, memory: u64) -> bool {
    // Another machine: other guest physical pages.
    for w in &DEMOTED {
        w.store(0, Ordering::Relaxed);
    }
    // A previous machine's unused reservations.
    for at in POOL.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
        os_release(at, stride());
    }
    for (at, len) in KPOOL.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
        os_release(at, len);
    }
    if !want {
        STATE.store(1, Ordering::Release);
        set_status("off: not asked for".into());
        return false;
    }
    match setup(cpus.max(1), memory) {
        Ok(msg) => {
            crate_core::info!("fastmem: on: {msg}");
            set_status(format!("on: {msg}"));
            STATE.store(2, Ordering::Release);
            true
        }
        Err(why) => {
            crate_core::warn!("fastmem: off: {why} (the machine runs as without fastmem)");
            set_status(format!("off: {why}"));
            STATE.store(1, Ordering::Release);
            false
        }
    }
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
fn setup(_cpus: usize, _memory: u64) -> Result<String, String> {
    Err("not supported on this host".into())
}

#[cfg(any(target_os = "linux", target_vendor = "apple"))]
fn setup(cpus: usize, memory: u64) -> Result<String, String> {
    let hpage = 1u64 << host_shift();
    if !(PIECE..=1 << 16).contains(&hpage) {
        return Err(format!("host page {hpage} bytes is not supported"));
    }
    let mut notes = vec![format!("host page {} KiB", hpage >> 10)];
    #[cfg(target_vendor = "apple")]
    {
        let traced = crate_mach::debugger_attached();
        let largest = crate_mach::largest_reservation(1 << 44);
        crate_core::info!(
            "fastmem: debugger attached: {traced}; largest free address range {:.1} GiB; testing fault delivery \
             (if crate stops right here, turn Fast memory off for this VM)",
            largest as f64 / (1u64 << 30) as f64
        );
        notes.push(format!("largest free range {} GiB", largest >> 30));
        match crate_mach::self_test(true) {
            Ok(d) => {
                DELIVERY.store(1, Ordering::Release);
                notes.push(format!(
                    "faults via Mach exception port (test: {:.0}/{:.0} us)",
                    d.redirect_us, d.map_us
                ));
            }
            Err(e) if !traced => {
                crate_core::warn!("fastmem: Mach exception port test failed ({e}); trying signals");
                let d = crate_mach::self_test(false)
                    .map_err(|e2| format!("fault delivery: exception port: {e}; signals: {e2}"))?;
                DELIVERY.store(2, Ordering::Release);
                notes.push(format!(
                    "faults via signals (test: {:.0}/{:.0} us)",
                    d.redirect_us, d.map_us
                ));
            }
            Err(e) => {
                return Err(format!(
                    "fault delivery: exception port: {e} (a debugger is attached, so signals cannot work)"
                ));
            }
        }
    }
    let fixed = BITS_FIXED.load(Ordering::Acquire).then(win_bits);
    let have_dead = DEAD.get().is_some();
    // EL1: the kernel windows first (the user windows have smaller layouts
    // to fall back to, and the fast-memory kernel keeps processes in 4 GiB).
    // Where the address space is small (Apple systems), only the linear
    // map's RAM: 2^kbits >= the machine's RAM.
    if el1() {
        // The whole half (64 GiB a CPU): smaller windows measured slower
        // (bench/fm-el1/RESULTS.md), so where it does not fit (iOS) EL1
        // fastmem stays off.
        let _ = memory;
        let want = env_kbits().unwrap_or(KHALF);
        KBITS.store(want, Ordering::Relaxed);
        let len = (1u64 << want) + GUARD;
        let mut got = Vec::new();
        for _ in 0..cpus {
            match os_reserve(None, len) {
                Some(at) => got.push((at, len)),
                None => break,
            }
        }
        if got.len() == cpus {
            notes.push(format!(
                "kernel windows of {} GiB ({}) x {cpus}",
                (1u64 << want) >> 30,
                if want < KHALF { "the linear map's RAM" } else { "the whole kernel half" }
            ));
            *KPOOL.lock().unwrap_or_else(|e| e.into_inner()) = got;
        } else {
            for (at, len) in got {
                os_release(at, len);
            }
            notes.push("no room for kernel windows: EL1 fastmem off".into());
            EL1_STATE.store(1, Ordering::Release);
        }
    }
    // Room left for the machine's RAM, the JIT region, GPU buffers and the
    // app itself after the windows (Apple systems: the address space is
    // small there).
    let headroom = if cfg!(target_vendor = "apple") {
        memory + (6 << 30)
    } else {
        let _ = memory;
        0
    };
    let mut res = |len: u64| os_reserve(None, len);
    let mut rel = |at: u64, len: u64| os_release(at, len);
    let cands = candidates();
    let Some((bits, nwin, mut got)) =
        choose_layout(cpus, &cands, headroom, fixed, have_dead, &mut res, &mut rel)
    else {
        let tried: Vec<String> = cands.iter().map(|(b, n)| format!("2^{b}x{n}")).collect();
        return Err(format!(
            "no room for the windows of {cpus} CPUs with {} GiB to spare (tried {}{})",
            headroom >> 30,
            tried.join(", "),
            fixed.map_or(String::new(), |b| format!(
                "; window size fixed at 2^{b} by an earlier machine"
            ))
        ));
    };
    WIN_BITS.store(bits, Ordering::Release);
    BITS_FIXED.store(true, Ordering::Release);
    if !have_dead {
        let d = got.pop().expect("a dead window");
        if DEAD.set(d).is_err() {
            os_release(d, stride());
        }
    }
    NWIN.store(nwin, Ordering::Release);
    *POOL.lock().unwrap_or_else(|e| e.into_inner()) = got;
    #[cfg(target_vendor = "apple")]
    if DELIVERY.load(Ordering::Acquire) == 2 {
        crate_mach::signals::install();
    }
    notes.insert(
        0,
        format!(
            "windows of {} GiB, {nwin} per CPU x {cpus} CPUs + 1 shared ({} GiB of address space)",
            (1u64 << bits) >> 30,
            ((cpus * nwin + 1) as u64 * ((1u64 << bits) + GUARD)) >> 30
        ),
    );
    Ok(notes.join("; "))
}

/// A window for a CPU: from `configure`'s pool, else reserved now.
fn take_window() -> Option<u64> {
    if let Some(at) = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop() {
        return Some(at);
    }
    os_reserve(None, stride())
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
        Self::create_with(mem, host_shift())
    }

    /// The windows, made of host pages of 2^`hshift` bytes.
    pub fn create_with(mem: &GuestMemory, hshift: u32) -> Option<Box<Self>> {
        let regions: Vec<Region> = mem
            .regions()
            .iter()
            .filter_map(|r| {
                #[cfg(target_vendor = "apple")]
                let h = r.mach_entry().map(|(p, off)| (p as u64, off));
                #[cfg(not(target_vendor = "apple"))]
                let h = r.map_fd().map(|(fd, off)| (fd as u64, off));
                h.map(|(h, off)| (r.guest_base(), r.size(), h, off))
            })
            .filter(|&(b, s, _, off)| {
                // Whole host pages only, at host-page offsets.
                let m = (1u64 << hshift) - 1;
                b & m == 0 && s & m == 0 && off & m == 0
            })
            .collect();
        if regions.is_empty() {
            crate_core::warn!("fastmem: guest RAM cannot be mapped twice; off for this CPU");
            return None;
        }
        // Fixed from here on: code translated for these windows tests
        // addresses against their size.
        BITS_FIXED.store(true, Ordering::Release);
        let dead = dead()?;
        let nwin = match NWIN.load(Ordering::Acquire) {
            0 => env_windows().unwrap_or(8),
            n => n,
        };
        let mut wins = Vec::with_capacity(nwin);
        for _ in 0..nwin {
            match take_window() {
                Some(at) => wins.push(Win::new(at)),
                None => break,
            }
        }
        if wins.is_empty() {
            crate_core::warn!(
                "fastmem: reserving a {} GiB window failed ({}); off for this CPU",
                stride() >> 30,
                std::io::Error::last_os_error()
            );
            return None;
        }
        install_handler();
        let nwin = wins.len();
        let kwin = if el1() {
            let pooled = KPOOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop()
                .filter(|&(_, len)| len == ksize() + GUARD)
                .map(|(at, _)| at);
            let k = pooled.or_else(|| os_reserve(None, ksize() + GUARD)).map(|base| KWin {
                base,
                runs: Default::default(),
                blocks: FastSet::default(),
                block_shifts: 0,
                churn: Default::default(),
                no_map: FastSet::default(),
            });
            if k.is_none() {
                crate_core::warn!(
                    "fastmem: reserving the {} GiB kernel window failed; EL1 fastmem off for this CPU",
                    ksize() >> 30
                );
            }
            k
        } else {
            None
        };
        Some(Box::new(Fastmem {
            wins,
            nwin,
            dead,
            current: nwin,
            clock: 0,
            regions,
            hshift,
            va_ok: false,
            small_pages: std::env::var("CRATE_JIT_FASTMEM_SMALL_PAGES").is_ok_and(|v| v == "1"),
            kwin,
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

    /// Whether a guest with pages of 2^`page_shift` bytes is served (see
    /// `small_pages`); logged once when not.
    pub fn pages_ok(&self, page_shift: u32) -> bool {
        let ok = page_shift >= self.hshift || self.small_pages;
        if !ok {
            static TOLD: AtomicBool = AtomicBool::new(false);
            if !TOLD.swap(true, Ordering::Relaxed) {
                let msg = format!(
                    "guest kernel: {} KiB pages, smaller than the host's {} KiB: fastmem stays idle \
                     (boot the fast-memory kernel, 16 KiB pages)",
                    (1u64 << page_shift) >> 10,
                    self.hpage() >> 10
                );
                crate_core::info!("fastmem: {msg}");
                note_status(&msg);
            }
        }
        ok
    }

    /// The host page size of the windows.
    pub fn hpage(&self) -> u64 {
        1 << self.hshift
    }

    /// The base of the dead window (no page there, ever).
    pub fn dead_base(&self) -> u64 {
        self.dead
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
    /// ~3 us to unmap, a fault ~1.5 us) than fastmem saves it. Faults on
    /// host pages that cannot be mapped count as maps. Its window stays
    /// (the code it still runs uses it, and TLBIs keep it right).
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

    /// A fault in the running window on a host page that cannot be mapped:
    /// it costs as much as a map, and counts as one for resting.
    pub fn note_unmappable(&mut self) {
        self.stats.unmappable += 1;
        self.maps_now += 1;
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
            return self.dead;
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
        self.wins[i].base
    }

    /// Whether `addr` is anywhere in this CPU's windows or guards, or the
    /// dead window.
    pub fn owns(&self, addr: u64) -> bool {
        let s = stride();
        addr.wrapping_sub(self.dead) < s
            || self.wins.iter().any(|w| addr.wrapping_sub(w.base) < s)
            || self
                .kwin
                .as_ref()
                .is_some_and(|k| addr.wrapping_sub(k.base) < ksize() + GUARD)
    }

    /// The guest VA a fault at host `addr` is for, if it is inside the
    /// running window (not its guard, not another window).
    pub fn va_of(&self, addr: u64) -> Option<u64> {
        if self.current >= self.nwin {
            return None;
        }
        let off = addr.wrapping_sub(self.wins[self.current].base);
        (off < win_size()).then_some(off)
    }

    /// The running window maps the guest page at `va` (physical `pa`), from
    /// a mapping of 2^`size_shift` bytes, if that mapping covers its whole
    /// host page. Returns whether it is mapped (`false`: not RAM, no room,
    /// or the guest page is smaller than a host page: see `map_group`).
    pub fn map(&mut self, va: u64, pa: u64, writable: bool, size_shift: u32) -> bool {
        if size_shift < self.hshift {
            return false;
        }
        let m = self.hpage() - 1;
        let (hva, hpa) = (va & !m, pa.wrapping_sub(va & m));
        if hpa & m != 0 {
            return false;
        }
        self.map_host(hva, hpa, writable, size_shift)
    }

    /// The running window maps the host page at `hva` (aligned), physical
    /// `hpa` (aligned, the whole host page contiguous in guest RAM) for a
    /// mapping of 2^`size_shift` bytes: every 4 KiB guest page in it allows
    /// EL0 the access (`writable`: writes too), which the caller checked.
    fn map_host(&mut self, hva: u64, hpa: u64, writable: bool, size_shift: u32) -> bool {
        let i = self.current;
        let h = self.hpage();
        if i >= self.nwin || hva >= win_size() || hva & (h - 1) != 0 || hpa & (h - 1) != 0 {
            return false;
        }
        let Some(&(gbase, _, handle, foff)) = self
            .regions
            .iter()
            .find(|&&(b, s, _, _)| hpa >= b && hpa + h <= b + s)
        else {
            return false;
        };
        let hpn = hva >> self.hshift;
        if let Some(&(p, w)) = self.wins[i].pages.get(&hpn) {
            if p == hpa && (w || !writable) {
                return true; // already there, as writable as it needs
            }
        }
        if !self.wins[i].pages.contains_key(&hpn) && MAPPED.load(Ordering::Relaxed) >= budget() {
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
        let at = self.wins[i].base + hva;
        // One host page inside our own window (hva < win_size()), replaced by
        // a page of the guest RAM object inside a RAM region.
        let ok = timed(&MAP_NS, || {
            os_map(at, h, handle, foff + (hpa - gbase), writable)
        });
        if !ok {
            // Whatever the host left there, it is reserved again.
            reserve(at, h);
            if self.wins[i].pages.remove(&hpn).is_some() {
                MAPPED.fetch_sub(1, Ordering::Relaxed);
            }
            return false;
        }
        let w = &mut self.wins[i];
        if w.pages.insert(hpn, (hpa, writable)).is_none() {
            MAPPED.fetch_add(1, Ordering::Relaxed);
        }
        self.maps_now += 1;
        if size_shift > self.hshift && size_shift < 64 {
            w.blocks
                .insert((size_shift as u64) << 56 | hva >> size_shift);
            w.block_shifts |= 1 << size_shift;
        }
        true
    }

    /// The running window maps the host page at `hva` (aligned) from walks
    /// of each of its 4 KiB pieces (`pieces[i]` for `hva + i * 4 KiB`: the
    /// physical address, writable, global; `None`: EL0 may not read it), if
    /// `group` allows it. `write`: the fault was a store, which needs a
    /// writable mapping.
    pub fn map_group(
        &mut self,
        hva: u64,
        pieces: &[Option<(u64, bool, bool)>],
        write: bool,
    ) -> bool {
        match group(pieces, self.hpage()) {
            Some((hpa, writable)) if writable || !write => self.map_host(hva, hpa, writable, 12),
            _ => false,
        }
    }

    /// A TLBI of `va` (its whole guest page of 2^`page_shift` bytes) for
    /// `asid` (`None`: every address space).
    pub fn invalidate_va(&mut self, va: u64, asid: Option<u16>, page_shift: u32) {
        if va >> 55 & 1 != 0 {
            // The kernel's half: global pages, whatever the ASID.
            self.kinvalidate(va, page_shift);
            return;
        }
        if va >= win_size() {
            return;
        }
        let h = self.hpage();
        let first = va >> page_shift << page_shift;
        let (lo, hi) = (
            first & !(h - 1),
            (first + (1 << page_shift)).next_multiple_of(h),
        );
        for i in 0..self.nwin {
            let Some((a, _)) = self.wins[i].key else {
                continue;
            };
            if asid.is_some_and(|x| x != a) || self.wins[i].pages.is_empty() {
                continue;
            }
            for hp in (lo..hi.min(win_size())).step_by(h as usize) {
                if self.wins[i].pages.remove(&(hp >> self.hshift)).is_some() {
                    MAPPED.fetch_sub(1, Ordering::Relaxed);
                    self.stats.unmaps += 1;
                    reserve(self.wins[i].base + hp, h);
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
                    let end = (start + (1 << shift)).min(win_size());
                    let hs = self.hshift;
                    let w = &mut self.wins[i];
                    let before = w.pages.len();
                    w.pages.retain(|&p, _| !(start..end).contains(&(p << hs)));
                    MAPPED.fetch_sub(before - w.pages.len(), Ordering::Relaxed);
                    self.stats.unmaps += (before - self.wins[i].pages.len()) as u64;
                    reserve(self.wins[i].base + start, end - start);
                }
            }
        }
    }

    /// The running window's host pages (VA, physical, writable), if it
    /// belongs to `asid` and holds no more than `max` pages and no block.
    pub fn running_pages(&self, asid: u16, max: usize) -> Option<Vec<(u64, u64, bool)>> {
        let w = self.wins.get(self.current)?;
        if w.key.is_none_or(|(a, _)| a != asid) || w.pages.len() > max || !w.blocks.is_empty() {
            return None;
        }
        Some(
            w.pages
                .iter()
                .map(|(&hpn, &(pa, wr))| (hpn << self.hshift, pa, wr))
                .collect(),
        )
    }

    /// A TLBI of `asid` for the running window, done as an immediate refill
    /// from the guest's tables (which a TLB may do at any time): `still`
    /// says for each 4 KiB guest page whether the tables still map it (to
    /// which physical page, and if so whether writable). A host page stays
    /// only if every piece still maps to the same place; it is made
    /// read-only if any piece became so; the rest go.
    pub fn revalidate(&mut self, mut still: impl FnMut(u64) -> Option<(u64, bool)>) {
        let i = self.current;
        let base = self.wins[i].base;
        let h = self.hpage();
        let pages: Vec<(u64, (u64, bool))> =
            self.wins[i].pages.iter().map(|(&v, &e)| (v, e)).collect();
        for (hpn, (pa, wr)) in pages {
            let va = hpn << self.hshift;
            let mut same = true;
            let mut all_w = true;
            for off in (0..h).step_by(PIECE as usize) {
                match still(va + off) {
                    Some((p, w)) if p == pa + off => all_w &= w,
                    _ => {
                        same = false;
                        break;
                    }
                }
            }
            if same {
                if wr && !all_w {
                    if os_read_only(base + va, h) {
                        self.wins[i].pages.insert(hpn, (pa, false));
                        self.stats.downgrades += 1;
                        continue;
                    }
                } else {
                    self.stats.kept += 1;
                    continue;
                }
            }
            self.wins[i].pages.remove(&hpn);
            MAPPED.fetch_sub(1, Ordering::Relaxed);
            self.stats.unmaps += 1;
            reserve(base + va, h);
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
        self.kclear();
    }

    /// Empties window `i` (its address space stays its own).
    fn clear(&mut self, i: usize) {
        let h = self.hpage();
        let hs = self.hshift;
        let w = &mut self.wins[i];
        if w.pages.is_empty() && w.blocks.is_empty() {
            return;
        }
        self.stats.clears += 1;
        let n = w.pages.len();
        MAPPED.fetch_sub(n, Ordering::Relaxed);
        let base = w.base;
        if n <= 16 && w.blocks.is_empty() {
            for &p in w.pages.keys() {
                reserve(base + (p << hs), h);
            }
        } else {
            reserve(base, win_size());
        }
        w.pages.clear();
        w.blocks.clear();
        w.block_shifts = 0;
    }

    /// Whether the running window has the host page of `va`.
    pub fn has(&self, va: u64) -> bool {
        self.current < self.nwin
            && self.wins[self.current]
                .pages
                .contains_key(&(va >> self.hshift))
    }

    // ------------------------------------------------- the kernel window (EL1)

    /// Whether this CPU has a kernel window (its EL1 code may be translated
    /// with `Ctx::fastmem_el1`).
    pub fn has_kernel_window(&self) -> bool {
        self.kwin.is_some()
    }

    /// Gives this CPU a kernel window whatever the environment says (tests).
    #[cfg(test)]
    pub fn add_kernel_window(&mut self) {
        if self.kwin.is_some() {
            return;
        }
        let base = os_reserve(None, ksize() + GUARD).expect("a kernel window");
        self.kwin = Some(KWin {
            base,
            runs: Default::default(),
            blocks: FastSet::default(),
            block_shifts: 0,
            churn: Default::default(),
            no_map: FastSet::default(),
        });
    }

    /// Takes this CPU's kernel window away, whatever the environment said
    /// (tests; before any code ran).
    #[cfg(test)]
    pub fn drop_kernel_window(&mut self) {
        if let Some(k) = self.kwin.take() {
            os_release(k.base, ksize() + GUARD);
        }
    }

    /// The base EL1 fastmem code adds to a kernel VA (`CpuState::fk_base`):
    /// the kernel window's base + 2^kbits, so that `fk_base + va` (wrapping)
    /// is the window offset `va + 2^kbits`; else the dead window.
    pub fn kernel_base(&self) -> u64 {
        self.kwin.as_ref().map_or(self.dead, |k| {
            if kbottom() {
                // `EOR` of the address with bits 63..36 is the offset.
                k.base
            } else {
                k.base.wrapping_add(1 << korigin())
            }
        })
    }

    /// The kernel VA a fault at host `addr` is for, if it is inside the
    /// kernel window (not its guard).
    pub fn kva_of(&self, addr: u64) -> Option<u64> {
        let k = self.kwin.as_ref()?;
        let off = addr.wrapping_sub(k.base);
        (off < ksize()).then(|| off.wrapping_sub(1 << korigin()))
    }

    /// Whether `pa .. pa + len` lies in one RAM region the windows map.
    pub fn is_ram(&self, pa: u64, len: u64) -> bool {
        self.regions
            .iter()
            .any(|&(b, s, _, _)| pa >= b && pa.saturating_add(len) <= b + s)
    }

    /// Whether the kernel window maps the byte at kernel VA `va`, and if
    /// so whether writable.
    pub fn kernel_has(&self, va: u64) -> Option<bool> {
        let k = self.kwin.as_ref()?;
        let off = koff(va);
        let (&start, &(len, _, w)) = k.runs.range(..=off).next_back()?;
        (off - start < len).then_some(w)
    }

    /// Maps `len` bytes at kernel VA `va` (host-page aligned, inside the
    /// window) to guest RAM at `pa` (contiguous, inside one RAM region), one
    /// host mapping, replacing whatever the window has there; `block`: the
    /// guest mapping's log2 size when it is a block larger than its page.
    /// The caller walked every page at EL1 (global, allowed; `writable` only
    /// if EL1 may write each). Returns whether it is mapped.
    pub fn kmap(&mut self, va: u64, pa: u64, len: u64, writable: bool, block: Option<u32>) -> bool {
        let h = self.hpage();
        let off = koff(va);
        if self.kwin.is_none()
            || len == 0
            || off >= ksize()
            || len > ksize() - off
            || (off | pa | len) & (h - 1) != 0
        {
            return false;
        }
        let Some(&(gbase, _, handle, foff)) = self
            .regions
            .iter()
            .find(|&&(b, s, _, _)| pa >= b && pa + len <= b + s)
        else {
            return false;
        };
        self.kunmap_range(off, off + len);
        // A host mapping in a reservation splits it: count two.
        if MAPPED.load(Ordering::Relaxed) + 2 > budget() {
            self.kclear();
            if MAPPED.load(Ordering::Relaxed) + 2 > budget() {
                return false;
            }
        }
        let k = self.kwin.as_mut().unwrap();
        let at = k.base + off;
        // Inside our own kernel window (off + len <= ksize()), replaced by
        // pages of the guest RAM object inside a RAM region. Not populated:
        // the run's other pages may never be touched (no host memory for
        // guest pages nobody uses).
        let ok = timed(&MAP_NS, || {
            os_map_lazy(at, len, handle, foff + (pa - gbase), writable)
        });
        if !ok {
            reserve(at, len);
            return false;
        }
        k.runs.insert(off, (len, pa, writable));
        if let Some(s) = block.filter(|&s| s < 64) {
            k.blocks.insert((s as u64) << 56 | off >> s);
            k.block_shifts |= 1 << s;
        }
        MAPPED.fetch_add(2, Ordering::Relaxed);
        self.stats.kruns += 1;
        self.stats.kpages += len >> self.hshift;
        true
    }

    /// Unmaps every run of the kernel window that overlaps window offsets
    /// `lo .. hi` (whole runs: re-reserved inaccessible in one step each).
    fn kunmap_range(&mut self, lo: u64, hi: u64) {
        let Some(k) = self.kwin.as_mut() else {
            return;
        };
        let mut gone = Vec::new();
        for (&start, &(len, _, _)) in k.runs.range(..hi).rev() {
            if start + len <= lo {
                break;
            }
            gone.push((start, len));
        }
        if !gone.is_empty() {
            // The next fault there is a new one, not a repeat.
            self.last_fault = (0, 0);
        }
        if dbg() && !gone.is_empty() {
            static N: AtomicUsize = AtomicUsize::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 40 {
                crate_core::info!("kunmap {lo:#x}..{hi:#x}: {:?} bt={}", gone, std::backtrace::Backtrace::force_capture().to_string().lines().filter(|l| l.contains("crate_jit")).take(6).collect::<Vec<_>>().join(" | "));
            }
        }
        for (start, len) in gone {
            k.runs.remove(&start);
            reserve(k.base + start, len);
            MAPPED.fetch_sub(2, Ordering::Relaxed);
            self.stats.kunmaps += 1;
        }
    }

    /// A TLBI of kernel VA `va` (its guest page of 2^`page_shift` bytes,
    /// and every block mapping a run was made from that holds it).
    fn kinvalidate(&mut self, va: u64, page_shift: u32) {
        let Some(k) = self.kwin.as_ref() else {
            return;
        };
        if k.runs.is_empty() {
            return;
        }
        let off = koff(va);
        if off >= ksize() {
            return;
        }
        let first = off >> page_shift << page_shift;
        let (mut lo, mut hi) = (first, first + (1 << page_shift));
        let mut shifts = k.block_shifts;
        let mut hit = Vec::new();
        while shifts != 0 {
            let s = shifts.trailing_zeros();
            shifts &= shifts - 1;
            let key = (s as u64) << 56 | off >> s;
            if k.blocks.contains(&key) {
                hit.push(key);
                lo = lo.min(off >> s << s);
                hi = hi.max((off >> s << s) + (1 << s));
            }
        }
        if let Some(k) = self.kwin.as_mut() {
            for key in hit {
                k.blocks.remove(&key);
            }
        }
        let before = self.stats.kunmaps;
        self.kunmap_range(lo, hi.min(ksize()));
        if self.stats.kunmaps != before {
            let k = self.kwin.as_mut().unwrap();
            if k.churn.len() > 65536 {
                k.churn.clear();
            }
            let page = va >> 12;
            let n = k.churn.entry(page).or_insert(0);
            *n += 1;
            if *n >= CHURN && k.no_map.len() < 65536 {
                k.no_map.insert(page);
                self.stats.kchurny += 1;
            }
        }
    }

    /// Whether the kernel VA page of `va` churned (TLBIs keep removing its
    /// mapping): it is not mapped again.
    pub fn kernel_churny(&self, va: u64) -> bool {
        self.kwin
            .as_ref()
            .is_some_and(|k| !k.no_map.is_empty() && k.no_map.contains(&(va >> 12)))
    }

    /// Empties the kernel window.
    fn kclear(&mut self) {
        let Some(k) = self.kwin.as_mut() else {
            return;
        };
        if k.runs.is_empty() && k.blocks.is_empty() {
            return;
        }
        MAPPED.fetch_sub(2 * k.runs.len(), Ordering::Relaxed);
        k.runs.clear();
        k.blocks.clear();
        k.block_shifts = 0;
        reserve(k.base, ksize());
        self.stats.kclears += 1;
        self.last_fault = (0, 0);
    }

    /// Host pages mapped in this CPU's windows.
    pub fn mapped(&self) -> usize {
        self.wins.iter().map(|w| w.pages.len()).sum()
    }
}

impl Drop for Fastmem {
    fn drop(&mut self) {
        let s = self.stats;
        if s.faults + s.promotions > 0 {
            crate_core::info!(
                "fastmem: a CPU's totals: {} address spaces promoted, {} rests, {} wakes; {} faults: {} mapped \
                 (+{} around, {} by fills), {} to the slow path ({} on host pages that cannot be mapped); \
                 {} unmaps, {} windows emptied",
                s.promotions,
                s.rests,
                s.wakes,
                s.faults,
                s.fault_maps,
                s.around_maps,
                s.fill_maps,
                s.redirects,
                s.unmappable,
                s.unmaps,
                s.clears
            );
        }
        if s.kfaults > 0 {
            crate_core::info!(
                "fastmem: a CPU's kernel window: {} faults: {} mapped ({} runs, {} host pages), {} to the slow \
                 path ({} not RAM); {} runs unmapped, emptied {} times; {} churning pages, {} code pages demoted",
                s.kfaults,
                s.kfault_maps,
                s.kruns,
                s.kpages,
                s.kredirects,
                s.knot_ram,
                s.kunmaps,
                s.kclears,
                s.kchurny,
                s.kdemoted
            );
        }
        MAPPED.fetch_sub(self.mapped(), Ordering::Relaxed);
        for w in &self.wins {
            // Our own reservations; no translated code of this CPU runs.
            os_release(w.base, stride());
        }
        if let Some(k) = &self.kwin {
            MAPPED.fetch_sub(2 * k.runs.len(), Ordering::Relaxed);
            os_release(k.base, ksize() + GUARD);
        }
    }
}

/// Whether a host page of `hpage` bytes whose 4 KiB pieces the guest maps
/// as `pieces` (physical address, writable, global; `None`: EL0 may not
/// read it) can be one mapping: every piece readable at EL0, none global,
/// physically contiguous from a host-page-aligned address. Returns that
/// address and whether every piece is writable. A host page holding any
/// guest page the guest may not access is never mapped, and is mapped
/// writable only if every guest page in it is.
pub(crate) fn group(pieces: &[Option<(u64, bool, bool)>], hpage: u64) -> Option<(u64, bool)> {
    if pieces.len() as u64 * PIECE != hpage {
        return None;
    }
    let (first, _, _) = pieces[0]?;
    if first & (hpage - 1) != 0 {
        return None;
    }
    let mut writable = true;
    for (i, p) in pieces.iter().enumerate() {
        let (pa, w, global) = (*p)?;
        if global || pa != first + i as u64 * PIECE {
            return None;
        }
        writable &= w;
    }
    Some((first, writable))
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
    /// translated code's SP is the CPU state, not a stack. Always true:
    /// signals reach every thread.
    pub(crate) fn set_current(cpu: *mut Cpu) -> bool {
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
        true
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

/// Apple systems: a Mach exception port per vCPU thread (comes before a
/// debugger's task port), or the signal fallback when `configure` found
/// exception ports unusable and no debugger attached.
#[cfg(target_vendor = "apple")]
mod handler {
    use std::cell::{Cell, RefCell};
    use std::ffi::c_void;
    use std::sync::atomic::Ordering;

    use crate::backend::Cpu;

    thread_local! {
        static CATCHER: RefCell<Option<crate_mach::Catcher>> = const { RefCell::new(None) };
        static REFUSED: Cell<bool> = const { Cell::new(false) };
    }

    pub(crate) fn install() {
        if super::DELIVERY.load(Ordering::Acquire) == 2 {
            crate_mach::signals::install();
        }
    }

    /// The thread's handler: the CPU's fault handling, timed.
    unsafe fn on_fault(ctx: *mut c_void, pc: u64, addr: u64) -> Option<u64> {
        let cpu = ctx as *mut Cpu;
        // SAFETY: `ctx` is the CPU whose translated code this thread runs
        // (set below); the thread is stopped in the fault (a Mach exception:
        // suspended until we answer; a signal: we run on it), so nothing
        // else of the CPU is borrowed meanwhile.
        crate::fastmem::timed(&crate::fastmem::FAULT_NS, || unsafe {
            (*cpu).fastmem_fault(pc, addr)
        })
    }

    /// Translated code of `cpu` is about to run on this thread (null: no
    /// more). Whether a fault of it will reach `fastmem_fault`: `false` if
    /// this thread could not get an exception port, and the caller must
    /// then run without fastmem.
    pub(crate) fn set_current(cpu: *mut Cpu) -> bool {
        match super::DELIVERY.load(Ordering::Acquire) {
            1 => CATCHER.with(|c| {
                let mut c = c.borrow_mut();
                if c.is_none() {
                    if cpu.is_null() || REFUSED.with(Cell::get) {
                        return cpu.is_null();
                    }
                    match crate_mach::Catcher::install(on_fault) {
                        Ok(x) => *c = Some(x),
                        Err(e) => {
                            REFUSED.with(|r| r.set(true));
                            crate_core::warn!(
                                "fastmem: a vCPU thread got no exception port ({e}); that CPU runs without fastmem"
                            );
                            return false;
                        }
                    }
                }
                c.as_ref().unwrap().set_ctx(cpu.cast());
                true
            }),
            2 => {
                crate_mach::signals::set_thread(Some(on_fault), cpu.cast());
                true
            }
            _ => cpu.is_null(),
        }
    }
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
mod handler {
    use crate::backend::Cpu;
    pub(crate) fn install() {}
    pub(crate) fn set_current(cpu: *mut Cpu) -> bool {
        cpu.is_null()
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    const K: u64 = 4096;
    const G: u64 = 1 << 30;

    #[test]
    fn a_host_page_maps_only_a_contiguous_run_of_user_pages() {
        let h = 4 * K;
        let base = 0x4010_0000;
        let rw = |i: u64| Some((base + i * K, true, false));
        // Four contiguous writable pieces: one writable mapping.
        assert_eq!(group(&[rw(0), rw(1), rw(2), rw(3)], h), Some((base, true)));
        // One read-only piece: read-only for all four.
        let ro2 = Some((base + 2 * K, false, false));
        assert_eq!(group(&[rw(0), rw(1), ro2, rw(3)], h), Some((base, false)));
        // A piece elsewhere, out of order, missing, global, or a run that
        // does not start at a host-page boundary: never.
        let far = Some((base + 9 * K, true, false));
        assert_eq!(group(&[rw(0), rw(1), far, rw(3)], h), None);
        assert_eq!(group(&[rw(1), rw(0), rw(2), rw(3)], h), None);
        assert_eq!(group(&[rw(0), None, rw(2), rw(3)], h), None);
        let global = Some((base + 2 * K, true, true));
        assert_eq!(group(&[rw(0), rw(1), global, rw(3)], h), None);
        let off = |i: u64| Some((base + K + i * K, true, false));
        assert_eq!(group(&[off(0), off(1), off(2), off(3)], h), None);
        // The wrong number of pieces.
        assert_eq!(group(&[rw(0), rw(1)], h), None);
        // 4 KiB host pages: any single readable user page.
        let one = Some((base + 3 * K, false, false));
        assert_eq!(group(&[one], K), Some((base + 3 * K, false)));
    }

    /// The layout `choose_layout` picks from the Apple candidates on a fake
    /// host with `budget` bytes of address space: (bits, windows per CPU,
    /// reservations kept).
    fn choose(
        budget: u64,
        cpus: usize,
        headroom: u64,
        fixed: Option<u32>,
    ) -> Option<(u32, usize, usize)> {
        use std::cell::Cell;
        let used = Cell::new(0u64);
        let next = Cell::new(0x1_0000_0000u64);
        let mut r = |len: u64| {
            if used.get() + len > budget {
                return None;
            }
            used.set(used.get() + len);
            next.set(next.get() + len);
            Some(next.get() - len)
        };
        let mut l = |_at: u64, len: u64| used.set(used.get() - len);
        let got = choose_layout(
            cpus,
            &APPLE_CANDIDATES,
            headroom,
            fixed,
            false,
            &mut r,
            &mut l,
        );
        let kept = got
            .as_ref()
            .map_or(0, |g| g.2.len() as u64 * ((1 << g.0) + GUARD));
        assert_eq!(used.get(), kept, "only the chosen layout stays reserved");
        got.map(|(b, n, v)| (b, n, v.len()))
    }

    #[test]
    fn the_layout_falls_back_to_smaller_windows_as_the_budget_shrinks() {
        // macOS (128 TiB): the full layout.
        assert_eq!(choose(128 << 40, 4, 10 * G, None), Some((39, 8, 33)));
        // 2.6 TiB: one 512 GiB window per CPU and the dead one.
        assert_eq!(choose(2600 * G, 4, 10 * G, None), Some((39, 1, 5)));
        // iOS jumbo (~50 GiB free), 4 CPUs, 10 GiB to spare: 4 GiB windows,
        // two per CPU; with a little more room one 8 GiB window per CPU.
        assert_eq!(choose(50 * G, 4, 10 * G, None), Some((32, 2, 9)));
        assert_eq!(choose(52 * G, 4, 10 * G, None), Some((33, 1, 5)));
        // One CPU: larger windows fit.
        assert_eq!(choose(50 * G, 1, 10 * G, None), Some((34, 1, 2)));
        // Too small for anything: off.
        assert_eq!(choose(12 * G, 4, 10 * G, None), None);
        // An earlier machine fixed the size: only that size.
        assert_eq!(choose(128 << 40, 4, 10 * G, Some(32)), Some((32, 4, 17)));
        assert_eq!(choose(30 * G, 4, 10 * G, Some(34)), None);
    }

    #[test]
    fn a_partly_reserved_layout_is_given_back() {
        use std::cell::Cell;
        let live = Cell::new(0u64);
        let mut r = |len: u64| {
            if live.get() + len > 40 * G {
                return None;
            }
            live.set(live.get() + len);
            Some(0x1000)
        };
        let mut l = |_at: u64, len: u64| live.set(live.get() - len);
        // Two of the three 16 GiB strides fit, the third does not.
        let got = choose_layout(2, &[(34, 1), (33, 1)], 0, None, false, &mut r, &mut l).unwrap();
        assert_eq!((got.0, got.1, got.2.len()), (33, 1, 3));
        assert_eq!(live.get(), 3 * ((1 << 33) + GUARD));
    }
}
