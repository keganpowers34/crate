// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The dispatcher and the EL1 machine: the trampoline that enters and leaves
//! translated code, finding (or making) the block for the guest PC, acting on
//! why a block returned, and everything translated code leaves to Rust --
//! exceptions, system registers, the generic timer, self-hosted debug, TLB and
//! cache maintenance, PSCI -- and the CPU backend that runs one host thread
//! per guest CPU.

use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use crate_core::board::Board;
use crate_core::memory::GuestMemory;
use crate_host::jit::JitRegion;

use crate::cache::{BlockKey, Dropped, FastHasher, FastMap};
pub use crate::cache::{CodeCache, SharedCode};
use crate::mmu::{self, Access};
use crate::smp::{DROP_ALL, Remote, Smp};
use crate::state::{
    CpuState, Exit, JC_ENTRIES, JcEntry, MONITOR_CLEAR, MmuRegs, TLB_BITS, TLB_ENTRIES,
    TLB_INVALID, TLB_SHIFT, TlbEntry, TlbKind, offsets, tlb_index,
};
use crate::translate::{Ctx, ERET_MARKER, FETCH_ABORT, SYSTEM_WORD_MARKER};

// The host ABI functions that enter a block and return through its exit.
unsafe extern "C" {
    fn crate_jit_enter(state: *mut CpuState) -> u64;
    /// Only its address is used (stored in `CpuState.epilogue`).
    fn crate_jit_epilogue();
}

core::arch::global_asm!(
    ".p2align 2",
    // Mach-O symbols carry a leading underscore; ELF ones do not.
    ".globl _crate_jit_enter",
    ".globl crate_jit_enter",
    "_crate_jit_enter:",
    "crate_jit_enter:",
    // Save the host's callee-saved registers and make a frame.
    "stp x29, x30, [sp, #-176]!",
    "stp x19, x20, [sp, #16]",
    "stp x21, x22, [sp, #32]",
    "stp x23, x24, [sp, #48]",
    "stp x25, x26, [sp, #64]",
    "stp x27, x28, [sp, #80]",
    "stp d8,  d9,  [sp, #96]",
    "stp d10, d11, [sp, #112]",
    "stp d12, d13, [sp, #128]",
    "stp d14, d15, [sp, #144]",
    // Remember the host stack, then make SP the address of the state's
    // registers (`offsets::ANCHOR` into it).
    "mov x9, sp",
    "add sp, x0, #{anchor}, lsl #12",
    "str x9, [sp, #{host_sp}]",
    // Load the guest's flags and SIMD registers. The guest's FPCR and FPSR
    // stay in the host's registers between runs (the dispatcher does no
    // floating point, and reading or writing them stalls the pipeline), so
    // they are neither loaded here nor saved on the way out.
    "ldr x9, [sp, #{nzcv}]",
    "msr nzcv, x9",
    "ldp q0,  q1,  [sp, #({v}+0)]",
    "ldp q2,  q3,  [sp, #({v}+32)]",
    "ldp q4,  q5,  [sp, #({v}+64)]",
    "ldp q6,  q7,  [sp, #({v}+96)]",
    "ldp q8,  q9,  [sp, #({v}+128)]",
    "ldp q10, q11, [sp, #({v}+160)]",
    "ldp q12, q13, [sp, #({v}+192)]",
    "ldp q14, q15, [sp, #({v}+224)]",
    "ldp q16, q17, [sp, #({v}+256)]",
    "ldp q18, q19, [sp, #({v}+288)]",
    "ldp q20, q21, [sp, #({v}+320)]",
    "ldp q22, q23, [sp, #({v}+352)]",
    "ldp q24, q25, [sp, #({v}+384)]",
    "ldp q26, q27, [sp, #({v}+416)]",
    "ldp q28, q29, [sp, #({v}+448)]",
    "ldp q30, q31, [sp, #({v}+480)]",
    // Load guest X0..X30 but X15..X17 (a block takes them from their slots
    // when it needs them) and X18 (virtual: it lives in the state).
    "ldp x0,  x1,  [sp, #({x}+0)]",
    "ldp x2,  x3,  [sp, #({x}+16)]",
    "ldp x4,  x5,  [sp, #({x}+32)]",
    "ldp x6,  x7,  [sp, #({x}+48)]",
    "ldp x8,  x9,  [sp, #({x}+64)]",
    "ldp x10, x11, [sp, #({x}+80)]",
    "ldp x12, x13, [sp, #({x}+96)]",
    "ldr x14, [sp, #({x}+112)]",
    "ldr x19, [sp, #({x}+152)]",
    "ldp x20, x21, [sp, #({x}+160)]",
    "ldp x22, x23, [sp, #({x}+176)]",
    "ldp x24, x25, [sp, #({x}+192)]",
    "ldp x26, x27, [sp, #({x}+208)]",
    "ldp x28, x29, [sp, #({x}+224)]",
    "ldr x30, [sp, #({x}+240)]",
    // On Linux, X18 is an ordinary temporary: fastmem may keep the running
    // window's base there (`fastmem::x18`). A NOP elsewhere.
    ".inst {x18_load}",
    // Jump to the block.
    "ldr x16, [sp, #{dispatch}]",
    "br x16",
    // Mach-O symbols carry a leading underscore; ELF ones do not.
    ".globl _crate_jit_epilogue",
    ".globl crate_jit_epilogue",
    "_crate_jit_epilogue:",
    "crate_jit_epilogue:",
    // Reached from a stub with SP = state block; return the exit code.
    "ldr w0, [sp, #{exit}]",
    "ldr x9, [sp, #{host_sp}]",
    "mov sp, x9",
    "ldp d14, d15, [sp, #144]",
    "ldp d12, d13, [sp, #128]",
    "ldp d10, d11, [sp, #112]",
    "ldp d8,  d9,  [sp, #96]",
    "ldp x27, x28, [sp, #80]",
    "ldp x25, x26, [sp, #64]",
    "ldp x23, x24, [sp, #48]",
    "ldp x21, x22, [sp, #32]",
    "ldp x19, x20, [sp, #16]",
    "ldp x29, x30, [sp], #176",
    "ret",
    anchor = const offsets::ANCHOR >> 12,
    host_sp = const offsets::HOST_SP,
    nzcv = const offsets::NZCV,
    v = const offsets::V,
    x = const offsets::X,
    dispatch = const offsets::DISPATCH_TARGET,
    exit = const offsets::EXIT,
    x18_load = const X18_LOAD,
);

/// `LDR X18, [SP, #FM_BASE]` on Linux, a NOP elsewhere (X18 is the
/// platform's register there).
const X18_LOAD: u32 = if cfg!(target_os = "linux") {
    0xf940_0000 | (offsets::FM_BASE / 8) << 10 | 31 << 5 | 18
} else {
    0xd503_201f
};

// The guest's FPCR and FPSR live in the host's registers of this thread (see
// the trampoline); the dispatcher reads and writes them there.
fn fpcr() -> u64 {
    let v: u64;
    // SAFETY: reads a register.
    unsafe { std::arch::asm!("mrs {}, fpcr", out(reg) v, options(nomem, nostack)) };
    v
}
fn fpsr() -> u64 {
    let v: u64;
    // SAFETY: reads a register.
    unsafe { std::arch::asm!("mrs {}, fpsr", out(reg) v, options(nomem, nostack)) };
    v
}
fn set_fpcr(v: u64) {
    // SAFETY: the guest's FPCR, which the dispatcher's own code does not rely on.
    unsafe { std::arch::asm!("msr fpcr, {}", in(reg) v, options(nomem, nostack)) };
}
fn set_fpsr(v: u64) {
    // SAFETY: as for set_fpcr.
    unsafe { std::arch::asm!("msr fpsr, {}", in(reg) v, options(nomem, nostack)) };
}

fn epilogue_addr() -> u64 {
    let f: unsafe extern "C" fn() = crate_jit_epilogue;
    f as usize as u64
}

impl CodeCache {
    /// A cache of `bytes` of executable memory whose fast paths are on unless
    /// the environment says `CRATE_JIT_SLOW=1`.
    pub fn new(bytes: usize) -> crate_core::Result<Self> {
        Self::with_mode(bytes, !slow_from_env())
    }

    /// A cache with the fast paths on or off.
    pub fn with_mode(bytes: usize, fast: bool) -> crate_core::Result<Self> {
        let helper: unsafe extern "C" fn(*mut Cpu, *const u8, *mut CpuState) -> u64 =
            crate::mem::jit_mem;
        // Two mappings of the same pages, one writable and one executable, so
        // translating and patching never switch a thread's W^X state.
        Ok(CodeCache::with_region(
            JitRegion::new_dual(bytes)?,
            helper as usize as u64,
            fast,
        ))
    }

    /// A cache in `region` (a slice of a machine's shared region, say).
    pub fn in_region(region: JitRegion, fast: bool) -> Self {
        let helper: unsafe extern "C" fn(*mut Cpu, *const u8, *mut CpuState) -> u64 =
            crate::mem::jit_mem;
        CodeCache::with_region(region, helper as usize as u64, fast)
    }

    pub fn epilogue_addr() -> u64 {
        epilogue_addr()
    }
}

impl SharedCode {
    /// Shared code in a region of `bytes` of its own, for CPUs driven by
    /// threads with no machine (tests): blocks may be chained to at once.
    pub fn standalone(bytes: usize, fast: bool) -> crate_core::Result<Arc<Self>> {
        let helper: unsafe extern "C" fn(*mut Cpu, *const u8, *mut CpuState) -> u64 =
            crate::mem::jit_mem;
        Ok(SharedCode::new(
            JitRegion::new_dual(bytes)?,
            helper as usize as u64,
            fast,
            None,
        ))
    }
}

/// The size of the shared code's region: `default`, or a smaller
/// `CRATE_JIT_SHARED_MB` (for testing the reuse of a full region).
fn shared_bytes(default: usize) -> usize {
    std::env::var("CRATE_JIT_SHARED_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(default, |mb| (mb << 20).clamp(1 << 20, default))
}

/// Whether the environment turns the fast paths off (`CRATE_JIT_SLOW=1`), so
/// a failure can be re-run on the plain translation.
pub fn slow_from_env() -> bool {
    std::env::var("CRATE_JIT_SLOW").is_ok_and(|v| v != "0" && !v.is_empty())
}

/// Why `Cpu::run` returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Svc(u32),
    Hvc(u32),
    Smc(u32),
    Brk(u32),
    Undefined(u32),
    Sysreg,
    Exception,
    Unknown(u32),
}

/// A list of the entries of a table filled since it was last emptied, so
/// emptying it touches only those, until there are too many to track.
struct Filled {
    idx: Vec<u16>,
    overflow: bool,
}

impl Filled {
    const MAX: usize = 8192;

    fn new() -> Self {
        Filled {
            idx: Vec::with_capacity(Self::MAX),
            overflow: false,
        }
    }

    fn overflowed(&self) -> bool {
        self.overflow
    }

    fn push(&mut self, i: usize) {
        if self.idx.len() < Self::MAX {
            self.idx.push(i as u16);
        } else {
            self.overflow = true;
        }
    }

    /// Visits the entries that may be in use: those listed, or all of them.
    fn each(&self, len: usize, mut f: impl FnMut(usize)) {
        if self.overflow {
            (0..len).for_each(f);
        } else {
            self.idx.iter().for_each(|&i| f(i as usize));
        }
    }

    fn clear(&mut self) {
        self.idx.clear();
        self.overflow = false;
    }
}

/// What the Rust side keeps about each software-TLB entry beyond what the
/// fast path needs: the size of the mapping it came from and whether that
/// mapping was global, and lists of the entries an invalidation must visit,
/// so a TLBI of a user address does not scan what only the kernel uses.
pub(crate) struct TlbBook {
    /// Per TLB and entry: log2 of the mapping size (64 with the MMU off), and
    /// bit 7 set for a non-global mapping.
    meta: Box<[[u8; TLB_ENTRIES]; 4]>,
    /// Every entry filled.
    filled: [Filled; 4],
    /// Entries for the lower half of the address space (TTBR0); for the EL0
    /// TLBs that is every entry.
    low: [Filled; 4],
    /// Entries from blocks, by half of the address space (0 lower, 1 upper):
    /// a TLBI of one address drops every piece.
    large: [[Filled; 2]; 4],
    /// Some upper-half entry is non-global (only with a split kernel map).
    ng_high: [bool; 4],
    /// Some entry is global or in the upper half: one a TLBI for another
    /// address space can still reach (in the EL0 TLBs, which otherwise hold
    /// only the running address space's lower-half translations).
    shared: [bool; 4],
    /// The largest block any entry came from, as log2 of its size (0 for
    /// none), so an invalidation of one address looks for the pieces of a
    /// block only among the entries the largest block around it could have.
    max_shift: [u8; 4],
    /// The blocks the pieces in `large` came from, by TLB and half, so an
    /// invalidation of an address no block covers (a page of vmalloc space,
    /// a user page: almost every TLBI VAE1) skips the pieces altogether.
    blocks: [[BlockSet; 2]; 4],
}

/// The distinct blocks (log2 of the size, VA >> size) entries were filled
/// from since the list of their pieces was last emptied.
#[derive(Default)]
struct BlockSet {
    /// Each block as `size << 56 | VA >> size`.
    set: HashSet<u64, BuildHasherDefault<FastHasher>>,
    /// Bit n set: some block of 2^n bytes is in `set`.
    shifts: u64,
    /// Some entry came from no translation at all (the MMU off): it covers
    /// every address.
    all: bool,
    /// The last block added, which most fills repeat.
    last: u64,
}

impl BlockSet {
    fn key(shift: u32, va: u64) -> u64 {
        (shift as u64) << 56 | va >> shift
    }

    fn add(&mut self, shift: u32, va: u64) {
        if shift >= 64 {
            self.all = true;
            return;
        }
        let key = Self::key(shift, va);
        if key != self.last {
            self.last = key;
            self.set.insert(key);
            self.shifts |= 1 << shift;
        }
    }

    /// Whether a block some entry came from may hold `va`.
    fn may_cover(&self, va: u64) -> bool {
        if self.all {
            return true;
        }
        let mut shifts = self.shifts;
        while shifts != 0 {
            let shift = shifts.trailing_zeros();
            if self.set.contains(&Self::key(shift, va)) {
                return true;
            }
            shifts &= shifts - 1;
        }
        false
    }

    fn clear(&mut self) {
        if !self.set.is_empty() {
            self.set.clear();
        }
        self.shifts = 0;
        self.all = false;
        self.last = 0;
    }
}

const META_NG: u8 = 1 << 7;

impl TlbBook {
    fn new() -> Self {
        let f = || [Filled::new(), Filled::new(), Filled::new(), Filled::new()];
        TlbBook {
            meta: Box::new([[0; TLB_ENTRIES]; 4]),
            filled: f(),
            low: f(),
            large: [
                [Filled::new(), Filled::new()],
                [Filled::new(), Filled::new()],
                [Filled::new(), Filled::new()],
                [Filled::new(), Filled::new()],
            ],
            ng_high: [false; 4],
            shared: [false; 4],
            max_shift: [0; 4],
            blocks: Default::default(),
        }
    }

    pub(crate) fn filled(&mut self, tlb: usize, i: usize, va: u64, size_shift: u32, global: bool) {
        let shift = size_shift.min(64) as u8;
        self.meta[tlb][i] = shift | if global { 0 } else { META_NG };
        self.filled[tlb].push(i);
        let high = (va >> 55) & 1 == 1;
        if !high {
            self.low[tlb].push(i);
        } else if !global {
            self.ng_high[tlb] = true;
        }
        if high || global {
            self.shared[tlb] = true;
        }
        // A piece of a block (a page, of any granule, is dropped by the
        // pieces of the page a TLBI names).
        if shift as u32 > mmu::PAGE_MAX_SHIFT {
            self.large[tlb][high as usize].push(i);
            self.blocks[tlb][high as usize].add(shift as u32, va);
            self.max_shift[tlb] = self.max_shift[tlb].max(shift);
        }
    }

    fn clear(&mut self, tlb: usize) {
        self.filled[tlb].clear();
        self.low[tlb].clear();
        self.large[tlb][0].clear();
        self.large[tlb][1].clear();
        self.blocks[tlb][0].clear();
        self.blocks[tlb][1].clear();
        self.ng_high[tlb] = false;
        self.shared[tlb] = false;
        self.max_shift[tlb] = 0;
    }
}

/// Which of a TLB's entry lists an invalidation visits.
#[derive(Clone, Copy)]
enum TlbList {
    All,
    Low,
    Large(usize),
}

/// A cache of instruction-fetch translations for the dispatcher's block
/// lookups, emptied (by moving to a new generation) by every TLB
/// invalidation.
struct FetchTlb {
    /// Per EL and entry: (page | 1 for valid, physical page, mapping size
    /// with `FETCH_GLOBAL` for a global mapping, generation).
    entries: Box<[[FetchEntry; 256]; 2]>,
    /// Per EL and half of the address space (by VA bit 55): the generation
    /// its valid entries carry, so a context switch drops only the lower
    /// half's and keeps the kernel's.
    gens: [[u32; 2]; 2],
    /// Per EL and half: some entry since the last generation came from a
    /// mapping larger than 4 KiB, which entries of other pages share (a TLBI
    /// of one address then drops the whole half).
    large: [[bool; 2]; 2],
}

type FetchEntry = (u64, u64, u32, u32);

const FETCH_GLOBAL: u32 = 1 << 8;

/// The EL0 jump-cache key of context number `ctx`: the number in the top 16
/// bits, which alone make every (PC, context) pair's tag unique (see
/// `CONTEXTS`), and a spread of it in bits 2..17, which index the cache
/// (with `CRATE_JIT_JC_SPREAD=0` in bits 18..33, which the lookup's index
/// folds onto bits 2..17). So two processes running the same code at the same
/// addresses (a parent and its forked child) use different entries rather
/// than each evicting the other's at every switch. Bits 0..1 stay clear: a
/// key is never `translate::NEVER_KEY`.
fn el0_jc_key(ctx: u16) -> u64 {
    let spread = (ctx as u64).wrapping_mul(0x9e37) & 0xffff;
    let at = if crate::state::el0_spread() { 2 } else { 18 };
    (ctx as u64) << 48 | spread << at
}

/// How many context numbers there are. The number goes in an EL0 jump-cache
/// tag's top 16 bits, which a PC's own are all zeros or all ones; two numbers
/// below 0x8000 never differ by all ones, so no two (PC, context) pairs make
/// the same tag. Below 0x4000, so that the bit a kick spoils the key with
/// (`state::KICK_KEY`) is in none, and no spoiled key matches any tag.
const CONTEXTS: u16 = 0x4000;

/// The most pages with code `JcBook::pages` lists per EL before the jump
/// cache is flushed with the keys in it, which empties the list.
const JC_PAGES: usize = 1 << 16;

impl FetchTlb {
    fn new() -> Self {
        FetchTlb {
            entries: Box::new([[(0, 0, 0, 0); 256]; 2]),
            gens: [[1; 2]; 2],
            large: [[false; 2]; 2],
        }
    }

    /// The physical address `va` fetches from, the log2 size of its mapping,
    /// and whether the mapping is global.
    fn lookup(&self, el: u32, va: u64) -> Option<(u64, u32, bool)> {
        let el = el.min(1) as usize;
        let e = &self.entries[el][((va >> 12) & 255) as usize];
        let generation = self.gens[el][(va >> 55 & 1) as usize];
        (e.0 == (va >> 12 << 1 | 1) && e.3 == generation).then_some((
            e.1 | (va & 0xfff),
            e.2 & !FETCH_GLOBAL,
            e.2 & FETCH_GLOBAL != 0,
        ))
    }

    fn insert(&mut self, el: u32, va: u64, t: &mmu::Translation) {
        let el = el.min(1) as usize;
        let half = (va >> 55 & 1) as usize;
        let size = t.size_shift | if t.global { FETCH_GLOBAL } else { 0 };
        if t.size_shift > 12 {
            self.large[el][half] = true;
        }
        self.entries[el][((va >> 12) & 255) as usize] =
            (va >> 12 << 1 | 1, t.pa & !0xfff, size, self.gens[el][half]);
    }

    /// Drops the entries of one EL's half of the address space.
    fn drop_half(&mut self, el: usize, half: usize) {
        self.large[el][half] = false;
        self.gens[el][half] = self.gens[el][half].wrapping_add(1);
        if self.gens[el][half] == 0 {
            // Wrapped: forget every entry of the EL for real.
            self.entries[el].fill((0, 0, 0, 0));
            self.gens[el][half] = 1;
        }
    }

    fn clear(&mut self) {
        for el in 0..2 {
            for half in 0..2 {
                self.drop_half(el, half);
            }
        }
    }

    /// Drops the lower half's entries (a change of address space).
    fn clear_low(&mut self) {
        self.drop_half(0, 0);
        self.drop_half(1, 0);
    }

    /// Drops what may translate `va` (a TLBI of it): its page's entry, or
    /// the whole half where a larger mapping may cover it.
    fn forget(&mut self, va: u64) {
        let half = (va >> 55 & 1) as usize;
        for el in 0..2 {
            if self.large[el][half] {
                self.drop_half(el, half);
            } else {
                let e = &mut self.entries[el][((va >> 12) & 255) as usize];
                if e.0 == (va >> 12 << 1 | 1) {
                    e.0 = 0;
                }
            }
        }
    }
}

/// The jump caches' bookkeeping: what was filled, and which guest pages of
/// code are in them, so a TLB invalidation of an address with no code in the
/// cache leaves it alone.
struct JcBook {
    filled: [Filled; 2],
    /// Per EL, the guest virtual pages (4 KiB; every piece of a larger page)
    /// with code in the cache or with a guarded chain into them.
    pages: [FastMap<u64, PageCode>; 2],
    /// Per EL, the virtual pages of `pages` through which the code of each
    /// physical page was entered (some may be gone from `pages` since).
    vas: [FastMap<u64, Vec<u64>>; 2],
    /// The EL1 cache holds code from the lower half of the address space
    /// (TTBR0), which a change of TTBR0 makes stale.
    el1_low: bool,
    /// The EL0 cache holds code from a global mapping or from the upper half
    /// of the address space, which a TLBI for any address space reaches.
    el0_shared: bool,
    /// The blocks (mapping size, VA >> size) larger than a page that cached
    /// code came from, so a TLBI inside one drops the cache; `None` once too
    /// many to track, when any TLBI does.
    large: [Option<Vec<(u32, u64)>>; 2],
    /// The miss target empty entries point at, for the cache in use.
    miss: [u64; 2],
    /// The code cache's epoch the entries are from. Once it has moved on, the
    /// code they point at is gone and its space holds other code.
    epoch: u64,
    /// EL0 entries are tagged with a context number for the address space
    /// (ASID and TTBR0) they were filled in, so a context switch keeps them;
    /// retiring a context's number drops them all at once.
    contexts: HashMap<(u16, u64), u16, BuildHasherDefault<FastHasher>>,
    next_context: u16,
    /// The EL1 cache's generation (see `CpuState::jc_key`).
    generation: u16,
    /// Context numbers or generations are about to be reused: every guarded
    /// chain's key must be forgotten before translated code runs again.
    forget_chains: bool,
}

/// What `JcBook` keeps about one virtual page with code.
#[derive(Default)]
struct PageCode {
    /// Every jump-cache entry filled for a PC in the page (it may hold
    /// another page's since, or be empty).
    idx: Vec<u16>,
    /// The physical pages it was mapped to when they were filled: where the
    /// guarded chains into the page lead.
    pas: Vec<u64>,
}

impl PageCode {
    fn push(&mut self, i: usize) {
        let i = i as u16;
        if self.idx.last() == Some(&i) {
            return;
        }
        if self.idx.len() == self.idx.capacity() && self.idx.len() >= 64 {
            // Entries that evict each other are filled over and over.
            self.idx.sort_unstable();
            self.idx.dedup();
        }
        self.idx.push(i);
    }
}

/// Dropping code, or a translation of a page with code, takes the
/// jump-cache entries and chains that lead there with it, and no others.
/// `CRATE_JIT_EXACT_DROP=0`: the whole jump cache, and for a TLBI every
/// entry and chain of the address space.
fn exact_drop() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CRATE_JIT_EXACT_DROP").map_or(true, |v| v != "0"))
}

fn fm_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CRATE_JIT_FASTMEM_CHECK").is_ok_and(|v| v == "1"))
}

/// Debug switches read once from the environment.
#[derive(Clone, Default)]
struct Trace {
    /// `CRATE_TRACE_PC=1`: log every block the dispatcher enters.
    pc: bool,
    /// `CRATE_TRAP_PC=0x...`: dump registers when a block starts there.
    trap_pc: Option<u64>,
    /// `CRATE_TRAP_MEM=1`: log every data abort.
    mem: bool,
    /// `CRATE_TRACE_IRQ=1`: log interrupts taken and timer lines driven.
    irq: bool,
    /// `CRATE_JIT_STATS=1`: count exits and slow-path calls, printed when
    /// the CPU stops.
    stats: bool,
}

/// Counters `CRATE_JIT_STATS=1` keeps.
#[derive(Default, Debug)]
pub(crate) struct Counters {
    pub branch: u64,
    pub sysreg: u64,
    pub system_word: u64,
    pub call: u64,
    pub exception: u64,
    pub eret: u64,
    pub irq: u64,
    pub wfi: u64,
    pub wfe: u64,
    pub slow_mem: u64,
    pub translated: u64,
    /// Time spent translating, in microseconds.
    pub translate_us: u64,
    pub remote: u64,
    pub jc_flushes: u64,
    pub jc_misses: u64,
    pub jc_lookups: u64,
    pub jc_flush_reason: [u64; 6],
    pub chain_exits: u64,
    /// Guarded chains to another page patched (or given a new key).
    pub guarded_chains: u64,
    pub slow_device: u64,
    pub slow_cross: u64,
    pub slow_fault: u64,
    /// Timer and GIC register accesses made through a call from the block
    /// instead of an exit, and how many of them then asked for an exit (an
    /// interrupt to take).
    pub sysreg_calls: u64,
    pub sysreg_call_exits: u64,
    /// Data aborts taken in the memory slow path, without an exit.
    pub fast_abort: u64,
    /// TLBIs done through a call from translated code.
    pub tlbi_calls: u64,
    /// IC IVAUs found to need nothing by a call from translated code.
    pub ic_calls: u64,
    /// Jump-cache misses resolved by a call from the lookup, without an exit.
    pub jc_calls: u64,
    /// Exits by system register (system words by their op0..op2 fields).
    pub sysregs: std::collections::BTreeMap<u16, u64>,
}

impl Trace {
    fn from_env() -> Self {
        Trace {
            pc: std::env::var_os("CRATE_TRACE_PC").is_some(),
            trap_pc: std::env::var("CRATE_TRAP_PC")
                .ok()
                .and_then(|t| u64::from_str_radix(t.trim_start_matches("0x"), 16).ok()),
            mem: std::env::var_os("CRATE_TRAP_MEM").is_some(),
            irq: std::env::var_os("CRATE_TRACE_IRQ").is_some(),
            stats: std::env::var_os("CRATE_JIT_STATS").is_some(),
        }
    }
}

/// A guest CPU the dispatcher drives.
pub struct Cpu {
    pub state: Box<CpuState>,
    pub mem: Arc<GuestMemory>,
    /// The board, for routing MMIO and reaching the interrupt controller,
    /// PSCI and the run state. Null for the bare EL0 test runner. Valid for a
    /// `dispatch` call's whole run.
    board: *const Board,
    /// The machine's CPUs, for kicks and broadcasts. Null when standalone.
    smp: *const Smp,
    /// The code cache the dispatcher runs this CPU's blocks from, while
    /// translated code runs (for `jc_lookup`); null outside `dispatch`.
    cache_ptr: *mut CodeCache,
    /// Which CPU this is (its index into the board), for the GIC and PSCI.
    cpu: usize,
    /// Its MPIDR_EL1.
    mpidr: u64,
    /// The ASID of the address space it runs, with the MMU on: the only one
    /// whose translations the EL0 TLBs hold.
    asid: Option<u16>,
    pub(crate) tlbs: TlbBook,
    /// The page-table walks' cache, emptied with the software TLBs.
    pub(crate) walk: mmu::WalkCache,
    pub(crate) counters: Counters,
    fetch: FetchTlb,
    jc: JcBook,
    /// The PPI levels the timers last drove, and their conditions then.
    vtimer_line: bool,
    ptimer_line: bool,
    timer_fired: [bool; 2],
    /// The deadline last given the alarm, if any was: while the next one is
    /// the same, the alarm's lock is not taken again. (The alarm drops a
    /// deadline only once the counter has passed it, after which no timer
    /// that has not fired can have it, so the note never hides a change.)
    alarm_deadline: Option<Option<u64>>,
    /// An interrupt was pending but masked when last looked at.
    masked_pending: bool,
    /// When that was found: PSTATE's I and F bits, and the interrupt
    /// controller's wake count. Until either changes, nothing new can be
    /// taken, so the dispatcher does not ask the controller again.
    masked_at: Option<(u64, u32)>,
    /// The last SIGUSR1 (`DUMP`) this CPU reported for.
    dumped: u64,
    trace: Trace,
    /// Fastmem windows (`CRATE_JIT_FASTMEM=1`, see `fastmem`).
    pub(crate) fm: Option<Box<crate::fastmem::Fastmem>>,
    /// EL0 fastmem blocks (guest physical address) the fault handler found
    /// faulting their way to the slow path, to demote (translate with the
    /// software TLB) at the next dispatcher visit; and the weighted
    /// redirects so far per block (`fastmem::demote_after`).
    fm_demote: Vec<u64>,
    fm_redirects: HashMap<u64, u32, BuildHasherDefault<FastHasher>>,
    /// Redirects per (block, guest 16 KiB page), to tell a block that keeps
    /// faulting on the same page from one paging new memory in.
    fm_page_redirects: HashMap<(u64, u64), u32>,
    /// The last TLB operations applied, numbered (`fm_check`).
    tlb_log: std::collections::VecDeque<(u64, Remote)>,
    tlb_log_n: u64,
}

/// A block's redirects on one guest page that count as one repeat
/// (`Cpu::fastmem_fault`).
const REPEAT_PAGE: u32 = 8;

// SAFETY: a Cpu is driven by one thread at a time; the board and machine it
// points at are shared, thread-safe, and outlive its run.
unsafe impl Send for Cpu {}

impl Cpu {
    pub fn new(mem: Arc<GuestMemory>) -> Box<Self> {
        let fm = crate::fastmem::Fastmem::new(&mem);
        let mut cpu = Box::new(Cpu {
            state: CpuState::new(),
            mem,
            board: std::ptr::null(),
            smp: std::ptr::null(),
            cache_ptr: std::ptr::null_mut(),
            cpu: 0,
            mpidr: 0x8000_0000,
            asid: None,
            tlbs: TlbBook::new(),
            walk: mmu::WalkCache::default(),
            counters: Counters::default(),
            fetch: FetchTlb::new(),
            jc: JcBook {
                filled: [Filled::new(), Filled::new()],
                pages: Default::default(),
                vas: Default::default(),
                el1_low: false,
                el0_shared: false,
                large: [Some(Vec::new()), Some(Vec::new())],
                miss: [0; 2],
                epoch: 0,
                contexts: HashMap::default(),
                next_context: 1,
                generation: 0,
                forget_chains: false,
            },
            vtimer_line: false,
            ptimer_line: false,
            timer_fired: [false; 2],
            alarm_deadline: None,
            masked_pending: false,
            masked_at: None,
            dumped: 0,
            trace: Trace::from_env(),
            fm,
            fm_demote: Vec::new(),
            fm_redirects: HashMap::default(),
            fm_page_redirects: HashMap::new(),
            tlb_log: Default::default(),
            tlb_log_n: 0,
        });
        if let Some(fm) = cpu.fm.as_deref_mut() {
            cpu.state.fm_base = fm.switch(None);
        } else if let Some(dead) = crate::fastmem::dead_window() {
            // Fastmem code never runs here, but if it did its accesses must
            // land in a window that is never mapped.
            cpu.state.fm_base = dead;
        }
        cpu.state.epilogue = epilogue_addr();
        let ptr: *mut Cpu = &mut *cpu;
        cpu.state.cpu_ptr = ptr as u64;
        let sp: *mut CpuState = &mut *cpu.state;
        cpu.state.self_ptr = sp as u64;
        cpu
    }

    pub(crate) fn board_opt(&self) -> Option<&Board> {
        // SAFETY: as for `board`; null outside a machine.
        unsafe { self.board.as_ref() }
    }

    fn smp(&self) -> Option<&Smp> {
        // SAFETY: set for the machine's whole run, or null.
        unsafe { self.smp.as_ref() }
    }

    pub fn el(&self) -> u32 {
        ((self.state.pstate >> 2) & 3) as u32
    }

    /// Points the jump caches' empty entries at `cache`'s miss path, emptying
    /// them, if they do not already.
    fn bind_cache(&mut self, cache: &CodeCache) {
        let miss = cache.stubs().jc_miss;
        if self.jc.miss != miss {
            self.jc.miss = miss;
            self.jc.epoch = cache.epoch();
            for (el, jc) in self.state.jc.iter_mut().enumerate() {
                jc.entries.fill(JcEntry {
                    tag: 0,
                    host: miss[el],
                });
                self.jc.filled[el].clear();
                self.jc.pages[el].clear();
                self.jc.vas[el].clear();
                self.jc.large[el] = Some(Vec::new());
            }
            self.jc.el1_low = false;
        }
    }

    /// Runs the guest until a block returns something the translator cannot
    /// handle on its own (a call, an exception, a system register, or an
    /// unknown instruction). Branches and waits are followed here. This is
    /// the bare runner the EL0 tests use, with no board.
    pub fn run(&mut self, cache: &mut CodeCache) -> Stop {
        self.bind_cache(cache);
        // With no board, exceptions and TLB maintenance come back here, as
        // `Stop`s and exits: nothing is taken in translated code.
        self.state.exc_slow = self.board.is_null() as u32;
        let mut chain: Option<(u64, u64)> = None;
        loop {
            let (target, cacheable) = self.next_block(cache, chain.take());
            self.state.dispatch_target = target;
            self.state.page_va = self.state.pc & !0xfff;
            self.state.chain_site = 0;
            let epoch = cache.epoch();
            match cache.entering() {
                Ok(Some(table)) => self.state.guard_table = table,
                Ok(None) => {}
                Err(crate::cache::Emptied) => {
                    self.code_dropped();
                    continue;
                }
            }
            // A fastmem fault finds its slow path through `cache_ptr`.
            if self.fm.is_some() {
                self.cache_ptr = &mut *cache;
                if !crate::fastmem::set_current(self) {
                    self.fastmem_unavailable();
                }
            }
            // SAFETY: the state is a stable heap box; the enter trampoline runs
            // the block at `target` and returns the exit code.
            self.state.settle_kick();
            let code = unsafe { crate_jit_enter(&mut *self.state) } as u32;
            if self.fm.is_some() {
                crate::fastmem::set_current(std::ptr::null_mut());
                self.cache_ptr = std::ptr::null_mut();
            }
            let missed = self.take_pending_chain(cache, epoch);
            match Exit::from_u32(code) {
                Some(Exit::Branch) | Some(Exit::WaitForInterrupt) | Some(Exit::WaitForEvent) => {
                    self.state.pc = self.state.next_pc;
                    let site = match self.state.chain_site {
                        0 => missed,
                        site => Some(site),
                    };
                    if let (Some(site), true) = (site, cacheable) {
                        chain = Some((site, epoch));
                    }
                }
                Some(Exit::Call) => {
                    let syn = self.state.exception_syndrome;
                    let imm = (syn & 0xffff) as u32;
                    return match (syn >> 16) & 0xff {
                        0 => Stop::Svc(imm),
                        1 => Stop::Hvc(imm),
                        2 => Stop::Smc(imm),
                        _ => Stop::Brk(imm),
                    };
                }
                Some(Exit::Undefined) => {
                    return Stop::Undefined(self.state.exception_syndrome as u32);
                }
                Some(Exit::Sysreg) => {
                    if !self.el0_sysreg() {
                        return Stop::Sysreg;
                    }
                }
                Some(Exit::Exception) => return Stop::Exception,
                None => return Stop::Unknown(code),
            }
        }
    }

    /// The bare runner's system registers: the ones an EL0 program uses with
    /// the fast paths off (NZCV, FPCR, FPSR, TPIDR_EL0). Returns false for
    /// anything else.
    fn el0_sysreg(&mut self) -> bool {
        let reg = self.state.sysreg as u16;
        let rt = self.state.sysreg_rt as usize;
        let read = self.state.sysreg_read != 0;
        let value = if rt == 31 { 0 } else { self.state.x[rt] };
        let got = match reg {
            r if r == sr::NZCV.0 => {
                if !read {
                    self.state.nzcv = value & 0xf000_0000;
                }
                self.state.nzcv
            }
            r if r == sr::FPCR.0 => {
                if !read {
                    set_fpcr(value);
                }
                fpcr()
            }
            r if r == sr::FPSR.0 => {
                if !read {
                    set_fpsr(value);
                }
                fpsr()
            }
            r if r == sr::TPIDR_EL0.0 => {
                if !read {
                    self.state.banked.tpidr_el0 = value;
                }
                self.state.banked.tpidr_el0
            }
            _ => return false,
        };
        if read && rt != 31 {
            self.state.x[rt] = got;
        }
        self.state.pc = self.state.next_pc;
        true
    }

    /// The host entry of the block for the current PC, translating it if
    /// needed, and whether it is a normal (cached) block. A pending chain from
    /// the previous block's exit is patched to it. Everything the code cache
    /// wrote meanwhile is then made visible to instruction fetch, at once,
    /// for the translated code to run next.
    fn next_block(&mut self, cache: &mut CodeCache, chain: Option<(u64, u64)>) -> (u64, bool) {
        let chain = if self.fm_demote.is_empty() {
            chain
        } else {
            self.fm_take_demotions(cache);
            None
        };
        let next = self.find_block(cache, chain);
        self.forget_chains(cache);
        cache.sync();
        next
    }

    fn find_block(&mut self, cache: &mut CodeCache, chain: Option<(u64, u64)>) -> (u64, bool) {
        let pc = self.state.pc;
        let el = self.el();
        let debug = self.debug_active();
        let mut ctx = Ctx {
            el,
            fast: cache.fast,
            debug,
            stubs: *cache.stubs(),
            mpidr: self.mpidr,
            guard_slots: None,
            fastmem: false,
        };
        let (pa, size_shift, global) = match self.fetch.lookup(el, pc) {
            Some(hit) => hit,
            None => match mmu::translate_cached(
                &self.mem,
                &self.state.mmu,
                el,
                pc,
                Access::Execute,
                &mut self.walk,
            ) {
                Ok(t) => {
                    self.fetch.insert(el, pc, &t);
                    (t.pa, t.size_shift, t.global)
                }
                Err(f) => return self.fetch_fault(cache, pc, f.fsc, ctx),
            },
        };
        ctx.fastmem = self.fm_code(el, pa);
        if el == 0 {
            if let Some(fm) = self.fm.as_deref_mut() {
                fm.note_miss();
            }
        }
        // Fastmem translations are blocks of their own (mode bit 3): address
        // spaces not promoted to fastmem keep running the others, and so do
        // promoted ones in code that is not hot (`Fastmem::hot`).
        let key = BlockKey {
            pa,
            mode: el | (debug as u32) << 2 | (ctx.fastmem as u32) << 3,
        };
        let entry = match cache.lookup(&key) {
            Some(e) => e,
            None => {
                let page = pa & !0xfff;
                let off = (pc & 0xfff) as usize;
                let Ok(host) = self.mem.host_range(page, 0x1000) else {
                    // The fetch translated but missed RAM: an external abort.
                    return self.fetch_fault(cache, pc, 0x10, ctx);
                };
                // Tell the other CPUs before reading the code, so one that
                // rewrites it and does not see this sends the invalidation.
                if let Some(smp) = self.smp() {
                    smp.note_code(page);
                }
                // And note how fresh the shared code of the page is.
                cache.reading_code(page);
                let n = ((0x1000 - off) / 4).min(512);
                let mut words = [0u32; 512];
                // SAFETY: inside the page host_range checked; guest code may be
                // written concurrently by another CPU, which is the guest's
                // problem (it must invalidate after writing code).
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        host.add(off).cast::<u32>(),
                        words.as_mut_ptr(),
                        n,
                    );
                }
                self.counters.translated += 1;
                let started = self.trace.stats.then(std::time::Instant::now);
                let e = cache.translate(key, pc, &words[..n], ctx);
                if let Some(t) = started {
                    self.counters.translate_us += t.elapsed().as_micros() as u64;
                }
                self.forget_emptied_cache(cache);
                e
            }
        };
        let el_i = el.min(1) as usize;
        let cached = cache.fast && !debug && pc & 3 == 0;
        match chain {
            // A chain within a page is everyone's (unguarded): it never
            // leads from a block of one kind into one of the other, or an
            // address space not promoted would run fastmem code (correct,
            // but every access a fault) and a promoted one would stay on
            // the software TLB.
            Some((site, _)) if site & 1 == 0 && cache.is_fm_code(site) != ctx.fastmem => {}
            Some((site, epoch)) if site & 1 == 0 => cache.chain(site, epoch, entry),
            // A guarded chain, for the key of the jump-cache entry made next.
            Some((site, epoch)) if cached => {
                self.counters.guarded_chains += 1;
                cache.chain_guarded(site & !1, epoch, entry, pc ^ self.state.jc_key_of(el_i));
            }
            _ => {}
        }
        if cached {
            self.jc_remember(el_i, pc, pa, entry, size_shift, global);
        }
        (entry, true)
    }

    /// Puts the block at host `entry` for guest `pc` (at physical `pa`,
    /// fetched through a mapping of `size_shift`, global or not) in the jump
    /// cache of `el_i`, with what a TLBI that reaches it, or an invalidation
    /// of its code, must know.
    fn jc_remember(
        &mut self,
        el_i: usize,
        pc: u64,
        pa: u64,
        entry: u64,
        size_shift: u32,
        global: bool,
    ) {
        {
            let tag = if el_i == 0 {
                pc ^ self.state.el0_key()
            } else {
                pc
            };
            let i = JcEntry::index_el(el_i, tag);
            self.state.jc[el_i].entries[i] = JcEntry { tag, host: entry };
            self.jc.filled[el_i].push(i);
            let page = self.jc.pages[el_i].entry(pc >> 12).or_default();
            page.push(i);
            let noted = page.pas.contains(&(pa >> 12));
            if !noted {
                page.pas.push(pa >> 12);
                let pages = &self.jc.pages[el_i];
                let vas = self.jc.vas[el_i].entry(pa >> 12).or_default();
                if vas.len() == vas.capacity() && vas.len() >= 16 {
                    vas.retain(|va| pages.get(va).is_some_and(|p| p.pas.contains(&(pa >> 12))));
                    vas.sort_unstable();
                    vas.dedup();
                }
                vas.push(pc >> 12);
            }
            if noted && size_shift <= mmu::PAGE_MAX_SHIFT {
                // Its pieces are listed with it.
            } else if size_shift > 12 && size_shift <= mmu::PAGE_MAX_SHIFT {
                // A page of a 16 or 64 KiB granule: a TLBI of any of its
                // pieces reaches the code.
                let first = pc >> size_shift << size_shift >> 12;
                for piece in first..first + (1 << (size_shift - 12)) {
                    self.jc.pages[el_i].entry(piece).or_default();
                }
            } else if size_shift > 12 {
                let region = (size_shift.min(63), pc >> size_shift.min(63));
                if let Some(list) = &mut self.jc.large[el_i] {
                    if !list.contains(&region) {
                        if list.len() >= 32 {
                            self.jc.large[el_i] = None;
                        } else {
                            list.push(region);
                        }
                    }
                }
            }
            if el_i == 1 && pc >> 55 == 0 {
                self.jc.el1_low = true;
            }
            if el_i == 0 && (global || pc >> 55 != 0) {
                self.jc.el0_shared = true;
            }
        }
    }

    /// A jump-cache miss in translated code (the lookup stub calls this with
    /// the target in `next_pc`): the block the dispatcher would run next, if
    /// it is already translated and nothing else needs the dispatcher, put
    /// in the jump cache as the dispatcher would, so the stub jumps to it
    /// instead of leaving. Returns its entry, or 0 to leave as before (a
    /// block to translate, a fetch fault, debug, a misaligned PC, outside
    /// `dispatch`). A guarded chain's lookup (hit or miss) comes here too,
    /// and the chain is patched at once, as the dispatcher would after the
    /// run: in a long run of translated code a later lookup would overwrite
    /// the record and the chain would stay unpatched.
    pub(crate) fn jc_lookup(&mut self, chain_hit: bool) -> u64 {
        let pc = self.state.next_pc;
        if self.cache_ptr.is_null()
            || self.state.exc_slow != 0
            || pc & 3 != 0
            || self.trace.pc
            || self.trace.trap_pc.is_some()
            || !crate::translate::fast_exceptions()
        {
            return 0;
        }
        // SAFETY: set by `dispatch` around the run of translated code that
        // called this; the dispatcher does not use the cache meanwhile.
        let cache = unsafe { &mut *self.cache_ptr };
        if !cache.fast {
            return 0;
        }
        let epoch = cache.epoch();
        if chain_hit {
            // A guarded chain's lookup hit (in this CPU's own code): patch
            // the chain now, as the dispatcher would after the run (a later
            // lookup would overwrite the record), and go where it found.
            if self.state.pending_site == 0 || self.state.pending_host == 0 {
                return 0;
            }
            let entry = self.state.pending_host;
            self.take_pending_chain(cache, epoch);
            cache.sync();
            self.counters.jc_calls += 1;
            return entry;
        }
        let el = self.el();
        let (pa, size_shift, global) = match self.fetch.lookup(el, pc) {
            Some(hit) => hit,
            None => match mmu::translate_cached(
                &self.mem,
                &self.state.mmu,
                el,
                pc,
                Access::Execute,
                &mut self.walk,
            ) {
                Ok(t) => {
                    self.fetch.insert(el, pc, &t);
                    (t.pa, t.size_shift, t.global)
                }
                Err(_) => return 0,
            },
        };
        let fastmem = self.fm_code(el, pa);
        if el == 0 {
            if let Some(fm) = self.fm.as_deref_mut() {
                fm.note_miss();
            }
        }
        let mode = el | (fastmem as u32) << 3;
        let Some(entry) = cache.lookup(&BlockKey { pa, mode }) else {
            return 0;
        };
        let el_i = el.min(1) as usize;
        self.jc_remember(el_i, pc, pa, entry, size_shift, global);
        // A record with an entry is an earlier chain's hit (in shared code,
        // or another region's block), left for the dispatcher; one without
        // is this lookup's own, a chain's miss.
        let site = self.state.pending_site;
        if site != 0 && self.state.pending_host == 0 {
            self.state.pending_site = 0;
            // A guarded chain's lookup missed: patch it to what was found,
            // with its guard's key (as `find_block` does).
            let key = pc ^ self.state.jc_key_of(el_i);
            self.counters.guarded_chains += 1;
            cache.chain_guarded(site, epoch, entry, key);
            cache.sync();
        }
        self.counters.jc_calls += 1;
        entry
    }

    /// Forgets every guarded chain's key if the numbers in them are about to
    /// be reused: before any translated code runs again.
    fn forget_chains(&mut self, cache: &mut CodeCache) {
        if self.jc.forget_chains {
            self.jc.forget_chains = false;
            cache.forget_chains();
        }
    }

    /// After a run of translated code: a guarded chain whose guard failed but
    /// whose jump-cache lookup hit is patched to what it found (nothing can
    /// have changed its key since: only the dispatcher does); one whose lookup
    /// missed is returned, marked, to patch once the block it left for is
    /// found.
    fn take_pending_chain(&mut self, cache: &mut CodeCache, epoch: u64) -> Option<u64> {
        let site = std::mem::take(&mut self.state.pending_site);
        if site == 0 {
            return None;
        }
        let host = std::mem::take(&mut self.state.pending_host);
        if host == 0 {
            return Some(site | 1);
        }
        // The lookup's own key: for EL0 code the guard's, for EL1 the PC.
        let key = match self.el() {
            0 => self.state.pending_key,
            _ => self.state.pending_key ^ self.state.jc_key[1],
        };
        self.counters.guarded_chains += 1;
        cache.chain_guarded(site, epoch, host, key);
        None
    }

    // ---------------------------------------------------------------- TLB and jump cache

    /// A fault at host `addr` from translated code at host `pc` (the fastmem
    /// handler, on this CPU's thread while its translated code runs): where
    /// the code resumes -- `pc` again once the page is mapped, or the
    /// access's slow path -- or `None` if the fault is not a fastmem one.
    pub(crate) fn fastmem_fault(&mut self, pc: u64, addr: u64) -> Option<u64> {
        let fm = self.fm.as_deref()?;
        if !fm.owns(addr) {
            return None;
        }
        // SAFETY: set while translated code runs, which is where we are.
        let (slow, code_pa) = unsafe { self.cache_ptr.as_ref() }?.fm_slow_site(pc)?;
        let va = fm.va_of(addr);
        let h = fm.hpage();
        let repeat = fm.last_fault == (pc, addr);
        let debug = self.debug_active();
        use crate::fastmem::Redirect;
        let (mut mapped, mut why) = (false, Redirect::MapFailed);
        if va.is_none() {
            why = if fm.has_window() { Redirect::Outside } else { Redirect::Dead };
        } else if repeat {
            why = Redirect::Repeat;
        } else if debug {
            why = Redirect::Debug;
        }
        if let (Some(va), false, false) = (va, repeat, debug) {
            // SAFETY: `pc` is a word of translated code (found among the
            // cache's fastmem sites).
            let word = unsafe { std::ptr::read(pc as *const u32) };
            let acc = if crate::fastmem::host_insn_writes(word) {
                Access::Write
            } else {
                Access::Read
            };
            (mapped, why) = self.fm_map_host_page4(va, acc);
        }
        // Its neighbours the guest's tables already allow, while the walk
        // of their table is fresh: `around` 4 KiB pieces, whole host pages.
        let n = (crate::fastmem::around() * 4096 / h).max(1);
        if let (true, Some(va)) = (mapped && n > 1, va) {
            let first = va & !(n * h - 1);
            for v in (first..first + n * h).step_by(h as usize) {
                if v == va & !(h - 1) || self.fm.as_deref().unwrap().has(v) {
                    continue;
                }
                if self.fm_map_host_page(v, Access::Read).0 {
                    self.fm.as_deref_mut().unwrap().stats.around_maps += 1;
                }
            }
        }
        let fm = self.fm.as_deref_mut().unwrap();
        fm.stats.faults += 1;
        if mapped {
            fm.stats.fault_maps += 1;
            fm.last_fault = (pc, addr);
            Some(pc)
        } else {
            fm.stats.redirects += 1;
            fm.stats.why[why as usize] += 1;
            let dva = va.unwrap_or(addr);
            let code_va = (self.state.page_va & !0xfff & ((1 << 48) - 1))
                | (code_pa & 0xfff)
                | (self.asid.unwrap_or(0) as u64) << 48;
            fm.top.note(code_pa, why, dva, code_va);
            if why == Redirect::Unmappable {
                fm.note_unmappable();
            }
            if why == Redirect::NotRam {
                fm.stats.not_ram += 1;
            }
            fm.last_fault = (0, 0);
            // Code that keeps faulting only to be sent to its slow path is
            // demoted (`fastmem::demote_after`): memory that is not RAM at
            // once (weight 16 a fault), and any other reason when the same
            // block keeps faulting on the same guest page (a guard page, a
            // page the guest keeps write-protected, the dead window): every
            // `REPEAT_PAGE` redirects there weigh 16. A block's first faults
            // on new pages (demand paging, a COW) weigh nothing.
            let need = crate::fastmem::demote_after();
            let page_key = (code_pa, dva >> 14);
            let weight = if why == Redirect::NotRam || why == Redirect::Dead {
                16
            } else if why == Redirect::Debug {
                0
            } else {
                if self.fm_page_redirects.len() > 8192 {
                    self.fm_page_redirects.clear();
                }
                let c = self.fm_page_redirects.entry(page_key).or_insert(0);
                *c += 1;
                if *c % REPEAT_PAGE == 0 { 16 } else { 0 }
            };
            if need != 0 && weight != 0 {
                if self.fm_redirects.len() > 4096 {
                    self.fm_redirects.clear();
                }
                let n = self.fm_redirects.entry(code_pa).or_insert(0);
                *n += weight;
                if *n >= need * 16 && !self.fm_demote.contains(&code_pa) {
                    self.fm_demote.push(code_pa);
                    // To the dispatcher soon, which demotes it.
                    self.state.kick();
                }
            }
            Some(slow)
        }
    }

    /// Demotes the blocks `fastmem_fault` collected: each is translated with
    /// the software TLB from now on, and the code of its page is dropped here
    /// and on every CPU (as for the guest's IC IVAU), so its fastmem
    /// translation runs no more; the page's other blocks keep fastmem.
    fn fm_take_demotions(&mut self, cache: &mut CodeCache) {
        for pa in std::mem::take(&mut self.fm_demote) {
            self.fm_redirects.remove(&pa);
            if crate::fastmem::demoted(pa) {
                continue;
            }
            crate::fastmem::demote(pa);
            if let Some(fm) = self.fm.as_deref_mut() {
                fm.stats.demoted += 1;
            }
            self.maintain(Remote::CodePage(pa & !0xfff | DROP_ALL), true, cache);
        }
    }

    /// `fm_map_host_page`, also saying why nothing was mapped.
    fn fm_map_host_page4(&mut self, va: u64, acc: Access) -> (bool, crate::fastmem::Redirect) {
        use crate::fastmem::Redirect;
        let regs = self.state.mmu;
        let Some(fm) = self.fm.as_deref() else {
            return (false, Redirect::Dead);
        };
        let h = fm.hpage();
        match mmu::translate_cached(&self.mem, &regs, 0, va, acc, &mut self.walk) {
            Err(f) => return (false, crate::fastmem::walk_reason(f.fsc)),
            Ok(t) if t.global => return (false, Redirect::Global),
            Ok(t) if t.size_shift >= h.trailing_zeros() && !fm.is_ram(t.pa) => {
                return (false, Redirect::NotRam);
            }
            Ok(_) => {}
        }
        match self.fm_map_host_page(va, acc) {
            (true, _) => (true, Redirect::MapFailed),
            (false, true) => (false, Redirect::Unmappable),
            (false, false) => (false, Redirect::MapFailed),
        }
    }

    /// Maps the host page that holds `va` into the running window if the
    /// guest's tables allow EL0 the access `acc` at `va` and reads of the
    /// rest of the host page: returns (mapped, unmappable), the latter when
    /// the walk allowed the access but the host page cannot be one mapping
    /// (`fastmem::group`: guest pages smaller than a host page that are not
    /// one physically contiguous user run).
    fn fm_map_host_page(&mut self, va: u64, acc: Access) -> (bool, bool) {
        let regs = self.state.mmu;
        let Some(h) = self.fm.as_deref().map(|f| f.hpage()) else {
            return (false, false);
        };
        let Ok(t) = mmu::translate_cached(&self.mem, &regs, 0, va, acc, &mut self.walk) else {
            return (false, false);
        };
        if t.global {
            return (false, false);
        }
        if t.size_shift >= h.trailing_zeros() {
            let fm = self.fm.as_deref_mut().unwrap();
            return (fm.map(va, t.pa, t.writable, t.size_shift), false);
        }
        // Guest pages smaller than the host page: every piece of it.
        let hva = va & !(h - 1);
        let k = (h / 4096) as usize;
        let mut pieces = [None; 16];
        for (i, piece) in pieces.iter_mut().enumerate().take(k) {
            let v = hva + i as u64 * 4096;
            let a = if v == va & !0xfff { acc } else { Access::Read };
            *piece = mmu::translate_cached(&self.mem, &regs, 0, v, a, &mut self.walk)
                .ok()
                .map(|t| (t.pa & !0xfff, t.writable, t.global));
        }
        let write = matches!(acc, Access::Write);
        let fm = self.fm.as_deref_mut().unwrap();
        let ok = fm.map_group(hva, &pieces[..k], write);
        (ok, !ok)
    }

    /// This thread cannot catch this CPU's window faults (no exception
    /// port): the CPU runs without fastmem from now on, before any fastmem
    /// code of it ran (`set_current` is asked before translated code first
    /// runs on a thread). Its base points at the never-mapped dead window
    /// before its own windows go.
    fn fastmem_unavailable(&mut self) {
        if let Some(fm) = self.fm.as_deref() {
            self.state.fm_base = fm.dead_base();
        }
        self.fm = None;
    }

    /// Whether the block for code at physical `pa`, run at `el` now, is the
    /// fastmem translation: EL0 of a promoted address space, in a hot page.
    fn fm_code(&self, el: u32, pa: u64) -> bool {
        el == 0
            && !crate::fastmem::demoted(pa)
            && self
                .fm
                .as_ref()
                .is_some_and(|f| f.va_ok && f.promoted() && f.hot(pa))
    }

    /// At a timer kick: the running address space, if promoted, counts as
    /// running the code page of the PC (EL0). When that page has just become
    /// hot, the ways into its software-TLB blocks this CPU's jump cache and
    /// guarded chains hold go, so the next one finds (or makes) the fastmem
    /// blocks. Chains within the page need nothing: the dispatcher enters
    /// the page's fastmem block next (the kick left translated code), and a
    /// fastmem block chains only to fastmem blocks.
    fn fm_sample(&mut self, cache: &mut CodeCache) {
        if self.el() != 0 || !self.fm.as_ref().is_some_and(|f| f.va_ok && f.promoted()) {
            return;
        }
        let pc = self.state.pc;
        let Some((pa, _, _)) = self.fetch.lookup(0, pc) else {
            return;
        };
        if !self.fm.as_deref_mut().unwrap().sample(pa) {
            return;
        }
        cache.unchain_into(pa);
        let page = pc >> 12;
        let miss = self.jc.miss[0];
        let entries = &mut self.state.jc[0].entries;
        self.jc.filled[0].each(JC_ENTRIES, |i| {
            let tag = entries[i].tag;
            let ctx = (tag >> 48) as u16;
            if tag != 0 && (tag ^ el0_jc_key(ctx)) >> 12 == page {
                entries[i] = JcEntry { tag: 0, host: miss };
            }
        });
    }

    fn log_tlb(&mut self, op: Remote) {
        if fm_check() && !matches!(op, Remote::CodePage(_) | Remote::CodeAll) {
            self.tlb_log_n += 1;
            if self.tlb_log.len() >= 4096 {
                self.tlb_log.pop_front();
            }
            self.tlb_log.push_back((self.tlb_log_n, op));
        }
    }

    /// `CRATE_JIT_FASTMEM_CHECK=1` (a debugging aid): at each timer kick,
    /// every page of the running window must be what the guest's tables say,
    /// unless a TLBI for it is on its way. Reports the ones that are not.
    fn fm_check(&mut self) {
        let Some(fm) = self.fm.as_deref() else { return };
        let regs = self.state.mmu;
        let pages = fm.window_pages();
        let bad = |mem: &GuestMemory, va: u64, pa: u64, wr: bool| {
            let t = mmu::translate(mem, &regs, 0, va, Access::Read);
            match &t {
                Ok(t) if t.pa & !0xfff == pa && (t.writable || !wr) => None,
                Ok(t) => Some(format!("pa {:#x} writable {}", t.pa, t.writable)),
                Err(f) => Some(format!("fault {:#x}", f.fsc)),
            }
        };
        let first: Vec<_> = pages
            .iter()
            .filter(|&&(va, pa, wr)| bad(&self.mem, va, pa, wr).is_some())
            .copied()
            .collect();
        if first.is_empty() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(3));
        if self.smp().is_some_and(|smp| smp.tlb_posted(self.cpu)) {
            return;
        }
        for (va, pa, wr) in first.into_iter().take(4) {
            if let Some(now) = bad(&self.mem, va, pa, wr) {
                let ops: Vec<_> = self
                    .tlb_log
                    .iter()
                    .filter(|(_, op)| match op {
                        Remote::FlushVa(v, _, _) => v & !0x3fff == va & !0x3fff,
                        _ => true,
                    })
                    .collect();
                crate_core::warn!(
                    "fm-check cpu{} asid {:?} va {va:#x}: window has pa {pa:#x} writable {wr}, the tables say {now}; tlb ops ({} so far) {:x?}",
                    self.cpu,
                    self.asid,
                    self.tlb_log_n,
                    &ops[ops.len().saturating_sub(6)..]
                );
            }
        }
    }

    /// Empties the jump cache for `el`.
    fn jc_flush(&mut self, el: usize) {
        self.jc_clear(el);
        self.jc_forget_pages(el);
        // Guarded chains compare keys with these numbers in them, so the
        // ones in use go: every EL0 context's, and the EL1 generation.
        if el == 0 {
            self.jc.contexts.clear();
            self.context_changed();
        } else {
            self.jc.generation += 1;
            if self.jc.generation == CONTEXTS {
                self.jc.generation = 0;
                self.jc.forget_chains = true;
            }
            self.state.jc_key[1] = (self.jc.generation as u64) << 48;
        }
    }

    /// Forgets which pages had code in the jump cache of `el`: only once no
    /// guarded chain's key is good any more either (the numbers in them were
    /// retired, or are about to be forgotten). A TLBI must reach the chains
    /// into its page as it does the jump cache's entries, and these are its
    /// only record of them.
    fn jc_forget_pages(&mut self, el: usize) {
        self.jc.pages[el].clear();
        self.jc.vas[el].clear();
        self.jc.large[el] = Some(Vec::new());
        if el == 1 {
            self.jc.el1_low = false;
        } else {
            self.jc.el0_shared = false;
        }
    }

    /// Translated code was dropped: so are the jump caches' entries, some of
    /// which may lead to it. The guards of chains into it fail by themselves
    /// (the code cache resets their keys), so the keys' numbers stay -- and
    /// so does the record of the pages with code (`JcBook::pages`), which
    /// the chains into other pages still need.
    fn code_dropped(&mut self) {
        self.jc_clear(0);
        self.jc_clear(1);
        self.jc_bound();
    }

    /// Keeps the list of pages with code bounded.
    fn jc_bound(&mut self) {
        for el in 0..2 {
            if self.jc.pages[el].len() > JC_PAGES {
                self.jc_flush(el);
            }
        }
    }

    /// The virtual page of a jump-cache tag, or of a guarded chain's key, of
    /// EL0: the context number is in the top 16 bits, which a PC's own are
    /// all zeros or all ones, and spread over lower ones (`el0_jc_key`).
    fn el0_page_of(tag: u64) -> u64 {
        let top = (tag >> 48) as u16;
        let ctx = if top & 0x8000 != 0 { !top } else { top };
        (tag ^ el0_jc_key(ctx)) >> 12
    }

    /// The code of the physical page `pa >> 12` was dropped: so are the
    /// jump-cache entries of the virtual pages it was entered through, which
    /// `JcBook::vas` lists: all of them, or those into the host code `gone`
    /// (ranges in order). As for `code_dropped`, the guards of chains into
    /// it fail by themselves.
    fn page_code_dropped(&mut self, pa: u64, gone: Option<&[(u64, u64)]>) {
        if !exact_drop() {
            self.code_dropped();
            return;
        }
        for el in 0..2 {
            let Some(vas) = self.jc.vas[el].get(&(pa >> 12)) else {
                continue;
            };
            let miss = self.jc.miss[el];
            let entries = &mut self.state.jc[el].entries;
            for va in vas {
                let Some(page) = self.jc.pages[el].get_mut(va) else {
                    continue; // a TLBI dropped it since
                };
                page.idx.retain(|&i| {
                    let e = &mut entries[i as usize];
                    let of = if el == 0 { Self::el0_page_of(e.tag) } else { e.tag >> 12 };
                    if of != *va {
                        return false; // another page's since
                    }
                    let stays = gone.is_some_and(|gone| {
                        let i = gone.partition_point(|&(start, _)| start <= e.host);
                        i == 0 || e.host >= gone[i - 1].1
                    });
                    if !stays {
                        *e = JcEntry { tag: 0, host: miss };
                    }
                    stays
                });
            }
        }
        self.jc_bound();
    }

    /// A TLBI of the EL0 page whose 4 KiB pieces are `pieces`, some of which
    /// may have code: the jump-cache entries for PCs in them go, and the
    /// guards of the chains into them fail. Whoever is in the page's code
    /// itself is not here: an EL0 TLBI runs at EL1, and a CPU that applies
    /// another's looks its next block up again.
    fn el0_pages_unmapped(&mut self, pieces: std::ops::Range<u64>, cache: &mut CodeCache) {
        let miss = self.jc.miss[0];
        let entries = &mut self.state.jc[0].entries;
        for va in pieces {
            let Some(page) = self.jc.pages[0].remove(&va) else {
                continue;
            };
            for i in page.idx {
                let e = &mut entries[i as usize];
                if Self::el0_page_of(e.tag) == va {
                    *e = JcEntry { tag: 0, host: miss };
                }
            }
            for pa in page.pas {
                cache.unchain_keys(pa, |key| Self::el0_page_of(key) == va);
            }
        }
    }

    /// Empties the jump caches if the code cache was emptied since they were
    /// filled (its region filled up, or every translation was invalidated):
    /// their entries lead into space that new code is written over, mid-block
    /// or into data. Every way of emptying it goes through here before
    /// translated code runs again.
    fn forget_emptied_cache(&mut self, cache: &CodeCache) {
        if self.jc.epoch != cache.epoch() {
            self.jc.epoch = cache.epoch();
            self.code_dropped();
        }
    }

    /// The block that raises the instruction abort for a fetch at `pc` with
    /// status `fsc`. Making it may empty a full cache, as translating does.
    fn fetch_fault(&mut self, cache: &mut CodeCache, pc: u64, fsc: u8, ctx: Ctx) -> (u64, bool) {
        let entry = cache.fetch_fault(pc, fsc, ctx);
        self.forget_emptied_cache(cache);
        (entry, false)
    }

    /// Empties the entries of the jump cache for `el`.
    fn jc_clear(&mut self, el: usize) {
        self.counters.jc_flushes += 1;
        let miss = self.jc.miss[el];
        let entries = &mut self.state.jc[el].entries;
        self.jc.filled[el].each(JC_ENTRIES, |i| {
            entries[i] = JcEntry { tag: 0, host: miss };
        });
        self.jc.filled[el].clear();
    }

    /// Empties software TLB `t` of the entries `drop` picks (given an entry's
    /// tag and its book byte), visiting those `list` holds.
    fn tlb_drop(&mut self, t: usize, list: TlbList, mut drop: impl FnMut(u64, u8) -> bool) {
        let entries = &mut self.state.tlb[t].entries;
        let meta = &self.tlbs.meta[t];
        let filled = match list {
            TlbList::All => &self.tlbs.filled[t],
            TlbList::Low => &self.tlbs.low[t],
            TlbList::Large(half) => &self.tlbs.large[t][half],
        };
        filled.each(TLB_ENTRIES, |i| {
            let e = &mut entries[i];
            if e.tag != TLB_INVALID && drop(e.tag, meta[i]) {
                e.tag = TLB_INVALID;
            }
        });
    }

    fn tlb_empty(&mut self, t: usize) {
        self.tlb_drop(t, TlbList::All, |_, _| true);
        self.tlbs.clear(t);
    }

    /// Drops every translation (TLBI VMALLE1, an MMU or translation-control
    /// change).
    pub(crate) fn flush_all(&mut self) {
        self.counters.jc_flush_reason[0] += 1;
        for t in 0..4 {
            self.tlb_empty(t);
        }
        if let Some(fm) = self.fm.as_deref_mut() {
            fm.invalidate_all();
            fm.forget_contexts();
        }
        self.fetch.clear();
        self.walk.clear();
        self.jc_flush(0);
        self.jc_flush(1);
    }

    /// Drops the data translations of the lower half of the address space (a
    /// change of address space). The EL0 jump cache keeps its entries: they
    /// are tagged with the address space's context number.
    fn flush_low(&mut self) {
        self.counters.jc_flush_reason[1] += 1;
        self.tlb_empty(2);
        self.tlb_empty(3);
        for t in 0..2 {
            self.tlb_drop(t, TlbList::Low, |tag, _| tag >> (55 - 12) & 1 == 0);
            self.tlbs.low[t].clear();
            self.tlbs.large[t][0].clear();
            self.tlbs.blocks[t][0].clear();
        }
        self.fetch.clear_low();
        // The walk cache's lower-half entries are tagged with their table.
        if self.jc.el1_low {
            self.jc_flush(1);
        }
    }

    /// The address space changed (TTBR0, the ASID, TCR or the MMU): publish
    /// its ASID for other CPUs' TLBIs, and tag EL0 jump-cache entries with
    /// its context number from now on.
    fn context_changed(&mut self) {
        let m = &self.state.mmu;
        let ttbr = if m.tcr_el1 & (1 << 22) != 0 {
            m.ttbr1_el1
        } else {
            m.ttbr0_el1
        };
        let width = if m.tcr_el1 & (1 << 36) != 0 {
            0xffff
        } else {
            0xff
        };
        let on = m.sctlr_el1 & 1 != 0;
        let asid = (ttbr >> 48) as u16 & width;
        let key = (asid, m.ttbr0_el1 & 0x0000_ffff_ffff_fffe | !on as u64);
        self.asid = on.then_some(asid);
        if let Some(smp) = self.smp() {
            smp.set_asid(self.cpu, self.asid);
        }
        let ctx = match self.jc.contexts.get(&key) {
            Some(&c) => c,
            None => {
                if self.jc.next_context == CONTEXTS {
                    // Out of numbers: forget every context, and every
                    // chain's key with one in it.
                    self.jc.contexts.clear();
                    self.jc.next_context = 1;
                    self.jc_clear(0);
                    self.jc_forget_pages(0);
                    self.jc.forget_chains = true;
                }
                let c = self.jc.next_context;
                self.jc.next_context += 1;
                self.jc.contexts.insert(key, c);
                c
            }
        };
        self.state.set_el0_key(el0_jc_key(ctx));
        // TLB operations other CPUs posted while this CPU ran another
        // address space (they do not wait for it, nor kick it, then): its
        // jump-cache entries and chains of the one it now runs, and its walk
        // cache, outlived the switch and may be what they invalidate. The
        // dispatcher applies them before more guest code runs (a write of
        // TTBR0 from translated code leaves at the next instruction when an
        // exit is requested). Seen here or waited for by the poster:
        // `Smp::peek_tlb`, after `set_asid`.
        if self.smp().is_some_and(|smp| smp.tlb_posted(self.cpu)) {
            self.state.kick();
        }
        if self.fm.is_some() {
            // TLB maintenance other CPUs posted here while this CPU ran
            // another address space (they wait only for the CPUs running
            // the one they maintain): applied to the windows before one of
            // them serves again. This switch may happen inside translated
            // code (TTBR0 written through a call, then ERET to EL0), with
            // no visit to the dispatcher that applies the queue. The
            // operations stay queued for the TLBs and the rest.
            let page_shift = mmu::ttbr0_page_shift(&self.state.mmu);
            if let (Some(smp), Some(fm)) = (
                // SAFETY: as `smp`; a raw read, as `fm` is borrowed below.
                unsafe { self.smp.as_ref() },
                self.fm.as_deref_mut(),
            ) {
                smp.peek_tlb(self.cpu, |op| match op {
                    None | Some(Remote::FlushAll) => fm.invalidate_all(),
                    Some(Remote::FlushVa(va, asid, _)) => fm.invalidate_va(va, asid, page_shift),
                    Some(Remote::FlushUser(asid)) => fm.invalidate_asid(asid),
                    Some(_) => {}
                });
            }
        }
        if let Some(fm) = self.fm.as_deref_mut() {
            // A window serves EL0 when the MMU is on and the guest's user
            // range fits the window, or is the fast-memory kernel's 36-bit
            // one, which keeps processes below a small mmap window (see
            // `fastmem::guest_va_ok`).
            let t0sz = (self.state.mmu.tcr_el1 & 0x3f) as u32;
            let ps = mmu::ttbr0_page_shift(&self.state.mmu);
            fm.va_ok = crate::fastmem::guest_va_ok(t0sz, on, ps) && fm.pages_ok(ps);
            self.state.fm_base = fm.switch(on.then_some(key));
        }
    }

    /// Retires the context numbers of address space `asid` (every one with
    /// `None`), so their EL0 jump-cache entries never match again.
    fn retire_contexts(&mut self, asid: Option<u16>) {
        match asid {
            Some(a) => {
                self.jc.contexts.retain(|&(ctx_asid, _), _| ctx_asid != a);
                self.context_changed();
            }
            None => self.jc_flush(0),
        }
    }

    /// Drops every non-global translation of address space `asid` (TLBI
    /// ASIDE1): the data TLBs hold only the running address space's, and its
    /// code in the jump cache goes by retiring its context numbers.
    fn flush_user(&mut self, asid: u16) {
        self.counters.jc_flush_reason[2] += 1;
        // The running address space's own (a fork write-protecting the
        // parent, an exit): its window's pages are checked against the
        // tables at once (after the walk cache is emptied, below) rather
        // than all dropped and faulted back one by one.
        let mut revalidate = None;
        if let Some(fm) = self.fm.as_deref_mut() {
            revalidate = (self.asid == Some(asid))
                .then(|| fm.running_pages(asid, 4096))
                .flatten();
            if revalidate.is_some() {
                fm.invalidate_asid_others(asid);
            } else {
                fm.invalidate_asid(asid);
            }
        }
        if self.asid.is_none_or(|running| running == asid) {
            self.tlb_empty(2);
            self.tlb_empty(3);
        }
        for t in 0..2 {
            let list = if self.tlbs.ng_high[t] {
                TlbList::All
            } else {
                TlbList::Low
            };
            self.tlb_drop(t, list, |_, meta| meta & META_NG != 0);
        }
        self.fetch.clear();
        self.walk.clear();
        if revalidate.is_some() {
            let regs = self.state.mmu;
            let (mem, walk) = (&self.mem, &mut self.walk);
            let still = move |va: u64| {
                mmu::translate_cached(mem, &regs, 0, va, Access::Read, walk)
                    .ok()
                    .filter(|t| !t.global)
                    .map(|t| (t.pa & !0xfff, t.writable))
            };
            if let Some(fm) = self.fm.as_deref_mut() {
                fm.revalidate(still);
            }
        }
        self.retire_contexts(Some(asid));
        if self.jc.el1_low {
            self.jc_flush(1);
        }
    }

    /// Drops the translations of `va` (TLBI VAE1 and friends), including every
    /// piece of a block mapping that covers it.
    #[cfg(test)]
    fn flush_va(&mut self, va: u64, asid: Option<u16>) {
        self.flush_va_level(va, asid, false, None);
    }

    /// `flush_va`; with `leaf` (TLBI VALE1, VAALE1) the table descriptors the
    /// walk cache holds stay, as the architecture lets them (those forms need
    /// not reach any level but the last, so the guest uses them only when it
    /// changed a last-level entry). Otherwise the walk cache is emptied.
    /// `cache`: this CPU's, for the chains into the page (without it, every
    /// chain and jump-cache entry of the address space goes instead).
    fn flush_va_level(
        &mut self,
        va: u64,
        asid: Option<u16>,
        leaf: bool,
        mut cache: Option<&mut CodeCache>,
    ) {
        let page = va >> 12;
        let half = ((va >> 55) & 1) as usize;
        // The EL0 TLBs hold the running address space's lower-half
        // translations, and only those unless they hold a global or an
        // upper-half one, which a TLBI for any address space reaches.
        let other = half == 1 || asid.is_some_and(|a| self.asid.is_some_and(|r| r != a));
        // The page the address is in: several entries with a 16 or 64 KiB
        // granule.
        let page_shift = mmu::page_shift_of(&self.state.mmu, va);
        let first = va >> page_shift << page_shift;
        if let Some(fm) = self.fm.as_deref_mut() {
            fm.invalidate_va(va, asid, page_shift);
        }
        for t in 0..4 {
            let el0 = t == tlb_index(0, TlbKind::Load) || t == tlb_index(0, TlbKind::Store);
            if other && el0 && !self.tlbs.shared[t] {
                continue;
            }
            for piece in (first..first + (1 << page_shift)).step_by(1 << TLB_SHIFT) {
                let i = TlbEntry::index(t, piece);
                if self.state.tlb[t].entries[i].tag == piece >> TLB_SHIFT {
                    self.state.tlb[t].entries[i].tag = TLB_INVALID;
                }
            }
            if !self.tlbs.blocks[t][half].may_cover(va) {
                continue; // no piece of a block can hold `va`
            }
            let covers = |tag: u64, meta: u8| {
                let shift = (meta & !META_NG) as u32;
                shift >= 64 || (shift > 12 && (tag << 12) >> shift == va >> shift)
            };
            let max = self.tlbs.max_shift[t] as u32;
            if self.tlbs.large[t][half].overflowed() && max > 12 && max - 12 < TLB_BITS {
                // Too many pieces of blocks to list: look at the entries of
                // the pages of the largest block that could hold `va`.
                let base = va >> max << max;
                let entries = &mut self.state.tlb[t].entries;
                for p in 0..1u64 << (max - 12) {
                    let i = TlbEntry::index(t, base + (p << 12));
                    let e = &mut entries[i];
                    if e.tag != TLB_INVALID && covers(e.tag, self.tlbs.meta[t][i]) {
                        e.tag = TLB_INVALID;
                    }
                }
            } else {
                self.tlb_drop(t, TlbList::Large(half), covers);
            }
        }
        self.fetch.forget(va);
        if !leaf {
            self.walk.clear();
        }
        for el in 0..2 {
            let in_large = match &self.jc.large[el] {
                Some(list) => list.iter().any(|&(shift, base)| va >> shift == base),
                None => true,
            };
            if in_large || self.jc.pages[el].contains_key(&page) {
                self.counters.jc_flush_reason[3] += 1;
                if let (0, 0, false, true, Some(cache)) =
                    (el, half, in_large, exact_drop(), cache.as_deref_mut())
                {
                    // (Entries of other address spaces for the page go too.)
                    let first = first >> 12;
                    self.el0_pages_unmapped(first..first + (1 << (page_shift - 12)), cache);
                } else if el == 0 && half == 0 {
                    // A TLBI for one address space also drops global
                    // translations, which every address space shares.
                    self.retire_contexts(if self.jc.el0_shared { None } else { asid });
                } else {
                    self.jc_flush(el);
                }
            }
        }
    }

    /// Applies an operation another CPU (or, `issuer`, this one) asked for.
    /// The CPU that issues a code invalidation also drops the shared code it
    /// reaches, so every CPU translates the page afresh from then on.
    fn apply(&mut self, op: Remote, cache: &mut CodeCache, issuer: bool) {
        self.log_tlb(op);
        match op {
            Remote::FlushAll => self.flush_all(),
            Remote::FlushVa(va, asid, leaf) => self.flush_va_level(va, asid, leaf, Some(cache)),
            Remote::FlushUser(asid) => self.flush_user(asid),
            Remote::CodePage(pa) => {
                if issuer {
                    if let Some(code) = cache.shared_code() {
                        code.invalidate_page(pa);
                    }
                }
                let dropped = if pa & DROP_ALL != 0 {
                    cache.drop_page_only(pa >> 12)
                } else {
                    let mem = &self.mem;
                    cache.revalidate_page(pa, || {
                        let host = mem.host_range(pa & !0xfff, 0x1000).ok()?;
                        let mut words = Box::new([0u32; 1024]);
                        // SAFETY: the page `host_range` checked; the guest's
                        // other CPUs may be writing it, and then invalidate it
                        // again (as where blocks are translated).
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                host.cast::<u32>(),
                                words.as_mut_ptr(),
                                words.len(),
                            );
                        }
                        Some(words)
                    })
                };
                match dropped {
                    Dropped::Nothing => {}
                    Dropped::Some(gone) => {
                        self.counters.jc_flush_reason[5] += 1;
                        self.page_code_dropped(pa, Some(&gone));
                    }
                    Dropped::All => {
                        self.counters.jc_flush_reason[4] += 1;
                        self.page_code_dropped(pa, None);
                    }
                }
            }
            Remote::CodeAll => {
                if issuer {
                    if let Some(code) = cache.shared_code() {
                        code.invalidate_all();
                    }
                }
                cache.reset();
                self.forget_emptied_cache(cache);
            }
        }
    }

    /// Does `op` here and, for the inner-shareable forms, on every other CPU.
    fn maintain(&mut self, op: Remote, broadcast: bool, cache: &mut CodeCache) {
        self.apply(op, cache, true);
        if broadcast {
            if let Some(smp) = self.smp() {
                if smp.cpus() > 1 {
                    smp.broadcast(self.cpu, op);
                }
            }
        }
    }

    fn apply_remote(&mut self, cache: &mut CodeCache) {
        let ops = match self.smp() {
            Some(smp) => smp.take(self.cpu),
            None => return,
        };
        for op in ops {
            self.counters.remote += 1;
            self.apply(op, cache, false);
        }
    }
}

// ---------------------------------------------------------------- the EL1 machine

use crate_core::cpu::SysReg;
use crate_core::psci::Effect;
use crate_core::run::StopReason;

/// PSTATE bits the translator tracks in `state.pstate`.
const PSTATE_SPSEL: u64 = 1 << 0;
const PSTATE_EL_SHIFT: u64 = 2;
const PSTATE_F: u64 = 1 << 6;
const PSTATE_I: u64 = 1 << 7;
const PSTATE_A: u64 = 1 << 8;
const PSTATE_D: u64 = 1 << 9;
const PSTATE_DAIF: u64 = PSTATE_D | PSTATE_A | PSTATE_I | PSTATE_F;

/// Exception classes (ESR_EL1.EC) the machine raises.
const EC_UNKNOWN: u64 = 0x00;
const EC_SVC64: u64 = 0x15;
const EC_INSN_ABORT_LOWER: u64 = 0x20;
const EC_INSN_ABORT_SAME: u64 = 0x21;
const EC_PC_ALIGNMENT: u64 = 0x22;
const EC_DATA_ABORT_LOWER: u64 = 0x24;
const EC_DATA_ABORT_SAME: u64 = 0x25;
const EC_BRK: u64 = 0x3c;
const EC_BREAKPOINT_LOWER: u64 = 0x30;
const EC_BREAKPOINT_SAME: u64 = 0x31;
const EC_SOFTWARE_STEP_LOWER: u64 = 0x32;
const EC_SOFTWARE_STEP_SAME: u64 = 0x33;
const EC_WATCHPOINT_LOWER: u64 = 0x34;
const EC_WATCHPOINT_SAME: u64 = 0x35;
/// PSTATE.SS, the software-step bit, in `state.pstate`.
const PSTATE_SS: u64 = 1 << 21;
pub(crate) const WATCHPOINT_KIND: u64 = 2;
const DATA_ABORT_KIND: u64 = 1;

/// SCTLR_EL1 at reset: the MMU, caches and alignment checks off (the RES1
/// bits of Armv8.0 set).
const SCTLR_RESET: u64 = 0x30d0_0800;

/// How a CPU's run ended.
enum Flow {
    Stop,
    CpuOff,
}

impl Cpu {
    /// Builds a CPU for `board`, at its reset state (EL1h, MMU off,
    /// interrupts masked).
    fn for_board(board: &Board, smp: &Smp, cpu: usize) -> Box<Self> {
        let mut c = Cpu::new(board.memory.clone());
        c.board = board as *const Board;
        c.smp = smp as *const Smp;
        c.cpu = cpu;
        c.mpidr = board.mpidrs[cpu];
        c.reset(0, [0; 4]);
        c
    }

    /// Puts the CPU in its reset state, starting at `pc` with X0..X3 set.
    fn reset(&mut self, pc: u64, x: [u64; 4]) {
        let s = &mut self.state;
        s.x = [0; 32];
        s.x[..4].copy_from_slice(&x);
        s.sp = 0;
        s.pc = pc;
        s.nzcv = 0;
        s.pstate = (1 << PSTATE_EL_SHIFT) | PSTATE_SPSEL | PSTATE_DAIF; // EL1h, masked
        s.v = [[0; 16]; 32];
        set_fpcr(0);
        set_fpsr(0);
        s.monitor = MONITOR_CLEAR;
        s.banked = Default::default();
        s.mmu = MmuRegs {
            sctlr_el1: SCTLR_RESET,
            ..Default::default()
        };
        s.debug = Default::default();
        self.vtimer_line = false;
        self.ptimer_line = false;
        self.masked_pending = false;
        self.flush_all();
    }

    fn set_el(&mut self, el: u32) {
        self.state.pstate = (self.state.pstate & !(3 << PSTATE_EL_SHIFT)) | ((el as u64) << 2);
    }

    /// Runs this CPU until the machine stops or the CPU turns itself off.
    fn dispatch(&mut self, cache: &mut CodeCache) -> Flow {
        self.bind_cache(cache);
        let board = self.board;
        // SAFETY: the board outlives the run.
        let board = unsafe { &*board };
        let mut chain: Option<(u64, u64)> = None;
        self.service_timer(board);
        loop {
            if board.run.is_stopped() {
                return Flow::Stop;
            }
            // Whatever another thread asked for: remote maintenance, the timer.
            let kicked = self.state.exit_request().swap(0, Ordering::Acquire) != 0;
            if self.state.sync_request().swap(0, Ordering::Acquire) != 0 && !kicked {
                self.apply_remote(cache);
                chain = None;
            }
            if kicked {
                chain = None;
                // An address space that has run long enough gets its window
                // and fastmem code: its jump-cache entries go, so the next
                // lookups find (or make) the fastmem blocks.
                let promoted = self
                    .fm
                    .as_deref_mut()
                    .and_then(|fm| fm.tick(&mut self.state.fm_base));
                if let Some((asid, _)) = promoted {
                    self.retire_contexts(Some(asid));
                }
                if fm_check() {
                    self.fm_check();
                }
                if self.fm.is_some() {
                    self.fm_sample(cache);
                }
                self.apply_remote(cache);
                self.service_timer(board);
                self.dump_if_requested();
            }
            if self.interrupt_may_be_taken() && self.take_pending_interrupt(board) {
                chain = None;
                continue;
            }
            let pc = self.state.pc;
            if self.trace.pc {
                crate_core::debug!("cpu{} block pc={pc:#x} el={}", self.cpu, self.el());
            }
            if self.trace.trap_pc == Some(pc) {
                self.dump_regs();
            }
            if pc & 3 != 0 {
                self.take_exception(EC_PC_ALIGNMENT, 0, Some(pc), pc);
                continue;
            }
            // Self-hosted debug: when a breakpoint, watchpoint or step is armed,
            // take any breakpoint that matches this PC before running, and
            // translate one instruction at a time so a step fires after it.
            let debug = self.debug_active();
            if debug && self.breakpoint_at(pc) {
                self.take_breakpoint(pc);
                continue;
            }
            // Software step: with MDSCR.SS set and debug unmasked, PSTATE.SS=0 is
            // the active-pending state -- take the step exception before this
            // instruction. PSTATE.SS=1 is active-not-pending -- run one
            // instruction, then move to pending.
            let step_on =
                debug && self.state.banked.mdscr_el1 & 1 != 0 && self.state.pstate & PSTATE_D == 0;
            if step_on && self.state.pstate & PSTATE_SS == 0 {
                self.take_step(pc);
                continue;
            }
            let stepping_now = step_on && self.state.pstate & PSTATE_SS != 0;
            self.state.exc_slow = debug as u32;
            let (target, cacheable) = self.next_block(cache, chain.take());
            self.state.dispatch_target = target;
            self.state.page_va = pc & !0xfff;
            self.state.chain_site = 0;
            LAST_PC[self.cpu.min(LAST_PC.len() - 1)].store(pc, Ordering::Relaxed);
            let epoch = cache.epoch();
            let smp = self.smp;
            // SAFETY: set for the whole run.
            let smp = unsafe { &*smp };
            if !smp.enter(self.cpu) {
                self.apply_remote(cache);
                continue;
            }
            match cache.entering() {
                Ok(Some(table)) => self.state.guard_table = table,
                Ok(None) => {}
                Err(crate::cache::Emptied) => {
                    // The shared code was emptied: find the block again.
                    smp.leave(self.cpu);
                    self.code_dropped();
                    chain = None;
                    continue;
                }
            }
            // Translated code may look blocks up in it (`jc_lookup`); the
            // dispatcher does not touch it meanwhile.
            self.cache_ptr = &mut *cache;
            if self.fm.is_some() && !crate::fastmem::set_current(self) {
                self.fastmem_unavailable();
            }
            // SAFETY: the state is a stable heap box for the whole dispatch run.
            self.state.settle_kick();
            let code = unsafe { crate_jit_enter(&mut *self.state) } as u32;
            if self.fm.is_some() {
                crate::fastmem::set_current(std::ptr::null_mut());
            }
            self.cache_ptr = std::ptr::null_mut();
            smp.leave(self.cpu);
            let missed = self.take_pending_chain(cache, epoch);
            // One instruction ran: leave active-pending unless it faulted.
            if stepping_now
                && !matches!(
                    Exit::from_u32(code),
                    Some(Exit::Exception) | Some(Exit::Undefined)
                )
            {
                self.state.pstate &= !PSTATE_SS;
            }
            if self.trace.stats {
                let c = &mut self.counters;
                match Exit::from_u32(code) {
                    Some(Exit::Branch) => {
                        c.branch += 1;
                        if self.state.chain_site != 0 {
                            c.chain_exits += 1;
                        }
                    }
                    Some(Exit::Sysreg) if self.state.sysreg as u16 == SYSTEM_WORD_MARKER => {
                        c.system_word += 1;
                        // By encoding: op0 0 (MSR immediate) or 1 (SYS: TLBI, DC, IC, AT).
                        let word = self.state.exception_syndrome as u32;
                        *c.sysregs.entry((word >> 5) as u16).or_default() += 1;
                    }
                    Some(Exit::Sysreg) => {
                        c.sysreg += 1;
                        *c.sysregs.entry(self.state.sysreg as u16).or_default() += 1;
                    }
                    Some(Exit::Call) => c.call += 1,
                    Some(Exit::Exception) if self.state.exception_syndrome & ERET_MARKER != 0 => {
                        c.eret += 1
                    }
                    Some(Exit::Exception) => c.exception += 1,
                    Some(Exit::WaitForInterrupt) => c.wfi += 1,
                    Some(Exit::WaitForEvent) => c.wfe += 1,
                    _ => {}
                }
            }
            {
                let i = self.cpu.min(LAST_EXIT.len() - 1);
                LAST_EXIT[i].store(code as u64, Ordering::Relaxed);
                match Exit::from_u32(code) {
                    Some(Exit::WaitForInterrupt) => {
                        DUMP_WFI[i].fetch_add(1, Ordering::Relaxed);
                    }
                    Some(Exit::WaitForEvent) => {
                        DUMP_WFE[i].fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {}
                }
            }
            match Exit::from_u32(code) {
                Some(Exit::Branch) => {
                    self.state.pc = self.state.next_pc;
                    let site = match self.state.chain_site {
                        0 => missed,
                        site => Some(site),
                    };
                    if let (Some(site), true) = (site, cacheable) {
                        chain = Some((site, epoch));
                    }
                }
                Some(Exit::WaitForInterrupt) => {
                    self.state.pc = self.state.next_pc;
                    self.wait_for_interrupt(board, cache);
                }
                Some(Exit::WaitForEvent) => {
                    self.state.pc = self.state.next_pc;
                    std::thread::yield_now();
                }
                Some(Exit::Sysreg) => {
                    self.handle_sysreg(board, cache);
                    if self.state.flush_cache != 0 {
                        self.state.flush_cache = 0;
                        cache.reset();
                        self.forget_emptied_cache(cache);
                    }
                }
                Some(Exit::Call) => {
                    if let Some(flow) = self.handle_call(board) {
                        return flow;
                    }
                }
                Some(Exit::Exception) => self.handle_exception_exit(),
                Some(Exit::Undefined) => {
                    let pc = self.state.pc;
                    self.take_exception(EC_UNKNOWN, 0, None, pc);
                }
                None => {
                    board
                        .run
                        .stop(StopReason::Error(format!("unknown exit {code}")));
                    return Flow::Stop;
                }
            }
        }
    }

    fn dump_regs(&self) {
        let x = &self.state.x;
        crate_core::warn!(
            "cpu{} pc={:#x} el={} x0={:#x} x1={:#x} x2={:#x} x3={:#x} x4={:#x} x5={:#x} x30={:#x} sp={:#x} elr={:#x} esr={:#x} far={:#x}",
            self.cpu,
            self.state.pc,
            self.el(),
            x[0],
            x[1],
            x[2],
            x[3],
            x[4],
            x[5],
            x[30],
            self.state.sp,
            self.state.banked.elr_el1,
            self.state.banked.esr_el1,
            self.state.banked.far_el1,
        );
    }

    /// SIGUSR1's report of this CPU: where it is, its interrupt state and
    /// timers, the code it runs and a frame-pointer backtrace of the guest.
    fn dump(&self) {
        let s = &self.state;
        let now = self.guest_counter();
        let b = &s.banked;
        let mut out = format!(
            "crate-dump cpu{} pc={:#x} el={} pstate={:#x} daif={:#x} sp={:#x} sp_el0={:#x} x29={:#x} x30={:#x} \
             x0={:#x} x1={:#x} x2={:#x} x3={:#x} elr={:#x} esr={:#x} spsr={:#x} vbar={:#x} \
             exit_req={} irq_hint={} irq_wakes={} masked_pending={} masked_at={:?} monitor={:#x} \
             cntv_ctl={:#x} cntv_cval={:#x} cntp_ctl={:#x} cntp_cval={:#x} now={:#x} vline={} pline={} last_exit={} wfi={} wfe={}",
            self.cpu,
            s.pc,
            self.el(),
            s.pstate,
            (s.pstate >> 6) & 0xf,
            s.sp,
            b.sp_el0,
            s.x[29],
            s.x[30],
            s.x[0],
            s.x[1],
            s.x[2],
            s.x[3],
            b.elr_el1,
            b.esr_el1,
            b.spsr_el1,
            b.vbar_el1,
            s.exit_request().load(Ordering::Relaxed),
            s.irq_hint().load(Ordering::Relaxed),
            s.irq_wakes().load(Ordering::Relaxed),
            self.masked_pending,
            self.masked_at,
            s.monitor,
            b.cntv_ctl,
            b.cntv_cval,
            b.cntp_ctl,
            b.cntp_cval,
            now,
            self.vtimer_line,
            self.ptimer_line,
            LAST_EXIT[self.cpu.min(LAST_EXIT.len() - 1)].load(Ordering::Relaxed),
            DUMP_WFI[self.cpu.min(DUMP_WFI.len() - 1)].load(Ordering::Relaxed),
            DUMP_WFE[self.cpu.min(DUMP_WFE.len() - 1)].load(Ordering::Relaxed),
        );
        if !self.board.is_null() {
            // SAFETY: the board outlives the run.
            let board = unsafe { &*self.board };
            out += &format!(
                " irq={} fiq={} gic[{}]",
                board.interrupts.irq_pending(self.cpu),
                board.interrupts.fiq_pending(self.cpu),
                board.interrupts.describe(self.cpu)
            );
        }
        // The code at the PC and a frame-pointer walk of the guest stack.
        let el = self.el();
        let regs = s.mmu;
        let read = |va: u64| -> Option<u64> {
            let t = mmu::translate(&self.mem, &regs, el, va, Access::Read).ok()?;
            self.mem.read_u64(t.pa).ok()
        };
        out += " code=";
        for i in 0..8u64 {
            match read(s.pc.wrapping_add(i * 8 - 16)) {
                Some(w) => out += &format!("{:08x} {:08x} ", w as u32, (w >> 32) as u32),
                None => out += "? ",
            }
        }
        out += "bt=";
        let mut fp = s.x[29];
        for _ in 0..24 {
            if fp == 0 || fp & 7 != 0 {
                break;
            }
            let (Some(next), Some(lr)) = (read(fp), read(fp.wrapping_add(8))) else {
                break;
            };
            out += &format!("{lr:#x} ");
            if next <= fp {
                break;
            }
            fp = next;
        }
        crate_core::warn!("{out}");
    }

    /// Reports this CPU once per SIGUSR1.
    fn dump_if_requested(&mut self) {
        let want = DUMP.load(Ordering::Relaxed);
        if want != self.dumped {
            self.dumped = want;
            self.dump();
        }
    }

    /// Stops the machine with an error (no-op without a board).
    pub(crate) fn stop_on_error(&self, message: String) {
        if !self.board.is_null() {
            // SAFETY: the board outlives the run.
            unsafe { &*self.board }.run.stop(StopReason::Error(message));
        }
    }

    // ---- interrupts ----

    /// Takes an IRQ or FIQ that is pending and unmasked. Leaves the hint set
    /// while one is pending but masked, so unmasking looks again.
    fn take_pending_interrupt(&mut self, board: &Board) -> bool {
        let pc = self.state.pc;
        match self.poll_interrupts(board) {
            Some(ExcKind::Irq) => {
                self.counters.irq += 1;
                self.take_exception_kind(ExcKind::Irq, Some(0), None, pc);
                true
            }
            Some(kind) => {
                self.take_exception_kind(kind, Some(0), None, pc);
                true
            }
            None => false,
        }
    }

    /// Asks the controller what is pending: the interrupt to take now (an
    /// unmasked IRQ before an unmasked FIQ), with the hint cleared -- or
    /// `None`, and then the hint stays set only while one is pending but
    /// masked, with the mask and the wake count it was found under.
    fn poll_interrupts(&mut self, board: &Board) -> Option<ExcKind> {
        self.state.irq_hint().store(0, Ordering::Relaxed);
        self.masked_at = None;
        let wakes = self.state.irq_wakes().load(Ordering::Acquire);
        let (irq, fiq) = board.interrupts.pending(self.cpu);
        let pstate = self.state.pstate;
        if self.trace.irq {
            crate_core::warn!(
                "cpu{} irq check: irq={irq} fiq={fiq} pstate={pstate:#x} pc={:#x}",
                self.cpu,
                self.state.pc
            );
        }
        let take = if irq && pstate & PSTATE_I == 0 {
            Some(ExcKind::Irq)
        } else if fiq && pstate & PSTATE_F == 0 {
            Some(ExcKind::Fiq)
        } else {
            None
        };
        if take.is_some() {
            self.masked_pending = false;
            return take;
        }
        self.masked_pending = irq || fiq;
        if self.masked_pending {
            self.state.irq_hint().store(1, Ordering::Relaxed);
            self.masked_at = Some((pstate & (PSTATE_I | PSTATE_F), wakes));
        }
        None
    }

    /// Whether an interrupt could be taken now that was not when last looked
    /// at: a hint is set, and the mask or the controller's state changed.
    fn interrupt_may_be_taken(&self) -> bool {
        if self.state.irq_hint().load(Ordering::Relaxed) == 0 {
            return false;
        }
        match self.masked_at {
            Some((mask, wakes)) => {
                mask != self.state.pstate & (PSTATE_I | PSTATE_F)
                    || wakes != self.state.irq_wakes().load(Ordering::Acquire)
            }
            None => true,
        }
    }

    /// After anything that may unmask an interrupt or change what is
    /// pending: look again before the next block.
    fn recheck_interrupts(&mut self) {
        self.masked_at = None;
        self.state.irq_hint().store(1, Ordering::Relaxed);
    }

    fn wait_for_interrupt(&mut self, board: &Board, cache: &mut CodeCache) {
        // Sleep until an interrupt could be taken or the timer would fire.
        loop {
            if board.run.is_stopped() {
                return;
            }
            self.state.exit_request().store(0, Ordering::Relaxed);
            self.apply_remote(cache);
            self.service_timer(board);
            self.dump_if_requested();
            // WFI ends on a pending interrupt even if it is masked.
            let (irq, fiq) = board.interrupts.pending(self.cpu);
            if irq || fiq {
                self.recheck_interrupts();
                return;
            }
            self.state.irq_hint().store(0, Ordering::Relaxed);
            let deadline = self.timer_deadline();
            let smp = self.smp;
            // SAFETY: set for the whole run.
            unsafe { &*smp }.sleep(self.cpu, deadline);
        }
    }

    // ---- calls (SVC / HVC / SMC / BRK) ----

    fn handle_call(&mut self, board: &Board) -> Option<Flow> {
        let syn = self.state.exception_syndrome;
        let imm = (syn & 0xffff) as u32;
        let pc = self.state.pc; // the call instruction
        match (syn >> 16) & 0xff {
            0 => self.take_exception(EC_SVC64, imm as u64, None, pc.wrapping_add(4)), // SVC
            1 | 2 => {
                // HVC or SMC: the PSCI conduit.
                let args = [
                    self.state.x[0],
                    self.state.x[1],
                    self.state.x[2],
                    self.state.x[3],
                ];
                let (ret, effect) = board.psci.call(self.cpu, args);
                self.state.x[0] = ret;
                match effect {
                    Effect::Stop => return Some(Flow::Stop),
                    Effect::CpuOff => return Some(Flow::CpuOff),
                    Effect::Continue => self.state.pc = self.state.next_pc,
                }
            }
            _ => self.take_exception(EC_BRK, imm as u64, None, pc), // BRK
        }
        None
    }

    // ---- an exception reported by a block (fetch fault / data abort / ERET) ----

    fn handle_exception_exit(&mut self) {
        let syn = self.state.exception_syndrome;
        let pc = self.state.pc;
        if syn & ERET_MARKER != 0 {
            self.eret();
            return;
        }
        if syn & FETCH_ABORT != 0 {
            let ec = if self.el() == 0 {
                EC_INSN_ABORT_LOWER
            } else {
                EC_INSN_ABORT_SAME
            };
            // The IFSC the fetch recorded: a translation/permission/access fault
            // so the guest can demand-page or signal, or 0x10 (external) when the
            // fetch translated but missed RAM. FAR is the faulting PC.
            let ifsc = syn & 0x3f;
            self.take_exception(ec, ifsc, Some(pc), pc);
            return;
        }
        if self.state.exception_kind == WATCHPOINT_KIND {
            // A watchpoint the memory helper matched: EC 0x34/0x35, FAR set, the
            // access not performed. ISS: the cache-maintenance and write bits.
            let ec = if self.el() == 0 {
                EC_WATCHPOINT_LOWER
            } else {
                EC_WATCHPOINT_SAME
            };
            let write = self.state.exception_syndrome & (1 << 6) != 0;
            let far = self.state.exception_far;
            self.take_exception(ec, 0x22 | ((write as u64) << 6), Some(far), pc);
            self.state.exception_kind = 0;
            return;
        }
        // A data abort the memory helper reported.
        let ec = if self.el() == 0 {
            EC_DATA_ABORT_LOWER
        } else {
            EC_DATA_ABORT_SAME
        };
        let far = self.state.exception_far;
        // ISS: ISV=0, so just the fault status and the write bit the helper set.
        let iss = self.state.exception_syndrome & 0x7f;
        self.state.exception_kind = 0;
        self.take_exception(ec, iss, Some(far), pc);
    }

    pub(crate) fn take_data_abort(&mut self, fault: mmu::Fault) {
        if self.trace.mem {
            let far = self.state.exception_far;
            crate_core::warn!(
                "cpu{} data abort far={far:#x} fsc={:#x} write={} pc={:#x} el={}",
                self.cpu,
                fault.fsc,
                fault.write,
                self.state.pc,
                self.el()
            );
        }
        // ESR for a data abort from the current EL: EC 0x24/0x25. The dispatcher
        // builds the full ESR; here record the fault class and FAR.
        self.state.exception_syndrome = fault.fsc as u64 | ((fault.write as u64) << 6);
        self.state.exception_kind = DATA_ABORT_KIND;
    }

    /// A data abort the memory slow path just recorded, taken at once when
    /// nothing needs the dispatcher to look first (as for an SVC in
    /// translated code: no self-hosted debug, no invalidation waiting for
    /// this context synchronization). Returns whether it was taken: the
    /// state is then at the vector, and the memory stub goes there through
    /// the jump cache.
    pub(crate) fn take_abort_now(&mut self) -> bool {
        if !crate::translate::fast_exceptions()
            || self.state.exc_slow != 0
            || self.state.sync_request().load(Ordering::Relaxed) != 0
        {
            return false;
        }
        self.counters.fast_abort += 1;
        self.handle_exception_exit();
        true
    }

    /// Checks a watchpoint before an access; on a match it records a watchpoint
    /// exception and returns an error so the access is not performed.
    pub(crate) fn watchpoint(
        &mut self,
        addr: u64,
        size: u64,
        write: bool,
    ) -> Result<(), mmu::Fault> {
        if self.watchpoint_at(addr, size, write) {
            self.state.exception_far = addr;
            self.state.exception_kind = WATCHPOINT_KIND;
            self.state.exception_syndrome = (write as u64) << 6;
            return Err(mmu::Fault { fsc: 0x22, write });
        }
        Ok(())
    }

    // ---- exceptions ----

    fn take_exception(&mut self, ec: u64, iss: u64, far: Option<u64>, elr: u64) {
        self.state.banked.esr_el1 = (ec << 26) | (1 << 25) | (iss & 0x1ff_ffff);
        self.take_exception_kind(ExcKind::Sync, None, far, elr);
    }

    fn take_exception_kind(
        &mut self,
        kind: ExcKind,
        _iss: Option<u64>,
        far: Option<u64>,
        elr: u64,
    ) {
        let from_el = self.el();
        // Taking an exception clears the local exclusive monitor.
        self.state.monitor = MONITOR_CLEAR;
        if let Some(f) = far {
            self.state.banked.far_el1 = f;
        }
        self.state.banked.elr_el1 = elr;
        self.state.banked.spsr_el1 = self.pack_spsr();

        // Bank the stack pointer when coming from EL0.
        if from_el == 0 {
            self.state.banked.sp_el0 = self.state.sp;
            self.state.sp = self.state.banked.sp_el1;
        }
        self.set_el(1);
        self.state.pstate |= PSTATE_SPSEL | PSTATE_DAIF; // EL1h, all masked
        self.state.pstate &= !PSTATE_SS;

        let base = self.state.banked.vbar_el1 & !0x7ff;
        let origin = if from_el == 0 { 0x400 } else { 0x200 };
        let category = match kind {
            ExcKind::Sync => 0x000,
            ExcKind::Irq => 0x080,
            ExcKind::Fiq => 0x100,
        };
        self.state.pc = base + origin + category;
    }

    fn eret(&mut self) {
        let spsr = self.state.banked.spsr_el1;
        let target_el = ((spsr >> 2) & 3) as u32;
        let from_el = self.el();
        // Unbank the stack pointer when returning to EL0.
        if target_el == 0 && from_el == 1 {
            self.state.banked.sp_el1 = self.state.sp;
            self.state.sp = self.state.banked.sp_el0;
        }
        self.state.monitor = MONITOR_CLEAR;
        self.state.nzcv = spsr & 0xf000_0000;
        self.state.pstate = (spsr & (0xf << 6)) // DAIF
            | (spsr & PSTATE_SS) // software-step
            | (((spsr >> 2) & 3) << PSTATE_EL_SHIFT)
            | (spsr & PSTATE_SPSEL);
        self.state.pc = self.state.banked.elr_el1;
        if self.masked_pending {
            self.recheck_interrupts();
        }
    }

    fn pack_spsr(&self) -> u64 {
        let m = ((self.el() as u64) << 2) | (self.state.pstate & PSTATE_SPSEL);
        (self.state.nzcv & 0xf000_0000)
            | (self.state.pstate & (0xf << 6))
            | (self.state.pstate & PSTATE_SS)
            | m
    }

    // ---- self-hosted debug ----

    /// Whether an enabled, unmasked breakpoint matches the instruction at `pc`
    /// for the current EL.
    fn breakpoint_at(&self, pc: u64) -> bool {
        if self.state.pstate & PSTATE_D != 0 {
            return false; // debug exceptions are masked
        }
        let el = self.el();
        for n in 0..6 {
            let bcr = self.state.debug.bcr[n];
            if bcr & 1 == 0 {
                continue; // not enabled
            }
            // Address-match breakpoint (BT == 0). PMC (bits 2:1) gives the EL:
            // 0b01 = EL1, 0b10 = EL0, 0b11 = both.
            let pmc = (bcr >> 1) & 3;
            let el_ok = match el {
                0 => pmc & 2 != 0,
                _ => pmc & 1 != 0,
            };
            if el_ok && self.state.debug.bvr[n] & !0x3 == pc & !0x3 {
                return true;
            }
        }
        false
    }

    /// Takes a hardware breakpoint exception: the instruction at `pc` has not
    /// run, and ELR points at it.
    fn take_breakpoint(&mut self, pc: u64) {
        let ec = if self.el() == 0 {
            EC_BREAKPOINT_LOWER
        } else {
            EC_BREAKPOINT_SAME
        };
        self.take_exception(ec, 0x22, None, pc);
    }

    /// Takes a software-step exception in the active-pending state, before the
    /// instruction at `pc` runs; ELR points at that instruction. The dispatcher
    /// manages PSTATE.SS (cleared once a stepped instruction completes).
    fn take_step(&mut self, pc: u64) {
        let ec = if self.el() == 0 {
            EC_SOFTWARE_STEP_LOWER
        } else {
            EC_SOFTWARE_STEP_SAME
        };
        // ISS.ISV = 0, IFSC = 0b100010 (debug exception).
        self.take_exception(ec, 0x22, None, pc);
    }

    /// Whether an enabled, unmasked watchpoint matches a `size`-byte access at
    /// `addr` of the given direction; the helper calls this before the access.
    fn watchpoint_at(&self, addr: u64, size: u64, write: bool) -> bool {
        if self.state.pstate & PSTATE_D != 0 {
            return false;
        }
        for n in 0..4 {
            let wcr = self.state.debug.wcr[n];
            if wcr & 1 == 0 {
                continue;
            }
            // LSC (bits 4:3): bit 0 load, bit 1 store.
            let lsc = (wcr >> 3) & 3;
            if (write && lsc & 2 == 0) || (!write && lsc & 1 == 0) {
                continue;
            }
            // BAS (bits 12:5) selects which bytes of the 8-byte-aligned DBGWVR
            // are watched; MASK (bits 28:24) widens the region.
            let mask_bits = (wcr >> 24) & 0x1f;
            let region = if mask_bits >= 3 {
                !((1u64 << mask_bits) - 1)
            } else {
                !0x7
            };
            let base = self.state.debug.wvr[n] & region;
            let bas = (wcr >> 5) & 0xff;
            // The access overlaps a watched byte of this doubleword.
            let aligned = addr & !0x7;
            if aligned & region == base {
                for b in 0..size {
                    let byte = (addr.wrapping_add(b) & 0x7) as u32;
                    if mask_bits >= 3 || bas & (1 << byte) != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Whether any self-hosted debug exception is armed, so blocks must be
    /// translated one instruction at a time and the dispatcher must check for
    /// breakpoints and steps.
    pub(crate) fn debug_active(&self) -> bool {
        let mdscr = self.state.banked.mdscr_el1;
        let breakpoints = mdscr & (1 << 15) != 0 // MDE
            && self.state.debug.bcr.iter().any(|&c| c & 1 != 0);
        let watchpoints = self.state.debug.wcr.iter().any(|&c| c & 1 != 0);
        let step = mdscr & 1 != 0; // SS
        (breakpoints || watchpoints || step) && self.state.debug.oslock & 2 == 0
    }

    // ---- the generic timer ----

    /// The guest's counter: the host's own (the guest and host share the
    /// counter, so translated code reads CNTVCT_EL0 directly).
    fn guest_counter(&self) -> u64 {
        crate_host::jit::counter::now()
    }

    /// When either architected timer would next fire, in counter ticks, if
    /// either is armed, unmasked and not yet firing.
    fn timer_deadline(&self) -> Option<u64> {
        let mut deadline: Option<u64> = None;
        for (ctl, cval) in [
            (self.state.banked.cntv_ctl, self.state.banked.cntv_cval),
            (self.state.banked.cntp_ctl, self.state.banked.cntp_cval),
        ] {
            if ctl & 1 == 0 || ctl & 2 != 0 {
                continue; // disabled or masked
            }
            deadline = Some(deadline.map_or(cval, |x| x.min(cval)));
        }
        deadline
    }

    /// Raises or lowers each architected timer's interrupt from its compare
    /// value, and tells the alarm when to look next. CNTVCT and CNTPCT share
    /// the one counter (CNTVOFF is 0 for an EL1 guest), so both compare
    /// against it.
    fn service_timer(&mut self, board: &Board) {
        let now = self.guest_counter();
        let vctl = self.state.banked.cntv_ctl;
        let vfired = vctl & 1 != 0 && now >= self.state.banked.cntv_cval;
        let vline = vfired && vctl & 2 == 0;
        self.timer_fired = [vfired, false];
        if vline != self.vtimer_line {
            if self.trace.irq {
                crate_core::warn!("cpu{} vtimer line {vline}", self.cpu);
            }
            self.vtimer_line = vline;
            board.lines.set_ppi(self.cpu, board.vtimer_ppi, vline);
        }
        let pctl = self.state.banked.cntp_ctl;
        let pfired = pctl & 1 != 0 && now >= self.state.banked.cntp_cval;
        let pline = pfired && pctl & 2 == 0;
        self.timer_fired[1] = pfired;
        if pline != self.ptimer_line {
            if self.trace.irq {
                crate_core::warn!("cpu{} ptimer line {pline}", self.cpu);
            }
            self.ptimer_line = pline;
            board.lines.set_ppi(self.cpu, board.ptimer_ppi, pline);
        }
        // The next time a timer that is not firing yet would.
        let mut next: Option<u64> = None;
        for (ctl, cval, fired) in [
            (vctl, self.state.banked.cntv_cval, vfired),
            (pctl, self.state.banked.cntp_cval, pfired),
        ] {
            if ctl & 1 != 0 && ctl & 2 == 0 && !fired {
                next = Some(next.map_or(cval, |n| n.min(cval)));
            }
        }
        self.set_alarm(next);
    }

    /// Tells the alarm when this CPU's next timer is due, if that changed.
    fn set_alarm(&mut self, next: Option<u64>) {
        if self.alarm_deadline == Some(next) {
            return;
        }
        if let Some(smp) = self.smp() {
            smp.alarm().set(self.cpu, next);
            self.alarm_deadline = Some(next);
        }
    }

    /// CNTx_CTL (0 virtual, 1 physical) with ISTATUS (bit 2) as the last
    /// `service_timer` found it, so a guest never sees the condition before
    /// the interrupt line shows it.
    fn timer_ctl(&self, which: usize) -> u64 {
        let ctl = if which == 0 {
            self.state.banked.cntv_ctl
        } else {
            self.state.banked.cntp_ctl
        };
        (ctl & 3) | ((self.timer_fired[which] as u64) << 2)
    }
}

#[derive(Clone, Copy)]
enum ExcKind {
    Sync,
    Irq,
    Fiq,
}

/// The last guest PC each CPU's dispatcher entered, for diagnostics.
static LAST_PC: [std::sync::atomic::AtomicU64; 32] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 32];
/// Bumped by each SIGUSR1; each CPU reports when it sees a new value.
static DUMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Each CPU's last exit code, and its WFI and WFE exits, for diagnostics.
static LAST_EXIT: [std::sync::atomic::AtomicU64; 32] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 32];
static DUMP_WFI: [std::sync::atomic::AtomicU64; 32] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 32];
static DUMP_WFE: [std::sync::atomic::AtomicU64; 32] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 32];
static MACHINE: std::sync::atomic::AtomicPtr<Smp> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// SIGUSR1: print where each CPU is, and ask every CPU to report its
/// registers. A boot watcher sends it before it gives up on a silent guest.
extern "C" fn on_dump_signal(_sig: libc::c_int) {
    let mut buf = [0u8; 64];
    for (cpu, pc) in LAST_PC.iter().enumerate() {
        let pc = pc.load(Ordering::Relaxed);
        if pc == 0 {
            continue;
        }
        let mut n = 0;
        for &b in b"crate: cpu" {
            buf[n] = b;
            n += 1;
        }
        buf[n] = b'0' + (cpu % 10) as u8;
        n += 1;
        for &b in b" last pc 0x" {
            buf[n] = b;
            n += 1;
        }
        for i in (0..16).rev() {
            let d = ((pc >> (i * 4)) & 0xf) as u8;
            buf[n] = if d < 10 { b'0' + d } else { b'a' + d - 10 };
            n += 1;
        }
        for &b in b" last exit " {
            buf[n] = b;
            n += 1;
        }
        buf[n] = b'0' + (LAST_EXIT[cpu].load(Ordering::Relaxed) % 10) as u8;
        n += 1;
        buf[n] = b'\n';
        n += 1;
        // SAFETY: write(2) is async-signal-safe; the buffer is ours.
        unsafe { libc::write(2, buf.as_ptr().cast(), n) };
    }
    DUMP.fetch_add(1, Ordering::Relaxed);
    let smp = MACHINE.load(Ordering::Acquire);
    // SAFETY: the machine outlives the handler's registration; kicking only
    // stores to atomics and notifies condition variables... which is not
    // async-signal-safe, so only the exit requests are set here.
    if let Some(smp) = unsafe { smp.as_ref() } {
        smp.kick_requests();
    }
}

fn install_dump_handler() {
    // SAFETY: installs a handler that only does async-signal-safe work.
    unsafe {
        let mut act: libc::sigaction = std::mem::zeroed();
        act.sa_sigaction = on_dump_signal as *const () as usize;
        act.sa_flags = libc::SA_RESTART;
        libc::sigaction(libc::SIGUSR1, &act, std::ptr::null_mut());
    }
}

/// Where the CPUs' translated code goes.
enum CodeMemory {
    /// A region of this many bytes for each CPU, of its own.
    PerCpu(usize),
    /// One region for the machine, a slice of it for each CPU.
    Shared(Arc<JitRegion>),
}

/// The least code region a CPU can work in: the stubs and the largest block.
const MIN_CPU_REGION: usize = 1 << 20;

/// The CPU backend: runs each of a board's CPUs on the translator, one host
/// thread per CPU.
pub struct Jit {
    memory: CodeMemory,
    fast: bool,
    /// The file translations are kept in between runs, and its key
    /// (`pcache`; None: the key file beside it).
    pcache: Option<(std::path::PathBuf, Option<Vec<u8>>)>,
}

impl Jit {
    pub fn new() -> Self {
        Jit {
            memory: CodeMemory::PerCpu(crate::cache::MAX_REGION),
            fast: !slow_from_env(),
            pcache: None,
        }
    }

    /// Keeps translations in the file at `path` from one run to the next
    /// (see `pcache`), authenticated with `key` (at least 16 bytes; None:
    /// a random key kept in `path.key`, which guards against a damaged
    /// file but not against someone who can write both). Without it,
    /// `CRATE_JIT_PCACHE_PATH` names the file; `CRATE_JIT_PCACHE=0` turns
    /// it off.
    pub fn with_translation_cache(
        self,
        path: impl Into<std::path::PathBuf>,
        key: Option<&[u8]>,
    ) -> Self {
        Jit {
            pcache: Some((path.into(), key.map(<[u8]>::to_vec))),
            ..self
        }
    }

    /// The persistent store for this run, if there is one.
    fn open_pcache(&self) -> Option<Arc<crate::pcache::PCache>> {
        if crate::pcache::disabled() {
            return None;
        }
        let (path, key) = match &self.pcache {
            Some((p, k)) => (p.clone(), k.clone()),
            None => (
                std::path::PathBuf::from(std::env::var_os("CRATE_JIT_PCACHE_PATH")?),
                None,
            ),
        };
        match crate::pcache::PCache::open_in_background(&path, key.as_deref()) {
            Ok(store) => Some(store),
            Err(e) => {
                crate_core::warn!("translation cache {}: {e}", path.display());
                None
            }
        }
    }

    /// The backend with the fast paths on or off.
    pub fn with_fast_paths(fast: bool) -> Self {
        Jit {
            fast,
            ..Self::new()
        }
    }

    /// Each CPU's code in a region of `bytes` of its own; a CPU uses at most
    /// `cache::MAX_REGION` of it.
    pub fn with_code_size(self, bytes: usize) -> Self {
        Jit {
            memory: CodeMemory::PerCpu(bytes),
            ..self
        }
    }

    /// Every CPU's code in an equal slice of `region` rather than in a region
    /// of its own: how a host that grants one region a launch (iOS) runs
    /// several CPUs. Each slice is at most `cache::MAX_REGION`.
    pub fn in_region(self, region: Arc<JitRegion>) -> Self {
        Jit {
            memory: CodeMemory::Shared(region),
            ..self
        }
    }

    /// Each CPU's cache and, with `shared`, the region of the code they all
    /// run (`cache::SharedCode`): in a region of its own, or in a slice of the
    /// one region as large as a CPU's.
    fn caches(
        &self,
        count: usize,
        shared: bool,
    ) -> crate_core::Result<(Vec<CodeCache>, Option<JitRegion>)> {
        match &self.memory {
            CodeMemory::PerCpu(bytes) => {
                let caches = (0..count)
                    .map(|_| CodeCache::with_mode(*bytes, self.fast))
                    .collect::<crate_core::Result<Vec<_>>>()?;
                let region = if shared {
                    Some(JitRegion::new_dual(shared_bytes(
                        (*bytes).min(crate::cache::MAX_REGION),
                    ))?)
                } else {
                    None
                };
                Ok((caches, region))
            }
            CodeMemory::Shared(region) => {
                let parts = count + shared as usize;
                let mut slices = region.clone().split(parts, crate::cache::MAX_REGION)?;
                let scode = if shared { Some(slices.remove(0)) } else { None };
                let scode = match scode {
                    Some(s) if shared_bytes(s.len()) < s.len() => {
                        // Only the start of the slice (testing).
                        Some(Arc::new(s).split(1, shared_bytes(usize::MAX))?.remove(0))
                    }
                    s => s,
                };
                if slices[0].len() < MIN_CPU_REGION {
                    return Err(crate_core::Error::Jit(format!(
                        "{} KiB of code for each of {count} CPUs; each needs {} KiB",
                        slices[0].len() >> 10,
                        MIN_CPU_REGION >> 10
                    )));
                }
                crate_core::debug!(
                    "{count} CPUs in {} MiB of code, {} KiB each",
                    region.len() >> 20,
                    slices[0].len() >> 10
                );
                Ok((
                    slices
                        .into_iter()
                        .map(|slice| CodeCache::in_region(slice, self.fast))
                        .collect(),
                    scode,
                ))
            }
        }
    }
}

impl Default for Jit {
    fn default() -> Self {
        Self::new()
    }
}

/// The machine's windows as the translator shows them: a window page is
/// looked up when a TLB misses (`GuestMemory::cpu_range`), so a mapping needs
/// nothing, and an unmapping drops every CPU's TLB.
struct JitWindows {
    smp: std::sync::Weak<Smp>,
    tickets: Mutex<Tickets>,
}

/// Flushes posted and the CPUs each waits for, as `Smp::post_flush` named
/// them.
#[derive(Default)]
struct Tickets {
    last: u64,
    waiting: HashMap<u64, Vec<(usize, u64)>>,
}

impl crate_core::window::WindowBackend for JitWindows {
    fn map(&self, _gpa: u64, _host: *mut u8, _len: u64) -> crate_core::Result<()> {
        Ok(())
    }

    fn unmap(&self, _gpa: u64, _len: u64) {}

    fn fence(&self) -> u64 {
        let running = self
            .smp
            .upgrade()
            .map(|s| s.post_flush())
            .unwrap_or_default();
        let mut t = self.tickets.lock().unwrap();
        t.last += 1;
        let ticket = t.last;
        if !running.is_empty() {
            t.waiting.insert(ticket, running);
        }
        ticket
    }

    fn settled(&self, ticket: u64) -> bool {
        let mut t = self.tickets.lock().unwrap();
        let Some(running) = t.waiting.get(&ticket) else {
            return true;
        };
        let done = self.smp.upgrade().is_none_or(|s| s.passed(running));
        if done {
            t.waiting.remove(&ticket);
        }
        done
    }
}

impl crate_core::board::CpuBackend for Jit {
    fn name(&self) -> &'static str {
        "jit"
    }

    fn run(&self, board: &Board) -> crate_core::Result<StopReason> {
        let count = board.cpu_count();
        let smp = Arc::new(Smp::new(count, board.run.clone()));
        let mut cpus: Vec<Box<Cpu>> = (0..count).map(|c| Cpu::for_board(board, &smp, c)).collect();
        // The CPUs run one copy of the kernel's code (see
        // `cache::SharedCode`), unless `CRATE_JIT_SHARED_CACHE=0`.
        let shared_code = count > 1
            && self.fast
            && std::env::var_os("CRATE_JIT_SHARED_CACHE").is_none_or(|v| v != "0");
        let (mut caches, scode_region) = self.caches(count, shared_code)?;
        if let Some(region) = scode_region {
            let helper: unsafe extern "C" fn(*mut Cpu, *const u8, *mut CpuState) -> u64 =
                crate::mem::jit_mem;
            let helper = helper as usize as u64;
            let code = crate::cache::SharedCode::new(region, helper, self.fast, Some(smp.clone()));
            for cache in &mut caches {
                cache.share_code(code.clone());
            }
        }
        // The CPUs share the work of translating the same guest code (see
        // `cache::Templates`), unless `CRATE_JIT_NO_SHARE=1`.
        if count > 1 && std::env::var_os("CRATE_JIT_NO_SHARE").is_none_or(|v| v == "0") {
            // `CRATE_JIT_TEMPLATE_MB` sets their memory budget (for tuning).
            let templates = match std::env::var("CRATE_JIT_TEMPLATE_MB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
            {
                Some(mb) => crate::cache::Templates::with_budget(count, mb << 20),
                None => crate::cache::Templates::new(count),
            };
            for cache in &mut caches {
                cache.share(templates.clone());
            }
        }
        // Translations kept from earlier runs (`pcache`).
        let pcache = if self.fast { self.open_pcache() } else { None };
        if let Some(store) = &pcache {
            for cache in &mut caches {
                cache.persist(store.clone());
            }
            if let Some(code) = caches.first().and_then(|c| c.shared_code()) {
                code.persist(store.clone());
            }
        }
        for (c, cpu) in cpus.iter_mut().enumerate() {
            smp.attach(c, &mut *cpu.state);
        }
        // The interrupt controller wakes a CPU through the machine.
        board.interrupts.set_waker(smp.clone());
        {
            let smp = Arc::downgrade(&smp);
            board.run.on_stop(move || {
                if let Some(smp) = smp.upgrade() {
                    smp.kick_all();
                    smp.stop_alarm();
                }
            });
        }
        let windows = Arc::new(JitWindows {
            smp: Arc::downgrade(&smp),
            tickets: Mutex::new(Tickets::default()),
        });
        for window in board.memory.windows() {
            window.attach(windows.clone())?;
        }
        let smp_ref: &Smp = &smp;
        MACHINE.store(smp_ref as *const Smp as *mut Smp, Ordering::Release);
        install_dump_handler();
        // Each CPU waits here until its thread takes it, so one whose thread
        // could not be started is still ours to keep (the closure given to a
        // failed spawn is dropped, and with it whatever it owned).
        let parked: Vec<Mutex<Option<(Box<Cpu>, CodeCache)>>> = cpus
            .into_iter()
            .zip(caches)
            .map(|p| Mutex::new(Some(p)))
            .collect();
        let mut spawn_error = None;
        std::thread::scope(|scope| {
            scope.spawn(|| smp_ref.run_alarm());
            for (c, slot) in parked.iter().enumerate() {
                let started = std::thread::Builder::new()
                    .name(format!("crate-jit{c}"))
                    .spawn_scoped(scope, move || {
                        let (cpu, mut cache) = slot.lock().unwrap().take().expect("parked CPU");
                        run_then_keep(smp_ref, c, cpu, |cpu| cpu.power_cycle(board, &mut cache))
                    });
                if let Err(e) = started {
                    // Stop the CPUs already running, so the scope ends.
                    let msg = format!("starting vCPU {c}: {e}");
                    board.run.stop(StopReason::Error(msg.clone()));
                    spawn_error = Some(msg);
                    break;
                }
            }
        });
        keep_unstarted(smp_ref, parked);
        MACHINE.store(std::ptr::null_mut(), Ordering::Release);
        for window in board.memory.windows() {
            window.detach();
        }
        if let Some(msg) = spawn_error {
            return Err(crate_core::Error::NoMemory(msg));
        }
        if let Some(store) = pcache {
            let saved = store.save();
            if std::env::var_os("CRATE_JIT_STATS").is_some() {
                eprintln!(
                    "crate: pcache {} saved={}",
                    store.stats(),
                    saved.as_ref().map_or(0, |s| s.0)
                );
            }
            if let Err(e) = saved {
                crate_core::warn!("translation cache: {e}");
            }
        }
        Ok(board.run.reason().unwrap_or(StopReason::Killed))
    }
}

/// Runs CPU `c` on this thread with `run`, then hands its state to the
/// machine (`Smp::keep`) -- also when `run` panics: other threads may still
/// kick the CPU (a device raising an interrupt after the panic stopped the
/// run, another CPU mid-broadcast), and the state must not be freed under
/// them while the panic unwinds. The panic then goes on.
fn run_then_keep(smp: &Smp, c: usize, mut cpu: Box<Cpu>, run: impl FnOnce(&mut Cpu)) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&mut cpu)));
    let cpu = *cpu;
    smp.keep(c, cpu.state);
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
}

/// Hands the machine the states of the CPUs no thread took (their thread
/// could not be started): they are attached, so kicks still reach them.
fn keep_unstarted<T>(smp: &Smp, parked: Vec<Mutex<Option<(Box<Cpu>, T)>>>) {
    for (c, slot) in parked.into_iter().enumerate() {
        let taken = slot.into_inner().unwrap_or_else(|e| e.into_inner());
        if let Some((cpu, _)) = taken {
            let cpu = *cpu;
            smp.keep(c, cpu.state);
        }
    }
}

/// Asks the host to run this thread as work the user is waiting on: on a
/// host with cores of two kinds the default class may put a vCPU on a slow
/// one while other work runs. Not the class of the user interface itself,
/// which a busy guest would then compete with.
fn user_initiated_thread() {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    // SAFETY: changes only the calling thread's QoS class.
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INITIATED, 0);
    }
}

impl Cpu {
    /// Starts the CPU each time it is turned on, until the machine stops.
    fn power_cycle(&mut self, board: &Board, cache: &mut CodeCache) {
        user_initiated_thread();
        let mut start = (self.cpu == 0).then_some((board.boot.pc, board.boot.x));
        loop {
            let (pc, x) = match start.take() {
                Some(s) => s,
                None => match board.psci.wait_for_on(self.cpu) {
                    Some(entry) => (entry.pc, [entry.context, 0, 0, 0]),
                    None => return,
                },
            };
            crate_core::debug!("CPU {} starts at {pc:#x}", self.cpu);
            self.reset(pc, x);
            let flow = self.dispatch(cache);
            if self.trace.stats {
                let top: Vec<String> = {
                    let mut v: Vec<_> = self.counters.sysregs.iter().collect();
                    v.sort_by(|a, b| b.1.cmp(a.1));
                    v.iter()
                        .take(12)
                        .map(|(r, n)| format!("{:?}={n}", SysReg(**r)))
                        .collect()
                };
                let mut c = std::mem::take(&mut self.counters);
                c.sysregs.clear();
                c.jc_misses = self.state.jc_misses;
                c.jc_lookups = self.state.jc_lookups;
                let (scode, sblocks) = cache.shared_code().map_or((0, 0), |c| c.usage());
                let scounts = cache.shared_code().map_or([0; 6], |c| {
                    [
                        &c.made,
                        &c.refused,
                        &c.stale,
                        &c.chains,
                        &c.reclaimed,
                        &c.stale_hits,
                    ]
                    .map(|n| n.load(Ordering::Relaxed))
                });
                if let Some(fm) = self.fm.as_deref() {
                    eprintln!(
                        "crate: cpu{} fastmem {:?} mapped={} (all cpus: fault_ms={} map_ms={} unmap_ms={})",
                        self.cpu,
                        fm.stats,
                        fm.mapped(),
                        crate::fastmem::FAULT_NS.load(Ordering::Relaxed) / 1_000_000,
                        crate::fastmem::MAP_NS.load(Ordering::Relaxed) / 1_000_000,
                        crate::fastmem::UNMAP_NS.load(Ordering::Relaxed) / 1_000_000,
                    );
                }
                eprintln!(
                    "crate: cpu{} {c:?} blocks={} views={} scode={}K sblocks={} scounts={:?} shared={} templates={}K tcounts={:?} verified={} code={}K {:?} sysregs: {}",
                    self.cpu,
                    cache.block_count(),
                    cache.shared_views,
                    scode >> 10,
                    sblocks,
                    scounts,
                    cache.shared_hits,
                    cache.template_bytes().1 >> 10,
                    cache.template_counts(),
                    crate::cache::VERIFIED.load(Ordering::Relaxed),
                    cache.used() >> 10,
                    cache.churn,
                    top.join(" ")
                );
                if let Some(p) = std::env::var_os("CRATE_JIT_DUMP") {
                    cache.dump_to(&format!("{}.cpu{}", p.to_string_lossy(), self.cpu));
                }
            }
            match flow {
                Flow::Stop => return,
                Flow::CpuOff => {
                    if self.vtimer_line {
                        board.lines.set_ppi(self.cpu, board.vtimer_ppi, false);
                    }
                    if self.ptimer_line {
                        board.lines.set_ppi(self.cpu, board.ptimer_ppi, false);
                    }
                    self.set_alarm(None);
                    crate_core::debug!("CPU {} off", self.cpu);
                }
            }
        }
    }
}

/// System-register reads and writes the translator traps.
impl Cpu {
    /// A timer or GIC register access a block makes through the memory
    /// stub (see `translate::sysreg_by_call`): performed on the state's
    /// copies of the registers by the same handlers as a `Sysreg` exit.
    /// Returns 0 to carry on (with the exit request set if an interrupt can
    /// be taken now), or 1 with nothing done and a `Sysreg` exit set up for
    /// the dispatcher, which then handles it, undefined registers included.
    pub(crate) fn sysreg_call(&mut self, word: u32, pc: u64) -> u64 {
        let reg = SysReg((word >> 5) as u16);
        let rt = word & 31;
        let read = word & (1 << 21) != 0;
        let board = self.board;
        if board.is_null() {
            return self.sysreg_exit(reg, rt, read, pc);
        }
        // SAFETY: the board outlives the run.
        let board = unsafe { &*board };
        let done = if read {
            match self.read_sysreg(board, reg) {
                Some(v) => {
                    if rt != 31 {
                        self.state.x[rt as usize] = v;
                    }
                    true
                }
                None => false,
            }
        } else {
            let value = if rt == 31 {
                0
            } else {
                self.state.x[rt as usize]
            };
            self.write_sysreg(board, reg, value)
        };
        if !done {
            return self.sysreg_exit(reg, rt, read, pc);
        }
        self.counters.sysreg_calls += 1;
        if self.jc.forget_chains {
            // A translation register's write retired every context number:
            // the dispatcher forgets the chains' keys before more code runs.
            self.state.kick();
        }
        // What the dispatcher would look at before the next block: an
        // interrupt this access unmasked, raised or uncovered is taken there.
        if self.interrupt_may_be_taken() && self.poll_interrupts(board).is_some() {
            self.counters.sysreg_call_exits += 1;
            self.state.irq_hint().store(1, Ordering::Relaxed);
            self.state.kick();
        }
        0
    }

    /// Sets up the `Sysreg` exit the translator would have made for the
    /// access at `pc`.
    fn sysreg_exit(&mut self, reg: SysReg, rt: u32, read: bool, pc: u64) -> u64 {
        self.state.sysreg = reg.0 as u32;
        self.state.sysreg_rt = rt;
        self.state.sysreg_read = read as u32;
        self.state.pc = pc;
        self.state.next_pc = pc.wrapping_add(4);
        self.state.exit = Exit::Sysreg as u32;
        1
    }

    fn handle_sysreg(&mut self, board: &Board, cache: &mut CodeCache) {
        let reg = SysReg(self.state.sysreg as u16);
        let rt = self.state.sysreg_rt;
        let read = self.state.sysreg_read != 0;
        let next = self.state.next_pc;

        if self.state.sysreg as u16 == SYSTEM_WORD_MARKER {
            // An MSR-immediate or a maintenance op, the whole word in syndrome.
            let word = self.state.exception_syndrome as u32;
            self.handle_system_word(word, cache);
            self.state.pc = next;
            return;
        }

        if read {
            match self.read_sysreg(board, reg) {
                Some(v) => {
                    if rt != 31 {
                        self.state.x[rt as usize] = v;
                    }
                    self.state.pc = next;
                }
                None => {
                    let pc = self.state.pc;
                    self.take_exception(EC_UNKNOWN, 0, None, pc); // unimplemented sysreg: undefined
                }
            }
        } else {
            let value = if rt == 31 {
                0
            } else {
                self.state.x[rt as usize]
            };
            if self.write_sysreg(board, reg, value) {
                self.state.pc = next;
            } else {
                let pc = self.state.pc;
                self.take_exception(EC_UNKNOWN, 0, None, pc); // unimplemented sysreg: undefined
            }
        }
    }

    fn handle_system_word(&mut self, word: u32, cache: &mut CodeCache) {
        // MSR (immediate): CRm holds the value, op1:op2 the field.
        if (word >> 19) & 3 == 0 && (word >> 12) & 0xf == 0b0100 {
            let op1 = (word >> 16) & 7;
            let op2 = (word >> 5) & 7;
            let crm = (word >> 8) & 0xf;
            match (op1, op2) {
                (0b000, 0b101) => {
                    // SPSel.
                    self.state.pstate =
                        (self.state.pstate & !PSTATE_SPSEL) | ((crm as u64 & 1) * PSTATE_SPSEL);
                }
                (0b011, 0b110) => self.set_daif(crm, true), // DAIFSet
                (0b011, 0b111) => self.set_daif(crm, false), // DAIFClr
                _ => {}
            }
            return;
        }
        let op1 = (word >> 16) & 7;
        let crn = (word >> 12) & 0xf;
        let crm = (word >> 8) & 0xf;
        let op2 = (word >> 5) & 7;
        let rt = word & 31;
        let xt = if rt == 31 {
            0
        } else {
            self.state.x[rt as usize]
        };
        if crn == 0b0011 && (word >> 19) & 3 == 0 {
            // CLREX: clear the exclusive monitor.
            self.state.monitor = MONITOR_CLEAR;
        } else if crn == 0b1000 && op1 == 0 {
            let (op, broadcast) = self.tlbi_op(word, xt);
            self.maintain(op, broadcast, cache);
        } else if crn == 0b0111 {
            match (op1, crm, op2) {
                // AT (address translation): translate Rt's VA, set PAR_EL1.
                (_, 0b1000 | 0b1001, _) => self.address_translate(word),
                // IC IALLUIS / IC IALLU: drop every translation of code.
                (0, 0b0001, 0) => self.maintain(Remote::CodeAll, true, cache),
                (0, 0b0101, 0) => self.maintain(Remote::CodeAll, false, cache),
                // IC IVAU: the code of the page holding Rt's VA, everywhere.
                (3, 0b0101, 1) => {
                    let el = self.el();
                    let regs = self.state.mmu;
                    if let Ok(t) = mmu::translate(&self.mem, &regs, el, xt, Access::Read) {
                        self.maintain(Remote::CodePage(t.pa & !0xfff), true, cache);
                    }
                }
                _ => {}
            }
        }
    }

    /// The operation a TLBI at EL1 (`word`, with Rt's value `xt`) asks for,
    /// and whether it is for the inner shareable domain (every CPU).
    fn tlbi_op(&self, word: u32, xt: u64) -> (Remote, bool) {
        let crm = (word >> 8) & 0xf;
        let op2 = (word >> 5) & 7;
        // CRm 0011 inner shareable (and 0001 outer), 0111 local.
        let broadcast = crm != 0b0111;
        // VA[55:12] is in bits 43:0, sign-extended from VA bit 55; the ASID
        // in bits 63:48.
        let va = (((xt << 20) as i64) >> 8) as u64 & !0xfff;
        let width = if self.state.mmu.tcr_el1 & (1 << 36) != 0 {
            0xffff
        } else {
            0xff
        };
        let asid = (xt >> 48) as u16 & width;
        let op = match (crm, op2) {
            (0b0011 | 0b0111 | 0b0001, 0) => Remote::FlushAll, // VMALLE1
            (0b0011 | 0b0111 | 0b0001, 1 | 5) => Remote::FlushVa(va, Some(asid), op2 == 5), // VA(L)E1
            (0b0011 | 0b0111 | 0b0001, 3 | 7) => Remote::FlushVa(va, None, op2 == 7), // VAA(L)E1
            (0b0011 | 0b0111 | 0b0001, 2) => Remote::FlushUser(asid),                 // ASIDE1
            _ => Remote::FlushAll, // range forms and the rest: everything
        };
        (op, broadcast)
    }

    /// A TLB operation (never a code one) on this CPU.
    fn apply_tlb(&mut self, op: Remote) {
        self.log_tlb(op);
        match op {
            Remote::FlushAll => self.flush_all(),
            Remote::FlushVa(va, asid, leaf) => {
                // SAFETY: set while translated code runs, which called this;
                // the dispatcher does not use the cache meanwhile.
                let cache = unsafe { self.cache_ptr.as_mut() };
                self.flush_va_level(va, asid, leaf, cache);
            }
            Remote::FlushUser(asid) => self.flush_user(asid),
            Remote::CodePage(_) | Remote::CodeAll => unreachable!("not a TLB operation"),
        }
    }

    /// A TLBI at EL1 a block makes through the memory stub (see
    /// `translate::is_tlbi_word`), done as `handle_system_word` does it,
    /// without leaving translated code. For the inner shareable domain with
    /// other CPUs, this one is marked parked while it posts and waits (it
    /// runs no guest code meanwhile, so other CPUs' broadcasts need not wait
    /// for it, and two CPUs invalidating at once do not wait for each other),
    /// then applies the TLB operations posted to it meanwhile; code ones stay
    /// queued for its next context synchronization. Returns 0; the exit
    /// request is set when the dispatcher must run before any more translated
    /// code (chain keys to forget). Under the bare runner (`exc_slow`) it
    /// sets up the exit instead and returns 1.
    pub(crate) fn tlbi_call(&mut self, word: u32, pc: u64) -> u64 {
        if self.state.exc_slow != 0 {
            return self.system_word_exit(word, pc);
        }
        let rt = (word & 31) as usize;
        let xt = if rt == 31 { 0 } else { self.state.x[rt] };
        let (op, broadcast) = self.tlbi_op(word, xt);
        self.counters.tlbi_calls += 1;
        self.apply_tlb(op);
        if broadcast {
            let smp = self.smp;
            if !smp.is_null() {
                // SAFETY: set for the whole run.
                let smp = unsafe { &*smp };
                if smp.cpus() > 1 {
                    smp.park(self.cpu, true);
                    smp.broadcast(self.cpu, op);
                    for op in smp.unpark(self.cpu) {
                        self.counters.remote += 1;
                        self.apply_tlb(op);
                    }
                }
            }
        }
        if self.jc.forget_chains {
            self.state.kick();
        }
        0
    }

    /// Sets up the exit the translator would have made for the maintenance
    /// instruction `word` at `pc` (`system_exit`) and returns 1.
    fn system_word_exit(&mut self, word: u32, pc: u64) -> u64 {
        self.state.sysreg = SYSTEM_WORD_MARKER as u32;
        self.state.sysreg_rt = word & 31;
        self.state.sysreg_read = 0;
        self.state.exception_syndrome = word as u64;
        self.state.next_pc = pc.wrapping_add(4);
        self.state.exit = Exit::Sysreg as u32;
        1
    }

    /// An IC IVAU a block makes through the memory stub: nothing to
    /// do when the address does not translate (as in `handle_system_word`)
    /// or no CPU ever translated code from its page (the shared bitmap
    /// `Smp::maybe_code`, noted before any CPU reads a page's code: the
    /// usual case of the kernel writing code it has not run yet, such as a
    /// program's pages). Otherwise code may have to be dropped, here and on
    /// other CPUs, which this does as the dispatcher would -- the block that
    /// called goes on, and what leads from it to other pages looks its way up
    /// again -- unless it is the block's own page: then the code after the
    /// block, which a chain in the page leads to, may be what goes, and the
    /// dispatcher does it after an exit (returns 1).
    pub(crate) fn ic_ivau_call(&mut self, word: u32, pc: u64) -> u64 {
        if self.state.exc_slow == 0 && !self.smp.is_null() {
            let rt = (word & 31) as usize;
            let xt = if rt == 31 { 0 } else { self.state.x[rt] };
            let regs = self.state.mmu;
            let el = self.el();
            match mmu::translate_cached(&self.mem, &regs, el, xt, Access::Read, &mut self.walk) {
                Err(_) => return 0,
                Ok(t) => {
                    // SAFETY: set for the whole run.
                    let page = t.pa & !0xfff;
                    if !unsafe { &*self.smp }.maybe_code(page) {
                        self.counters.ic_calls += 1;
                        return 0;
                    }
                    let own = match self.fetch.lookup(el, pc) {
                        Some((pa, _, _)) => Some(pa),
                        None => mmu::translate_cached(
                            &self.mem,
                            &regs,
                            el,
                            pc,
                            Access::Execute,
                            &mut self.walk,
                        )
                        .ok()
                        .map(|t| t.pa),
                    };
                    if crate::translate::fast_ic()
                        && !self.cache_ptr.is_null()
                        && own.is_some_and(|pa| pa & !0xfff != page)
                    {
                        // SAFETY: set by `dispatch` around the run of
                        // translated code that called this; the dispatcher
                        // does not use the cache meanwhile. Nothing here
                        // writes over code or empties the cache.
                        let cache = unsafe { &mut *self.cache_ptr };
                        self.counters.ic_calls += 1;
                        self.maintain(Remote::CodePage(page), true, cache);
                        cache.sync();
                        if self.jc.forget_chains {
                            self.state.kick();
                        }
                        return 0;
                    }
                }
            }
        }
        self.system_word_exit(word, pc)
    }

    /// AT S1E{0,1}{R,W}: do a stage-1 translation of the VA in Rt and record
    /// the result (a physical address, or a fault) in PAR_EL1.
    fn address_translate(&mut self, word: u32) {
        let rt = (word & 31) as usize;
        let va = if rt == 31 { 0 } else { self.state.x[rt] };
        let op2 = (word >> 5) & 7;
        // op2: 0 S1E1R, 1 S1E1W, 2 S1E0R, 3 S1E0W (4..7 are the EL2/unpriv forms).
        let el = if op2 & 0b010 != 0 { 0 } else { 1 };
        let write = op2 & 1 != 0;
        let regs = self.state.mmu;
        let access = if write { Access::Write } else { Access::Read };
        self.state.banked.par_el1 = match mmu::translate(&self.mem, &regs, el, va, access) {
            // F=0: the physical address in bits [51:12], attributes left zero.
            Ok(t) => t.pa & 0x000f_ffff_ffff_f000,
            // F=1 (bit 0), with the fault status in bits [6:1]; stage-1 (bit 9 = 0).
            Err(f) => 1 | ((f.fsc as u64) << 1),
        };
    }

    fn set_daif(&mut self, crm: u32, set: bool) {
        // DAIF immediate uses bit3=D, bit2=A, bit1=I, bit0=F, each at CRm.
        let mask = (((crm >> 3) & 1) as u64) << 9
            | (((crm >> 2) & 1) as u64) << 8
            | (((crm >> 1) & 1) as u64) << 7
            | ((crm & 1) as u64) << 6;
        if set {
            self.state.pstate |= mask;
        } else {
            self.state.pstate &= !mask;
            self.recheck_interrupts();
        }
    }

    /// Reads a system register, `None` if it is not one the machine implements
    /// (which the caller turns into an undefined-instruction exception).
    fn read_sysreg(&mut self, board: &Board, reg: SysReg) -> Option<u64> {
        // The GIC's CPU interface owns the ICC_* registers.
        if let Some(v) = board.interrupts.read_sysreg(self.cpu, reg) {
            // Acknowledging an interrupt changes what is pending.
            self.recheck_interrupts();
            return Some(v);
        }
        // A guest polling a timer must see its interrupt as soon as it sees
        // the condition (the alarm that would raise it may not have run yet).
        if matches!(
            reg,
            r if r == sr::CNTV_CTL_EL0 || r == sr::CNTP_CTL_EL0 || r == sr::CNTV_TVAL_EL0 || r == sr::CNTP_TVAL_EL0
        ) {
            self.service_timer(board);
        }
        let b = &self.state.banked;
        Some(match reg {
            r if r == sr::SCTLR_EL1 => self.state.mmu.sctlr_el1,
            r if r == sr::TTBR0_EL1 => self.state.mmu.ttbr0_el1,
            r if r == sr::TTBR1_EL1 => self.state.mmu.ttbr1_el1,
            r if r == sr::TCR_EL1 => self.state.mmu.tcr_el1,
            r if r == sr::MAIR_EL1 => self.state.mmu.mair_el1,
            r if r == sr::AMAIR_EL1 => self.state.mmu.amair_el1,
            r if r == sr::CONTEXTIDR_EL1 => self.state.mmu.contextidr_el1,
            r if r == sr::PAR_EL1 => b.par_el1,
            r if r == sr::VBAR_EL1 => b.vbar_el1,
            r if r == sr::ELR_EL1 => b.elr_el1,
            r if r == sr::SPSR_EL1 => b.spsr_el1,
            r if r == sr::ESR_EL1 => b.esr_el1,
            r if r == sr::FAR_EL1 => b.far_el1,
            r if r == sr::SP_EL0 => b.sp_el0,
            r if r == sr::SP_EL1 => b.sp_el1,
            r if r == sr::TPIDR_EL0 => b.tpidr_el0,
            r if r == sr::TPIDRRO_EL0 => b.tpidrro_el0,
            r if r == sr::TPIDR_EL1 => b.tpidr_el1,
            r if r == sr::CPACR_EL1 => b.cpacr_el1,
            r if r == sr::MDSCR_EL1 => b.mdscr_el1,
            r if r == sr::ACTLR_EL1 => b.actlr_el1,
            r if r == sr::CNTKCTL_EL1 => b.cntkctl_el1,
            r if r == sr::CNTFRQ_EL0 => crate_host::jit::counter::frequency(),
            r if r == sr::CNTVCT_EL0 || r == sr::CNTPCT_EL0 => self.guest_counter(),
            r if r == sr::CNTV_CTL_EL0 => self.timer_ctl(0),
            r if r == sr::CNTV_CVAL_EL0 => b.cntv_cval,
            r if r == sr::CNTV_TVAL_EL0 => {
                (b.cntv_cval.wrapping_sub(self.guest_counter())) & 0xffff_ffff
            }
            r if r == sr::CNTP_CTL_EL0 => self.timer_ctl(1),
            r if r == sr::CNTP_CVAL_EL0 => b.cntp_cval,
            r if r == sr::CNTP_TVAL_EL0 => {
                (b.cntp_cval.wrapping_sub(self.guest_counter())) & 0xffff_ffff
            }
            r if r == sr::NZCV => self.state.nzcv,
            r if r == sr::DAIF => self.state.pstate & (0xf << 6),
            r if r == sr::FPCR => fpcr(),
            r if r == sr::FPSR => fpsr(),
            r if r == sr::CURRENT_EL => (self.el() as u64) << 2,
            r if r == sr::SPSEL => self.state.pstate & PSTATE_SPSEL,
            r if r == sr::MPIDR_EL1 => self.mpidr,
            r if r == sr::MIDR_EL1 => MIDR_EL1,
            r if r == sr::CTR_EL0 => ctr_el0(),
            r if r == sr::DCZID_EL0 => DCZID_EL0,
            r if r == sr::CLIDR_EL1 => 0, // no cache levels advertised
            // Implementation defined; nothing to say. Linux 7.x reads it into
            // its CPU information at boot.
            r if r == sr::AIDR_EL1 => 0,
            r if r == sr::ID_AA64MMFR0_EL1 => ID_AA64MMFR0,
            r if r == sr::ID_AA64PFR0_EL1 => ID_AA64PFR0,
            r if r == sr::ID_AA64DFR0_EL1 => ID_AA64DFR0,
            r if r == sr::ID_AA64ISAR0_EL1 => ID_AA64ISAR0,
            r if r == sr::ID_AA64ISAR1_EL1 => ID_AA64ISAR1,
            r if r == sr::OSLSR_EL1 => {
                // OSLM = 0b10 (the v8 model), OSLK (bit 1) from the OS lock.
                0b1000 | (self.state.debug.oslock & 2)
            }
            // The hardware breakpoint and watchpoint value/control registers.
            _ if debug_reg(reg).is_some() => {
                let (which, n) = debug_reg(reg).unwrap();
                match which {
                    DebugReg::Bvr => self.state.debug.bvr[n],
                    DebugReg::Bcr => self.state.debug.bcr[n],
                    DebugReg::Wvr => self.state.debug.wvr[n],
                    DebugReg::Wcr => self.state.debug.wcr[n],
                }
            }
            // The rest of the ID register space reads as zero (RAZ).
            r if is_id_space(r) => 0,
            // The remaining debug and OS-lock registers: quiet.
            r if is_quiet(r) => 0,
            _ => return None,
        })
    }

    /// Writes a system register, `false` if it is not one the machine knows.
    fn write_sysreg(&mut self, board: &Board, reg: SysReg, value: u64) -> bool {
        if board.interrupts.write_sysreg(self.cpu, reg, value) {
            // An EOI, a priority mask or an SGI to this CPU may change what is
            // pending.
            self.recheck_interrupts();
            return true;
        }
        match reg {
            r if r == sr::SCTLR_EL1 => {
                // The MMU, WXN or endianness changing changes every translation.
                let old = self.state.mmu.sctlr_el1;
                self.state.mmu.sctlr_el1 = value;
                if (old ^ value) & (1 | 1 << 19 | 1 << 25) != 0 {
                    self.flush_all();
                }
                self.context_changed();
            }
            r if r == sr::TTBR0_EL1 => {
                if self.state.mmu.ttbr0_el1 != value {
                    self.state.mmu.ttbr0_el1 = value;
                    self.context_changed();
                    self.flush_low();
                }
            }
            r if r == sr::TTBR1_EL1 => {
                let old = self.state.mmu.ttbr1_el1;
                self.state.mmu.ttbr1_el1 = value;
                const BADDR: u64 = 0x0000_ffff_ffff_fffe;
                if (old ^ value) & BADDR != 0 {
                    self.flush_all();
                } else if old != value {
                    // Only the ASID changed (TCR.A1 puts it here): another
                    // address space.
                    self.context_changed();
                    self.flush_low();
                }
            }
            r if r == sr::TCR_EL1 => {
                if self.state.mmu.tcr_el1 != value {
                    self.state.mmu.tcr_el1 = value;
                    self.flush_all();
                }
            }
            r if r == sr::MAIR_EL1 => self.state.mmu.mair_el1 = value,
            r if r == sr::AMAIR_EL1 => self.state.mmu.amair_el1 = value,
            r if r == sr::CONTEXTIDR_EL1 => self.state.mmu.contextidr_el1 = value,
            r if r == sr::PAR_EL1 => self.state.banked.par_el1 = value,
            r if r == sr::VBAR_EL1 => self.state.banked.vbar_el1 = value,
            r if r == sr::ELR_EL1 => self.state.banked.elr_el1 = value,
            r if r == sr::SPSR_EL1 => self.state.banked.spsr_el1 = value,
            r if r == sr::ESR_EL1 => self.state.banked.esr_el1 = value,
            r if r == sr::FAR_EL1 => self.state.banked.far_el1 = value,
            r if r == sr::SP_EL0 => self.state.banked.sp_el0 = value,
            r if r == sr::SP_EL1 => self.state.banked.sp_el1 = value,
            r if r == sr::TPIDR_EL0 => self.state.banked.tpidr_el0 = value,
            r if r == sr::TPIDRRO_EL0 => self.state.banked.tpidrro_el0 = value,
            r if r == sr::TPIDR_EL1 => self.state.banked.tpidr_el1 = value,
            r if r == sr::CPACR_EL1 => self.state.banked.cpacr_el1 = value,
            r if r == sr::ACTLR_EL1 => self.state.banked.actlr_el1 = value,
            r if r == sr::CNTKCTL_EL1 => self.state.banked.cntkctl_el1 = value,
            r if r == sr::CNTV_CTL_EL0 => {
                self.state.banked.cntv_ctl = value & 0x3;
                self.service_timer(board);
            }
            r if r == sr::CNTV_CVAL_EL0 => {
                self.state.banked.cntv_cval = value;
                self.service_timer(board);
            }
            r if r == sr::CNTV_TVAL_EL0 => {
                self.state.banked.cntv_cval = self
                    .guest_counter()
                    .wrapping_add(value as i32 as i64 as u64);
                self.service_timer(board);
            }
            r if r == sr::CNTP_CTL_EL0 => {
                self.state.banked.cntp_ctl = value & 0x3;
                self.service_timer(board);
            }
            r if r == sr::CNTP_CVAL_EL0 => {
                self.state.banked.cntp_cval = value;
                self.service_timer(board);
            }
            r if r == sr::CNTP_TVAL_EL0 => {
                self.state.banked.cntp_cval = self
                    .guest_counter()
                    .wrapping_add(value as i32 as i64 as u64);
                self.service_timer(board);
            }
            r if r == sr::NZCV => self.state.nzcv = value & 0xf000_0000,
            r if r == sr::DAIF => {
                self.state.pstate = (self.state.pstate & !(0xf << 6)) | (value & (0xf << 6));
                self.recheck_interrupts();
            }
            r if r == sr::FPCR => set_fpcr(value),
            r if r == sr::FPSR => set_fpsr(value),
            r if r == sr::SPSEL => {
                self.state.pstate = (self.state.pstate & !PSTATE_SPSEL) | (value & PSTATE_SPSEL)
            }
            r if r == sr::MDSCR_EL1 => {
                self.state.banked.mdscr_el1 = value;
                // MDSCR.SS / MDE change whether blocks must step; re-translate.
                self.state.flush_cache = 1;
            }
            r if r == sr::OSLAR_EL1 => {
                self.state.debug.oslock = (value & 1) << 1;
                self.state.flush_cache = 1;
            }
            // A hardware breakpoint or watchpoint register; a control write can
            // change whether debug is active, so re-translate.
            _ if debug_reg(reg).is_some() => {
                let (which, n) = debug_reg(reg).unwrap();
                match which {
                    DebugReg::Bvr => self.state.debug.bvr[n] = value,
                    DebugReg::Bcr => {
                        self.state.debug.bcr[n] = value;
                        self.state.flush_cache = 1;
                    }
                    DebugReg::Wvr => self.state.debug.wvr[n] = value,
                    DebugReg::Wcr => {
                        self.state.debug.wcr[n] = value;
                        self.state.flush_cache = 1;
                    }
                }
            }
            // Cache-size selection and the remaining debug/OS-lock registers:
            // accepted, no effect here.
            r if r == sr::CSSELR_EL1 || is_quiet(r) => {}
            _ => return false,
        }
        true
    }
}

/// The hardware debug registers, by kind and index.
enum DebugReg {
    Bvr,
    Bcr,
    Wvr,
    Wcr,
}

/// Decodes a debug breakpoint/watchpoint register (op0 2, op1 0, CRn 0, op2
/// 4..7, CRm the index) into its kind and index.
fn debug_reg(r: SysReg) -> Option<(DebugReg, usize)> {
    if r.op0() != 2 || r.op1() != 0 || r.crn() != 0 {
        return None;
    }
    let n = r.crm() as usize;
    match r.op2() {
        4 if n < 6 => Some((DebugReg::Bvr, n)),
        5 if n < 6 => Some((DebugReg::Bcr, n)),
        6 if n < 4 => Some((DebugReg::Wvr, n)),
        7 if n < 4 => Some((DebugReg::Wcr, n)),
        _ => None,
    }
}

/// CTR_EL0: 64-byte D-cache lines (DminLine 4), a PIPT
/// instruction cache (L1Ip 0b11), and IDC
/// set so no data-cache cleaning is needed for the instruction path. DIC is
/// left 0 so the guest issues IC after writing code, which the dispatcher
/// honours by dropping the page's translations; without that, rewritten code
/// would run the stale translation.
///
/// The smallest I-cache line (IminLine) is 4 KiB, 2^10 words: an IC IVAU
/// always looks at its whole 4 KiB page, so the guest need not issue 64 of
/// them for it, each a call out of translated code. (The kernel flushes every
/// program page it maps that way, and a JIT every function it makes.)
/// Nothing but these loops uses the size. `CRATE_JIT_IC_PAGE=0`: 64 bytes.
pub(crate) fn ctr_el0() -> u64 {
    static CTR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CTR.get_or_init(|| {
        let page = std::env::var("CRATE_JIT_IC_PAGE").map_or(true, |v| v != "0");
        let imin = if page { 10 } else { 4 };
        (1 << 31) | (1 << 28) | (3 << 24) | (4 << 16) | (3 << 14) | imin
    })
}
/// DCZID_EL0: DC ZVA allowed, 64-byte blocks (4 words << 4).
pub(crate) const DCZID_EL0: u64 = 0x4;
/// MIDR_EL1: a generic Cortex-A.
pub(crate) const MIDR_EL1: u64 = 0x410f_d080;
/// ID_AA64MMFR0_EL1: PARange 40-bit (2) and all three granules supported —
/// 4 KiB (TGran4=0), 16 KiB (TGran16=1) and 64 KiB (TGran64=0) — but **without**
/// the 52-bit (LPA2) variants (TGran4=1 / TGran16=2), which the MMU does not
/// model. Advertising LPA2 made Linux build 52-bit page tables and fault.
const ID_AA64MMFR0: u64 = 0x0000_0000_0010_0002;
/// ID_AA64PFR0_EL1: EL0 and EL1 at AArch64 only, FP and AdvSIMD present, no SVE.
const ID_AA64PFR0: u64 = 0x0000_0000_0000_0011;
/// ID_AA64DFR0_EL1: debug architecture v8, 6 breakpoints and 4 watchpoints,
/// PMUVer 0 (so the PMU tests skip rather than fail).
const ID_AA64DFR0: u64 = 0x0000_0000_1035_0006;
/// ID_AA64ISAR0_EL1: the instructions the host runs as they are, copied --
/// AES with PMULL (AES 2), SHA1 (1), SHA256 (SHA2 1), CRC32 (1), RDM (1) and
/// the dot product (DP 1) -- and the LSE atomics (Atomic 2), which the
/// translator turns into the host's own on the host address.
const ID_AA64ISAR0: u64 =
    (1 << 44) | (1 << 28) | (2 << 20) | (1 << 16) | (1 << 12) | (1 << 8) | (2 << 4);
/// ID_AA64ISAR1_EL1: DC CVAP (DPB 1, a no-op here), FJCVTZS (JSCVT 1), the
/// complex-number instructions (FCMA 1) and LDAPR (LRCPC 1).
const ID_AA64ISAR1: u64 = (1 << 20) | (1 << 16) | (1 << 12) | 1;

fn is_id_space(r: SysReg) -> bool {
    r.op0() == 3 && r.op1() == 0 && r.crn() == 0 && (0..8).contains(&r.crm())
}

/// Debug breakpoint/watchpoint registers and the OS lock, kept quiet during
/// bring-up (CRn 0 with op1 0 overlaps the ID space, which is handled first).
fn is_quiet(r: SysReg) -> bool {
    // OSLAR_EL1, OSLSR_EL1, OSDLR_EL1, DBGPRCR, and the DBGB/DBGW banks (CRn 0,
    // op1 0, CRm 0..15, with op2 selecting the register) at the debug op0 2.
    r.op0() == 2
}

/// System-register encodings the machine implements, by their packed form.
#[rustfmt::skip]
mod sr {
    use super::SysReg;
    pub const SCTLR_EL1: SysReg = SysReg::new(3, 0, 1, 0, 0);
    pub const CPACR_EL1: SysReg = SysReg::new(3, 0, 1, 0, 2);
    pub const ACTLR_EL1: SysReg = SysReg::new(3, 0, 1, 0, 1);
    pub const TTBR0_EL1: SysReg = SysReg::new(3, 0, 2, 0, 0);
    pub const TTBR1_EL1: SysReg = SysReg::new(3, 0, 2, 0, 1);
    pub const TCR_EL1: SysReg = SysReg::new(3, 0, 2, 0, 2);
    pub const MAIR_EL1: SysReg = SysReg::new(3, 0, 10, 2, 0);
    pub const AMAIR_EL1: SysReg = SysReg::new(3, 0, 10, 3, 0);
    pub const CONTEXTIDR_EL1: SysReg = SysReg::new(3, 0, 13, 0, 1);
    pub const PAR_EL1: SysReg = SysReg::new(3, 0, 7, 4, 0);
    pub const VBAR_EL1: SysReg = SysReg::new(3, 0, 12, 0, 0);
    pub const ELR_EL1: SysReg = SysReg::new(3, 0, 4, 0, 1);
    pub const SPSR_EL1: SysReg = SysReg::new(3, 0, 4, 0, 0);
    pub const ESR_EL1: SysReg = SysReg::new(3, 0, 5, 2, 0);
    pub const FAR_EL1: SysReg = SysReg::new(3, 0, 6, 0, 0);
    pub const SP_EL0: SysReg = SysReg::new(3, 0, 4, 1, 0);
    pub const SP_EL1: SysReg = SysReg::new(3, 4, 4, 1, 0);
    pub const SPSEL: SysReg = SysReg::new(3, 0, 4, 2, 0);
    pub const DAIF: SysReg = SysReg::new(3, 3, 4, 2, 1);
    pub const NZCV: SysReg = SysReg::new(3, 3, 4, 2, 0);
    pub const FPCR: SysReg = SysReg::new(3, 3, 4, 4, 0);
    pub const FPSR: SysReg = SysReg::new(3, 3, 4, 4, 1);
    pub const CURRENT_EL: SysReg = SysReg::new(3, 0, 4, 2, 2);
    pub const TPIDR_EL0: SysReg = SysReg::new(3, 3, 13, 0, 2);
    pub const TPIDRRO_EL0: SysReg = SysReg::new(3, 3, 13, 0, 3);
    pub const TPIDR_EL1: SysReg = SysReg::new(3, 0, 13, 0, 4);
    pub const MPIDR_EL1: SysReg = SysReg::new(3, 0, 0, 0, 5);
    pub const MIDR_EL1: SysReg = SysReg::new(3, 0, 0, 0, 0);
    pub const CTR_EL0: SysReg = SysReg::new(3, 3, 0, 0, 1);
    pub const DCZID_EL0: SysReg = SysReg::new(3, 3, 0, 0, 7);
    pub const CLIDR_EL1: SysReg = SysReg::new(3, 1, 0, 0, 1);
    pub const AIDR_EL1: SysReg = SysReg::new(3, 1, 0, 0, 7);
    pub const CSSELR_EL1: SysReg = SysReg::new(3, 2, 0, 0, 0);
    pub const ID_AA64PFR0_EL1: SysReg = SysReg::new(3, 0, 0, 4, 0);
    pub const ID_AA64DFR0_EL1: SysReg = SysReg::new(3, 0, 0, 5, 0);
    pub const ID_AA64ISAR0_EL1: SysReg = SysReg::new(3, 0, 0, 6, 0);
    pub const ID_AA64ISAR1_EL1: SysReg = SysReg::new(3, 0, 0, 6, 1);
    pub const ID_AA64MMFR0_EL1: SysReg = SysReg::new(3, 0, 0, 7, 0);
    pub const MDSCR_EL1: SysReg = SysReg::new(2, 0, 0, 2, 2);
    pub const OSLAR_EL1: SysReg = SysReg::new(2, 0, 1, 0, 4);
    pub const OSLSR_EL1: SysReg = SysReg::new(2, 0, 1, 1, 4);
    pub const CNTFRQ_EL0: SysReg = SysReg::new(3, 3, 14, 0, 0);
    pub const CNTPCT_EL0: SysReg = SysReg::new(3, 3, 14, 0, 1);
    pub const CNTVCT_EL0: SysReg = SysReg::new(3, 3, 14, 0, 2);
    pub const CNTKCTL_EL1: SysReg = SysReg::new(3, 0, 14, 1, 0);
    pub const CNTP_TVAL_EL0: SysReg = SysReg::new(3, 3, 14, 2, 0);
    pub const CNTP_CTL_EL0: SysReg = SysReg::new(3, 3, 14, 2, 1);
    pub const CNTP_CVAL_EL0: SysReg = SysReg::new(3, 3, 14, 2, 2);
    pub const CNTV_TVAL_EL0: SysReg = SysReg::new(3, 3, 14, 3, 0);
    pub const CNTV_CTL_EL0: SysReg = SysReg::new(3, 3, 14, 3, 1);
    pub const CNTV_CVAL_EL0: SysReg = SysReg::new(3, 3, 14, 3, 2);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cpu_that_panics_still_leaves_its_state_to_the_machine() {
        let smp = Smp::new(1, Arc::new(crate_core::run::RunControl::new()));
        let (mut cpu, ..) = two_page_cpu();
        smp.attach(0, &mut *cpu.state);
        let state = &*cpu.state as *const CpuState as usize;
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_then_keep(&smp, 0, cpu, |_| panic!("an engine bug"))
        }));
        assert!(r.is_err(), "the panic goes on");
        assert_eq!(smp.kept_count(), 1);
        // A device's interrupt after the panic lands in the kept state.
        crate_core::cpu::CpuWaker::wake(&smp, 0);
        // SAFETY: kept alive by `smp`.
        let s = unsafe { &*(state as *const CpuState) };
        assert_eq!(s.irq_hint().load(Ordering::Acquire), 1);
    }

    #[test]
    fn cpus_whose_thread_never_started_leave_their_state_to_the_machine() {
        let smp = Smp::new(2, Arc::new(crate_core::run::RunControl::new()));
        let (mut started, ..) = two_page_cpu();
        let (mut unstarted, ..) = two_page_cpu();
        smp.attach(0, &mut *started.state);
        smp.attach(1, &mut *unstarted.state);
        let late = &*unstarted.state as *const CpuState as usize;
        let parked = vec![
            Mutex::new(Some((started, ()))),
            Mutex::new(Some((unstarted, ()))),
        ];
        // CPU 0's thread took its CPU (and kept it itself); CPU 1's never ran.
        let (cpu0, ()) = parked[0].lock().unwrap().take().unwrap();
        run_then_keep(&smp, 0, cpu0, |_| {});
        keep_unstarted(&smp, parked);
        assert_eq!(smp.kept_count(), 2);
        // The stop's kick_all reaches the CPU that never started.
        smp.kick_all();
        // SAFETY: kept alive by `smp`.
        let s = unsafe { &*(late as *const CpuState) };
        assert_eq!(s.exit_request().load(Ordering::Acquire), 1);
    }

    #[test]
    fn the_fetch_tlb_keeps_the_kernel_across_a_switch_and_drops_one_page_for_a_tlbi() {
        let page = |pa, size_shift| mmu::Translation {
            pa,
            writable: false,
            page_shift: 12,
            size_shift,
            global: false,
        };
        let user = 0x0000_aaaa_0000_1000u64;
        let kernel = 0xffff_8000_1000_0000u64;
        let mut f = FetchTlb::new();
        f.insert(0, user, &page(0x4000_1000, 12));
        f.insert(0, user + 0x1000, &page(0x4000_5000, 12));
        f.insert(1, kernel, &page(0x4100_0000, 21));
        // A TLBI of one user page drops it alone.
        f.forget(user);
        assert_eq!(f.lookup(0, user), None);
        assert_eq!(f.lookup(0, user + 0x1000).map(|t| t.0), Some(0x4000_5000));
        assert!(f.lookup(1, kernel).is_some());
        // A context switch drops the lower half and keeps the kernel's.
        f.clear_low();
        assert_eq!(f.lookup(0, user + 0x1000), None);
        assert_eq!(f.lookup(1, kernel + 0x10).map(|t| t.0), Some(0x4100_0010));
        // A TLBI inside a block drops every entry of its half.
        f.insert(1, kernel + 0x1000, &page(0x4100_1000, 21));
        f.forget(kernel + 0x5000);
        assert_eq!(f.lookup(1, kernel), None);
        assert_eq!(f.lookup(1, kernel + 0x1000), None);
    }

    #[test]
    fn el0_jump_cache_keys_keep_tags_unique_and_spread_the_index() {
        // Tags of (PC, context) pairs never collide: the top 16 bits hold
        // the context, where PCs' own bits are all zeros or all ones.
        let pcs = [0x0000_aaaa_bbbb_c000u64, 0xffff_8000_0001_0000, 0x40_0000];
        let mut tags = std::collections::HashSet::new();
        let ctxs = [1u16, 2, 3, CONTEXTS - 1];
        for ctx in ctxs {
            assert_eq!(el0_jc_key(ctx) & 3, 0, "never NEVER_KEY");
            assert_eq!(el0_jc_key(ctx) & crate::state::KICK_KEY, 0);
            for pc in pcs {
                assert!(tags.insert(pc ^ el0_jc_key(ctx)));
            }
        }
        // A key a kick spoiled finds no tag of any canonical PC.
        for ctx in ctxs {
            for pc in pcs {
                assert!(!tags.contains(&(pc ^ el0_jc_key(ctx) ^ crate::state::KICK_KEY)));
            }
        }
        // The same PC in two address spaces lands on different entries.
        let pc = pcs[0];
        assert_ne!(
            JcEntry::index_el(0, pc ^ el0_jc_key(1)),
            JcEntry::index_el(0, pc ^ el0_jc_key(2))
        );
    }

    #[test]
    fn epilogue_symbol_resolves() {
        assert_ne!(CodeCache::epilogue_addr(), 0);
    }

    // ---- timer and GIC registers through a call from the block ----

    mod sysreg_calls {
        use super::*;
        use crate::asm::{brk, movz, mrs, msr};
        use crate_core::bus::MmioBus;
        use crate_core::cpu::{CpuInterrupts, CpuWaker};
        use crate_core::memory::{HeapRam, RamBlock};
        use crate_core::psci::Psci;
        use crate_core::run::RunControl;
        use crate_devices::gicv3::GicV3;

        const RAM: u64 = 0x4000_0000;
        const CNTV_CTL: u16 = sr::CNTV_CTL_EL0.0;
        const CNTV_CVAL: u16 = sr::CNTV_CVAL_EL0.0;
        const CNTV_TVAL: u16 = sr::CNTV_TVAL_EL0.0;
        const ICC_PMR: u16 = SysReg::new(3, 0, 4, 6, 0).0;
        const ICC_IAR1: u16 = SysReg::new(3, 0, 12, 12, 0).0;
        const ICC_EOIR1: u16 = SysReg::new(3, 0, 12, 12, 1).0;
        const ICC_IGRPEN1: u16 = SysReg::new(3, 0, 12, 12, 7).0;

        /// What the machine's waker does to a CPU's state.
        struct Waker(usize);
        impl CpuWaker for Waker {
            fn wake(&self, _cpu: usize) {
                // SAFETY: the test's CPU state outlives the GIC's use of it.
                let s = unsafe { &*(self.0 as *const CpuState) };
                s.irq_wakes().fetch_add(1, Ordering::Release);
                s.irq_hint().store(1, Ordering::Release);
                s.kick();
            }
        }

        /// One CPU at EL1 (MMU off) with `words` at RAM, on a board with a
        /// GICv3 whose distributor and redistributor are set up the way
        /// Linux does it, with the virtual timer's PPI (INTID 27) enabled in
        /// group 1. The CPU interface (PMR, IGRPEN1) is left to the guest.
        fn machine(
            words: &[u32],
            irq_masked: bool,
        ) -> (Box<Cpu>, CodeCache, Box<Board>, Arc<GicV3>) {
            let block: Arc<dyn RamBlock> = Arc::new(HeapRam::new(0x10000).unwrap());
            let mem = Arc::new(GuestMemory::new(vec![(RAM, block)]).unwrap());
            for (i, w) in words.iter().enumerate() {
                mem.write_u32(RAM + 4 * i as u64, *w).unwrap();
            }
            let gic = GicV3::new(&[0x8000_0000], 64);
            gic.distributor().write(0, 4, 0x12); // ARE | EnableGrp1
            let redist = gic.redistributors();
            redist.write(0x1_0080, 4, 1 << 27); // IGROUPR0: INTID 27 in group 1
            redist.write(0x1_0100, 4, 1 << 27); // ISENABLER0
            let run = Arc::new(RunControl::new());
            let board = Box::new(Board {
                memory: mem.clone(),
                mmio: MmioBus::new(),
                interrupts: gic.clone(),
                lines: gic.clone(),
                mpidrs: vec![0x8000_0000],
                boot: Default::default(),
                vtimer_ppi: 11,
                ptimer_ppi: 14,
                psci: Psci::new(vec![0x8000_0000], run.clone()),
                run,
            });
            let mut cpu = Cpu::new(mem);
            cpu.board = &*board as *const Board;
            cpu.state.pc = RAM;
            cpu.state.pstate = 0b0101 | if irq_masked { PSTATE_I } else { 0 }; // EL1h
            gic.set_waker(Arc::new(Waker(&*cpu.state as *const CpuState as usize)));
            let cache = CodeCache::new(1 << 20).unwrap();
            (cpu, cache, board, gic)
        }

        #[test]
        fn timer_and_gic_registers_need_no_exit() {
            let far = 1u64 << 62;
            let (mut cpu, mut cache, _board, _gic) = machine(
                &[
                    msr(CNTV_CVAL, 20),
                    msr(CNTV_CTL, 21),
                    mrs(19, CNTV_CTL),
                    mrs(18, CNTV_CVAL),
                    msr(ICC_PMR, 22),
                    mrs(23, ICC_PMR),
                    mrs(31, CNTV_TVAL),
                    mrs(5, CNTV_CTL),
                    brk(1),
                ],
                true,
            );
            cpu.state.x[20] = far;
            cpu.state.x[21] = 1;
            cpu.state.x[22] = 0x80;
            assert_eq!(cpu.run(&mut cache), Stop::Brk(1));
            assert_eq!(cpu.counters.sysreg_calls, 8, "every access by a call");
            assert_eq!(cpu.state.banked.cntv_cval, far);
            assert_eq!(cpu.state.banked.cntv_ctl, 1);
            assert_eq!(cpu.state.x[19], 1, "enabled, unmasked, not firing");
            assert_eq!(cpu.state.x[5], 1);
            assert_eq!(cpu.state.x[18], far);
            assert_eq!(cpu.state.x[23], 0x80);
            assert_eq!(cpu.state.x[20], far, "the operand survives the call");
            assert_eq!(cpu.counters.sysreg_call_exits, 0);
        }

        /// An ERET to EL0, an SVC there and a TLBI are all done without
        /// leaving translated code: the exception entry is the one the
        /// dispatcher makes (ESR, ELR, SPSR with the flags, SP banked, EL1h
        /// with DAIF masked). The bare runner would stop at the ERET or the
        /// SVC if either left the block.
        #[test]
        fn eret_svc_and_tlbi_stay_in_translated_code() {
            const VBAR: u16 = SysReg::new(3, 0, 12, 0, 0).0;
            const ELR: u16 = SysReg::new(3, 0, 4, 0, 1).0;
            const SPSR: u16 = SysReg::new(3, 0, 4, 0, 0).0;
            const ESR: u16 = SysReg::new(3, 0, 5, 2, 0).0;
            let mut words = vec![0u32; 0x340];
            words[..6].copy_from_slice(&[
                msr(VBAR, 10),
                msr(ELR, 11),
                msr(SPSR, 12),
                0xd5088320, // tlbi vae1is, x0
                0xd69f03e0, // eret
                brk(1),
            ]);
            // EL0, at RAM + 0x400: set Z, then SVC #5.
            words[0x100..0x104].copy_from_slice(&[
                movz(true, 4, 7, 0),
                0xeb04009f, // cmp x4, x4
                0xd40000a1, // svc #5
                brk(2),
            ]);
            // The vector for a synchronous exception from EL0: VBAR + 0x400.
            words[0x300..0x305].copy_from_slice(&[
                mrs(1, ESR),
                mrs(2, ELR),
                mrs(3, SPSR),
                0x910003e5, // mov x5, sp
                brk(9),
            ]);
            let (mut cpu, mut cache, _board, _gic) = machine(&words, true);
            cpu.state.x[10] = RAM + 0x800;
            cpu.state.x[11] = RAM + 0x400;
            cpu.state.x[12] = 0; // EL0t, DAIF clear
            cpu.state.banked.sp_el0 = 0x7000;
            cpu.state.sp = 0x9000;
            assert_eq!(cpu.run(&mut cache), Stop::Brk(9));
            assert_eq!(
                cpu.state.x[1],
                0x15 << 26 | 1 << 25 | 5,
                "ESR: SVC64, IL, imm"
            );
            assert_eq!(cpu.state.x[2], RAM + 0x40c, "ELR: after the SVC");
            assert_eq!(
                cpu.state.x[3], 0x6000_0000,
                "SPSR: Z and C (equal), EL0t, DAIF clear"
            );
            assert_eq!(cpu.state.x[5], 0x9000, "SP_EL1 again");
            assert_eq!(cpu.state.banked.sp_el0, 0x7000);
            assert_eq!(cpu.state.pstate & 0x3cf, 0x3c5, "EL1h, DAIF masked");
            assert_eq!(cpu.counters.tlbi_calls, 1);
        }

        /// A timer that fires on the write that enables it raises its PPI; an
        /// unmasked CPU leaves the block right after, to take it, with every
        /// register intact.
        #[test]
        fn a_timer_write_that_raises_an_unmasked_interrupt_leaves_the_block() {
            let (mut cpu, mut cache, _board, gic) = machine(
                &[
                    msr(ICC_PMR, 22),
                    msr(ICC_IGRPEN1, 21),
                    msr(CNTV_CVAL, 31), // 0: already past
                    msr(CNTV_CTL, 21),
                    movz(true, 24, 5, 0),
                    brk(2),
                ],
                false,
            );
            cpu.state.x[21] = 1;
            cpu.state.x[22] = 0xf0;
            cpu.state.x[25] = 0x1234;
            assert_eq!(cpu.run(&mut cache), Stop::Brk(2));
            assert!(cpu.vtimer_line);
            assert!(gic.irq_pending(0));
            assert_eq!(cpu.counters.sysreg_call_exits, 1);
            assert_eq!(cpu.state.exit_request().load(Ordering::Relaxed), 1);
            assert_eq!(cpu.state.x[24], 5);
            assert_eq!(cpu.state.x[25], 0x1234);
            assert_eq!(cpu.timer_ctl(0), 0b101, "ISTATUS");
        }

        /// The same with IRQs masked: the block runs on, the interrupt left
        /// pending for when they are unmasked; then the handler's
        /// acknowledge, mask and EOI, all without an exit.
        #[test]
        fn a_masked_cpu_acknowledges_and_ends_the_interrupt_in_the_block() {
            let (mut cpu, mut cache, _board, gic) = machine(
                &[
                    msr(ICC_PMR, 22),
                    msr(ICC_IGRPEN1, 21),
                    msr(CNTV_CVAL, 31),
                    msr(CNTV_CTL, 21),
                    brk(3),
                    mrs(19, ICC_IAR1),
                    msr(CNTV_CTL, 25), // enabled, masked: the line drops
                    msr(ICC_EOIR1, 19),
                    mrs(20, ICC_IAR1),
                    brk(4),
                ],
                true,
            );
            cpu.state.x[21] = 1;
            cpu.state.x[22] = 0xf0;
            cpu.state.x[25] = 3;
            assert_eq!(cpu.run(&mut cache), Stop::Brk(3));
            assert_eq!(cpu.counters.sysreg_call_exits, 0);
            assert!(gic.irq_pending(0));
            assert!(cpu.masked_at.is_some(), "pending but masked, noted");
            cpu.state.pc = RAM + 20;
            cpu.state.exit_request().store(0, Ordering::Relaxed);
            assert_eq!(cpu.run(&mut cache), Stop::Brk(4));
            assert_eq!(cpu.state.x[19], 27);
            assert_eq!(cpu.state.x[20], 1023, "nothing more pending");
            assert!(!cpu.vtimer_line);
            assert!(!gic.irq_pending(0));
            assert_eq!(cpu.counters.sysreg_call_exits, 0);
            assert_eq!(cpu.counters.sysreg_calls, 4 + 4);
        }

        /// Without a board, the call hands the access to the dispatcher as
        /// the exit it would have been, the operand untouched.
        #[test]
        fn without_a_board_the_access_is_a_sysreg_exit() {
            let block: Arc<dyn RamBlock> = Arc::new(HeapRam::new(0x10000).unwrap());
            let mem = Arc::new(GuestMemory::new(vec![(RAM, block)]).unwrap());
            mem.write_u32(RAM, movz(true, 24, 7, 0)).unwrap();
            mem.write_u32(RAM + 4, msr(CNTV_CTL, 19)).unwrap();
            mem.write_u32(RAM + 8, brk(5)).unwrap();
            let mut cpu = Cpu::new(mem);
            cpu.state.pc = RAM;
            cpu.state.pstate = 0b0101;
            cpu.state.x[19] = 0x55;
            let mut cache = CodeCache::new(1 << 20).unwrap();
            assert_eq!(cpu.run(&mut cache), Stop::Sysreg);
            assert_eq!(cpu.state.sysreg as u16, CNTV_CTL);
            assert_eq!(cpu.state.sysreg_rt, 19);
            assert_eq!(cpu.state.sysreg_read, 0);
            assert_eq!(cpu.state.pc, RAM + 4);
            assert_eq!(cpu.state.next_pc, RAM + 8);
            assert_eq!(cpu.state.x[19], 0x55);
            assert_eq!(cpu.state.x[24], 7);
            assert_eq!(cpu.counters.sysreg_calls, 0);
        }

        /// The alarm skips a deadline it was already given, yet always holds
        /// what the timers say: also after it dropped a deadline that
        /// passed and the guest wrote that same compare value again.
        #[test]
        fn the_alarm_holds_the_next_deadline_through_its_note() {
            let (mut cpu, _cache, board, _gic) = machine(&[], true);
            let smp = Smp::new(1, board.run.clone());
            cpu.smp = &smp as *const Smp;
            let now = crate_host::jit::counter::now();
            let freq = crate_host::jit::counter::frequency();
            let far = now + 10 * freq; // 10 s: not reached while the test runs
            cpu.write_sysreg(&board, sr::CNTV_CVAL_EL0, far);
            assert_eq!(smp.alarm().get(0), None, "not enabled yet");
            cpu.write_sysreg(&board, sr::CNTV_CTL_EL0, 1);
            assert_eq!(smp.alarm().get(0), Some(far));
            cpu.read_sysreg(&board, sr::CNTV_CTL_EL0);
            assert_eq!(smp.alarm().get(0), Some(far));
            // A deadline that passes (whether or not the alarm got it first).
            let soon = crate_host::jit::counter::now() + freq / 1000;
            cpu.write_sysreg(&board, sr::CNTV_CVAL_EL0, soon);
            while crate_host::jit::counter::now() < soon {
                std::thread::yield_now();
            }
            // The alarm thread drops a deadline that passed.
            smp.alarm().set(0, None);
            cpu.write_sysreg(&board, sr::CNTV_CVAL_EL0, soon);
            assert_eq!(smp.alarm().get(0), None, "fired: nothing to wait for");
            assert!(cpu.vtimer_line);
            let later = soon + 10 * freq;
            cpu.write_sysreg(&board, sr::CNTV_CVAL_EL0, later);
            assert_eq!(smp.alarm().get(0), Some(later));
            cpu.write_sysreg(&board, sr::CNTV_CTL_EL0, 3); // masked
            assert_eq!(smp.alarm().get(0), None);
            cpu.write_sysreg(&board, sr::CNTV_CTL_EL0, 1);
            assert_eq!(smp.alarm().get(0), Some(later));
        }

        #[test]
        fn only_timer_and_gic_registers_are_called() {
            use crate::translate::{is_sysreg_word, sysreg_by_call};
            for r in [
                CNTV_CTL,
                CNTV_CVAL,
                CNTV_TVAL,
                ICC_PMR,
                ICC_IAR1,
                ICC_EOIR1,
                ICC_IGRPEN1,
            ] {
                assert!(sysreg_by_call(r), "{:?}", SysReg(r));
            }
            for r in [
                sr::CNTVCT_EL0,
                sr::CNTKCTL_EL1,
                sr::SCTLR_EL1,
                sr::VBAR_EL1,
                sr::TTBR0_EL1,
                SysReg::new(3, 0, 12, 1, 0), // ISR_EL1
                SysReg::new(3, 3, 14, 0, 0), // CNTFRQ_EL0
            ] {
                assert!(!sysreg_by_call(r.0), "{r:?}");
            }
            assert!(is_sysreg_word(mrs(3, CNTV_CTL)));
            assert!(is_sysreg_word(msr(CNTV_CTL, 3)));
            assert!(!is_sysreg_word(0xf940_0020)); // ldr x0, [x1]
            assert!(!is_sysreg_word(0xd503_201f)); // nop
            assert!(!is_sysreg_word(0xd508_8720)); // tlbi (SYS)
        }
    }

    /// Maps two adjacent guest pages to two *non-adjacent* physical frames, so a
    /// misaligned access over the boundary only reads/writes the right bytes if
    /// each page is translated on its own. Returns (cpu, va_base, pa_a, pa_b).
    fn two_page_cpu() -> (Box<Cpu>, u64, u64, u64) {
        use crate_core::memory::{HeapRam, RamBlock};
        const RAM: u64 = 0x4000_0000;
        let block: Arc<dyn RamBlock> = Arc::new(HeapRam::new(0x40_0000).unwrap());
        let mem = Arc::new(GuestMemory::new(vec![(RAM, block)]).unwrap());
        // A four-level 4 KiB walk (T0SZ = 16). All four tables live in one frame
        // each; `va` and `va + 0x1000` share the whole path down to one leaf
        // table, differing only in the level-3 index.
        let (l0, l1, l2, l3) = (
            RAM + 0x10_0000,
            RAM + 0x10_1000,
            RAM + 0x10_2000,
            RAM + 0x10_3000,
        );
        let va = 0x4_0000u64;
        let pa_a = RAM + 0x20_0000; // the frame for `va`
        let pa_b = RAM + 0x30_0000; // the frame for `va + 0x1000`, far from pa_a
        mem.write_u64(l0 + ((va >> 39) & 0x1ff) * 8, l1 | 3)
            .unwrap();
        mem.write_u64(l1 + ((va >> 30) & 0x1ff) * 8, l2 | 3)
            .unwrap();
        mem.write_u64(l2 + ((va >> 21) & 0x1ff) * 8, l3 | 3)
            .unwrap();
        let leaf = |pa: u64| pa | 3 | (1 << 10); // valid page, AF set, AP = EL1 RW
        mem.write_u64(l3 + ((va >> 12) & 0x1ff) * 8, leaf(pa_a))
            .unwrap();
        mem.write_u64(l3 + (((va + 0x1000) >> 12) & 0x1ff) * 8, leaf(pa_b))
            .unwrap();

        let mut cpu = Cpu::new(mem);
        cpu.state.pstate = 0b0101; // EL1h
        cpu.state.mmu = MmuRegs {
            sctlr_el1: 1, // M: MMU on
            ttbr0_el1: l0,
            tcr_el1: 16, // T0SZ = 16, TG0 = 4 KiB
            ..Default::default()
        };
        (cpu, va, pa_a, pa_b)
    }

    /// Puts a translation of `va` from a mapping of `2^shift` bytes in TLB
    /// `t`, as a fill would.
    fn put(cpu: &mut Cpu, t: usize, va: u64, shift: u32, global: bool) {
        let i = TlbEntry::index(t, va);
        cpu.state.tlb[t].entries[i] = TlbEntry {
            tag: va >> 12,
            delta: 0,
        };
        cpu.tlbs.filled(t, i, va, shift, global);
    }

    fn holds(cpu: &Cpu, t: usize, va: u64) -> bool {
        cpu.state.tlb[t].entries[TlbEntry::index(t, va)].tag == va >> 12
    }

    #[test]
    fn a_tlbi_of_an_address_drops_its_whole_block_past_the_list() {
        let (mut cpu, _, _, _) = two_page_cpu();
        let t = tlb_index(1, TlbKind::Load);
        // More pieces of blocks than the list keeps.
        for n in 0..Filled::MAX as u64 + 1 {
            put(&mut cpu, t, 0xffff_0000_4000_0000 + (n << 21), 21, true);
        }
        assert!(cpu.tlbs.large[t][1].overflowed());
        // Every page of one 2 MiB block, and a page elsewhere whose entry is
        // among theirs.
        let block = 0xffff_0000_0020_0000u64;
        for p in 0..512 {
            put(&mut cpu, t, block + (p << 12), 21, true);
        }
        let other = block + (TLB_ENTRIES as u64) * 0x1000 * 4 + 0x3000;
        put(&mut cpu, t, other, 12, true);
        cpu.flush_va(block + 0x5123, None);
        assert!((0..512).all(|p| !holds(&cpu, t, block + (p << 12))));
        assert!(holds(&cpu, t, other));
    }

    #[test]
    fn a_tlbi_outside_every_block_keeps_their_pieces_and_one_inside_drops_them() {
        let (mut cpu, _, _, _) = two_page_cpu();
        let t = tlb_index(1, TlbKind::Load);
        let block = 0xffff_0000_4020_0000u64;
        for p in 0..8 {
            put(&mut cpu, t, block + (p << 12), 21, true);
        }
        // A 1 GiB block elsewhere, and a page of vmalloc space.
        let gig = 0xffff_0001_0000_0000u64;
        put(&mut cpu, t, gig + 0x1234_5000, 30, true);
        let page = 0xffff_8000_0123_4000u64;
        put(&mut cpu, t, page, 12, true);
        cpu.flush_va(page, None);
        assert!(!holds(&cpu, t, page));
        for p in 0..8 {
            assert!(holds(&cpu, t, block + (p << 12)), "a piece no TLBI reached");
        }
        assert!(holds(&cpu, t, gig + 0x1234_5000));
        // Any address inside the 2 MiB block drops every piece of it.
        cpu.flush_va(block + 0x1f_f000, None);
        for p in 0..8 {
            assert!(!holds(&cpu, t, block + (p << 12)));
        }
        assert!(holds(&cpu, t, gig + 0x1234_5000));
        cpu.flush_va(gig + 0x3fff_f000, None);
        assert!(!holds(&cpu, t, gig + 0x1234_5000));
        // After the TLB is emptied the blocks are forgotten as well.
        cpu.tlb_empty(t);
        put(&mut cpu, t, block, 21, true);
        cpu.flush_va(gig, None);
        assert!(holds(&cpu, t, block));
    }

    #[test]
    fn an_asid_flush_of_another_address_space_keeps_the_el0_tlbs() {
        let (mut cpu, _, _, _) = two_page_cpu();
        cpu.state.mmu.ttbr0_el1 |= 5 << 48;
        cpu.context_changed();
        let t = tlb_index(0, TlbKind::Load);
        let va = 0x7_0000_1000u64;
        put(&mut cpu, t, va, 12, false);
        cpu.flush_user(7);
        cpu.flush_va(va, Some(7));
        assert!(holds(&cpu, t, va), "another address space's");
        cpu.flush_va(va, Some(5));
        assert!(!holds(&cpu, t, va));
        put(&mut cpu, t, va, 12, false);
        cpu.flush_user(5);
        assert!(!holds(&cpu, t, va));
        put(&mut cpu, t, va, 12, false);
        cpu.flush_va(va, None);
        assert!(!holds(&cpu, t, va), "every address space's");
    }

    #[test]
    fn a_tlbi_for_another_address_space_still_drops_shared_el0_entries() {
        let (mut cpu, _, _, _) = two_page_cpu();
        cpu.state.mmu.ttbr0_el1 |= 5 << 48;
        cpu.context_changed();
        let t = tlb_index(0, TlbKind::Load);
        // A global lower-half mapping, and an upper-half one EL0 may use:
        // TLBI VAE1 for ASID 7 reaches both.
        let (low, high) = (0x7_0000_1000u64, 0xffff_0000_0000_3000u64);
        put(&mut cpu, t, low, 12, true);
        put(&mut cpu, t, low + 0x1000, 12, false);
        cpu.flush_va(low, Some(7));
        assert!(!holds(&cpu, t, low), "a global translation");
        put(&mut cpu, t, high, 12, false);
        cpu.flush_va(high, Some(7));
        assert!(!holds(&cpu, t, high), "an upper-half translation");
        assert!(holds(&cpu, t, low + 0x1000), "another page");
        // The jump cache: EL0 code of the page, from a private mapping, then
        // from a global one.
        cpu.jc.pages[0].entry(low >> 12).or_default();
        let context = cpu.state.jc_key[0];
        cpu.flush_va(low, Some(7));
        assert_eq!(cpu.state.jc_key[0], context, "another address space's");
        cpu.jc.pages[0].entry(low >> 12).or_default();
        cpu.jc.el0_shared = true;
        cpu.flush_va(low, Some(7));
        assert_ne!(cpu.state.jc_key[0], context, "a global mapping's code");
    }

    /// EL0 code in two pages, A and B, that loops A -> B -> A three times, so
    /// both branches between the pages are chained and then taken chained.
    /// Page B is a different frame in each of two address spaces, and is
    /// remapped, rewritten and invalidated between runs: every run must see
    /// the B the architecture says it fetches.
    #[test]
    fn chains_to_another_page_follow_the_mapping_of_their_target() {
        use crate::asm;
        use crate_core::memory::{HeapRam, RamBlock};
        const RAM: u64 = 0x4000_0000;
        let block: Arc<dyn RamBlock> = Arc::new(HeapRam::new(0x10_0000).unwrap());
        let mem = Arc::new(GuestMemory::new(vec![(RAM, block)]).unwrap());
        let (va_a, va_b) = (0x10_0000u64, 0x10_3000u64);
        let (pa_a, pa_b1, pa_b2) = (RAM + 0x1000, RAM + 0x2000, RAM + 0x3000);
        let words = |at: u64, words: &[u32]| {
            for (i, &w) in words.iter().enumerate() {
                mem.write_u32(at + 4 * i as u64, w).unwrap();
            }
        };
        // A: x1 += 1; b B.  B: x0 += k; cmp x1, #3; b.ne A; brk #id.
        words(
            pa_a,
            &[
                asm::add_imm(true, 1, 1, 1, false),
                asm::b((va_b - va_a - 4) as i64),
            ],
        );
        let b_code = |k: u32, id: u32| {
            [
                asm::add_imm(true, 0, 0, k, false),
                0xf100_0c3f, // subs xzr, x1, #3
                asm::b_cond(asm::NE, va_a as i64 - (va_b + 8) as i64),
                asm::brk(id),
            ]
        };
        words(pa_b1, &b_code(1, 1));
        words(pa_b2, &b_code(10, 2));
        // Two address spaces' tables, each a frame per level.
        let tables = |root: u64| [root, root + 0x1000, root + 0x2000, root + 0x3000];
        let (t1, t2) = (tables(RAM + 0x8_0000), tables(RAM + 0x9_0000));
        let leaf_slot = |t: [u64; 4], va: u64| t[3] + ((va >> 12) & 0x1ff) * 8;
        // A page: valid, AF, AP = EL0 and EL1 read/write, executable at EL0,
        // non-global unless `global`.
        let leaf = |pa: u64, global: bool| pa | 3 | 1 << 10 | 1 << 6 | (!global as u64) << 11;
        for (t, b) in [(t1, pa_b1), (t2, pa_b2)] {
            for level in 0..3 {
                let shift = 39 - 9 * level;
                mem.write_u64(t[level] + ((va_a >> shift) & 0x1ff) * 8, t[level + 1] | 3)
                    .unwrap();
            }
            mem.write_u64(leaf_slot(t, va_a), leaf(pa_a, false))
                .unwrap();
            mem.write_u64(leaf_slot(t, va_b), leaf(b, false)).unwrap();
        }
        let mut cpu = Cpu::new(mem.clone());
        let mut cache = CodeCache::new(1 << 20).unwrap();
        cpu.state.mmu = MmuRegs {
            sctlr_el1: 1,
            tcr_el1: 16, // T0SZ 16, TG0 4 KiB, ASIDs in TTBR0
            ..Default::default()
        };
        // What an MSR to TTBR0_EL1 does.
        let ttbr0 = |cpu: &mut Cpu, t: [u64; 4], asid: u64| {
            cpu.state.mmu.ttbr0_el1 = t[0] | asid << 48;
            cpu.context_changed();
            cpu.flush_low();
        };
        let run = |cpu: &mut Cpu, cache: &mut CodeCache| {
            cpu.state.pstate = 0; // EL0t
            cpu.state.x[0] = 0;
            cpu.state.x[1] = 0;
            cpu.state.pc = va_a;
            let stop = cpu.run(cache);
            (cpu.state.x[0], stop)
        };
        ttbr0(&mut cpu, t1, 1);
        assert_eq!(run(&mut cpu, &mut cache), (3, Stop::Brk(1)));
        assert_eq!(run(&mut cpu, &mut cache), (3, Stop::Brk(1)), "chained");
        ttbr0(&mut cpu, t2, 2);
        assert_eq!(
            run(&mut cpu, &mut cache),
            (30, Stop::Brk(2)),
            "another address space"
        );
        ttbr0(&mut cpu, t1, 1);
        assert_eq!(run(&mut cpu, &mut cache), (3, Stop::Brk(1)), "back");
        // Remapped, with TLBI VAE1 for the address space.
        mem.write_u64(leaf_slot(t1, va_b), leaf(pa_b2, false))
            .unwrap();
        cpu.flush_va(va_b, Some(1));
        assert_eq!(run(&mut cpu, &mut cache), (30, Stop::Brk(2)), "remapped");
        // Rewritten, with IC IVAU.
        words(pa_b2, &b_code(100, 3));
        cpu.apply(Remote::CodePage(pa_b2), &mut cache, false);
        assert_eq!(run(&mut cpu, &mut cache), (300, Stop::Brk(3)), "rewritten");
        // A global mapping, remapped with a TLBI VAE1 for another address
        // space, which reaches it all the same.
        mem.write_u64(leaf_slot(t1, va_b), leaf(pa_b1, true))
            .unwrap();
        cpu.flush_va(va_b, Some(1));
        assert_eq!(run(&mut cpu, &mut cache), (3, Stop::Brk(1)), "global");
        mem.write_u64(leaf_slot(t1, va_b), leaf(pa_b2, true))
            .unwrap();
        cpu.flush_va(va_b, Some(2));
        assert_eq!(
            run(&mut cpu, &mut cache),
            (300, Stop::Brk(3)),
            "global, remapped"
        );
    }

    /// A TLBI for an address space this CPU does not run is posted without a
    /// kick. Its jump-cache entries and chains of that space outlive the
    /// switch back to it, which may happen inside translated code: the
    /// switch asks for the dispatcher, which applies the operation first.
    #[test]
    fn switching_to_an_address_space_with_a_tlbi_posted_leaves_translated_code() {
        use crate_core::memory::{HeapRam, RamBlock};
        let block: Arc<dyn RamBlock> = Arc::new(HeapRam::new(0x1_0000).unwrap());
        let mem = Arc::new(GuestMemory::new(vec![(0x4000_0000, block)]).unwrap());
        let mut cpu = Cpu::new(mem);
        let smp = Smp::new(2, Arc::new(crate_core::run::RunControl::new()));
        smp.attach(0, &mut *cpu.state);
        cpu.smp = &smp as *const Smp;
        cpu.state.mmu.sctlr_el1 = 1;
        let mut switch = |asid: u64| {
            cpu.state.exit_request().store(0, Ordering::Relaxed);
            cpu.state.mmu.ttbr0_el1 = 0x4000_0000 | asid << 48;
            cpu.context_changed();
            cpu.state.exit_request().load(Ordering::Relaxed) != 0
        };
        assert!(!switch(1));
        assert!(!switch(2));
        smp.broadcast(1, Remote::FlushVa(0x5000, Some(1), true));
        assert!(switch(1), "a TLBI waits for this CPU");
        assert_eq!(smp.take(0).len(), 1);
        assert!(!switch(2));
        assert!(!switch(1), "applied");
        // A code operation waits for a context synchronization, not this.
        smp.note_code(0x4000_0000);
        smp.broadcast(1, Remote::CodePage(0x4000_0000));
        assert!(!switch(2));
        cpu.smp = std::ptr::null();
    }

    /// EL0 code that rewrites its page: only the block whose words changed is
    /// made again, the branches patched to it from its page's other blocks
    /// (a plain and a conditional one) and from another page lead to the new
    /// one, and nothing else is looked up or translated.
    #[test]
    fn a_rewritten_page_keeps_the_blocks_that_did_not_change() {
        use crate::asm;
        use crate_core::memory::{HeapRam, RamBlock};
        const RAM: u64 = 0x4000_0000;
        let block: Arc<dyn RamBlock> = Arc::new(HeapRam::new(0x10_0000).unwrap());
        let mem = Arc::new(GuestMemory::new(vec![(RAM, block)]).unwrap());
        let words = |at: u64, words: &[u32]| {
            for (i, &w) in words.iter().enumerate() {
                mem.write_u32(at + 4 * i as u64, w).unwrap();
            }
        };
        let add = |k: u32| asm::add_imm(true, 0, 0, k, false);
        // Page P: A (cbz x1 -> B, else falls to b B), B (+= k; b C), C (+= 100; brk 1).
        // Page Q: D (b B), E (b C).
        let (p, q) = (RAM + 0x1000, RAM + 0x2000);
        let cbz_x1 = |delta: u32| 0xb400_0001 | (delta / 4) << 5;
        words(p, &[add(1), cbz_x1(0xfc), asm::b(0xf8)]);
        let b = |k: u32| words(p + 0x100, &[add(k), asm::b(0xfc)]);
        b(10);
        words(p + 0x200, &[add(100), asm::brk(1)]);
        words(q, &[asm::b(-0xf00), asm::brk(9)]);
        words(q + 0x40, &[asm::b(-0xe40), asm::brk(9)]);
        let mut cpu = Cpu::new(mem.clone());
        let mut cache = CodeCache::new(1 << 20).unwrap();
        let run = |cpu: &mut Cpu, cache: &mut CodeCache, pc: u64, x1: u64| {
            cpu.state.pstate = 0; // EL0t
            cpu.state.x[0] = 0;
            cpu.state.x[1] = x1;
            cpu.state.pc = pc;
            assert_eq!(cpu.run(cache), Stop::Brk(1));
            cpu.state.x[0]
        };
        let all = |cpu: &mut Cpu, cache: &mut CodeCache| {
            (0..3)
                .map(|_| {
                    [
                        run(cpu, cache, p, 0),
                        run(cpu, cache, p, 1),
                        run(cpu, cache, q, 0),
                        run(cpu, cache, q + 0x40, 0),
                    ]
                })
                .next_back()
                .unwrap()
        };
        assert_eq!(all(&mut cpu, &mut cache), [111, 111, 110, 100]);
        // The first time the page's code goes whole.
        b(20);
        cpu.apply(Remote::CodePage(p), &mut cache, false);
        assert!(cache.churn.entries >= 3);
        assert_eq!(all(&mut cpu, &mut cache), [121, 121, 120, 100]);
        for k in 3..40u64 {
            let before = (cpu.counters.translated, cache.churn);
            b(k as u32 * 10);
            cpu.apply(Remote::CodePage(p), &mut cache, false);
            assert_eq!(cache.churn.entries - before.1.entries, 1, "B alone");
            assert!(cache.churn.kept - before.1.kept >= 2, "A and C stay");
            let sum = k * 10;
            assert_eq!(
                all(&mut cpu, &mut cache),
                [101 + sum, 101 + sum, 100 + sum, 100]
            );
            assert_eq!(cpu.counters.translated - before.0, 1, "B again");
        }
        // Written back before the invalidation, or data in the page: nothing goes.
        let before = (cpu.counters.translated, cache.churn);
        b(7);
        b(390);
        words(p + 0x800, &[0x1234_5678]);
        cpu.apply(Remote::CodePage(p), &mut cache, false);
        assert_eq!(cache.churn.entries, before.1.entries);
        assert_eq!(all(&mut cpu, &mut cache), [491, 491, 490, 100]);
        assert_eq!(cpu.counters.translated, before.0);
        // Asked for its code to be made another way, all goes.
        cpu.apply(Remote::CodePage(p | DROP_ALL), &mut cache, false);
        assert!(!cache.has_code(p));
        assert_eq!(all(&mut cpu, &mut cache), [491, 491, 490, 100]);
        // And the cache emptied in between.
        b(1);
        cpu.apply(Remote::CodePage(p), &mut cache, false);
        assert_eq!(all(&mut cpu, &mut cache), [102, 102, 101, 100]);
        cache.reset();
        cpu.forget_emptied_cache(&cache);
        b(2);
        cpu.apply(Remote::CodePage(p), &mut cache, false);
        assert_eq!(all(&mut cpu, &mut cache), [103, 103, 102, 100]);
    }

    /// A TLBI of one page with code, and dropped code, take only the
    /// jump-cache entries and chains that lead there; those of other pages
    /// stay (the address space keeps its context number).
    #[test]
    fn el0_page_tags_name_their_page() {
        for ctx in [1u16, 2, 0x1234, CONTEXTS - 1] {
            for pc in [0x40_0000u64, 0x0000_ffff_f7e1_2ffc, 0xffff_8000_0001_0004] {
                assert_eq!(Cpu::el0_page_of(pc ^ el0_jc_key(ctx)), pc >> 12);
            }
        }
        let mut p = PageCode::default();
        for i in 0..100_000usize {
            p.push(i % 700);
        }
        assert!(p.idx.len() < 3000, "bounded: {}", p.idx.len());
        assert!((0..700).all(|i| p.idx.contains(&i)));
    }

    /// Dropping one page's code empties the jump caches, but not the guarded
    /// chains into other pages: a TLBI of such a page must still reach them.
    /// (The pages with code in the jump cache were forgotten with its
    /// entries, so after any IC IVAU a page unmapped and mapped again kept
    /// running its old code through the chains into it.)
    #[test]
    fn a_tlbi_after_dropped_code_reaches_the_chains_into_its_page() {
        use crate::asm;
        use crate_core::memory::{HeapRam, RamBlock};
        const RAM: u64 = 0x4000_0000;
        let block: Arc<dyn RamBlock> = Arc::new(HeapRam::new(0x10_0000).unwrap());
        let mem = Arc::new(GuestMemory::new(vec![(RAM, block)]).unwrap());
        let (va_a, va_b, va_c) = (0x10_0000u64, 0x10_3000u64, 0x10_5000u64);
        let (pa_a, pa_b1, pa_b2, pa_c) = (RAM + 0x1000, RAM + 0x2000, RAM + 0x3000, RAM + 0x4000);
        let words = |at: u64, words: &[u32]| {
            for (i, &w) in words.iter().enumerate() {
                mem.write_u32(at + 4 * i as u64, w).unwrap();
            }
        };
        // A: x1 += 1; b B.  B: x0 += k; cmp x1, #3; b.ne A; brk #id.  C: brk #7.
        words(
            pa_a,
            &[
                asm::add_imm(true, 1, 1, 1, false),
                asm::b((va_b - va_a - 4) as i64),
            ],
        );
        let b_code = |k: u32, id: u32| {
            [
                asm::add_imm(true, 0, 0, k, false),
                0xf100_0c3f, // subs xzr, x1, #3
                asm::b_cond(asm::NE, va_a as i64 - (va_b + 8) as i64),
                asm::brk(id),
            ]
        };
        words(pa_b1, &b_code(1, 1));
        words(pa_b2, &b_code(10, 2));
        words(pa_c, &[asm::brk(7)]);
        let t = [0u64, 1, 2, 3].map(|i| RAM + 0x8_0000 + i * 0x1000);
        for level in 0..3 {
            let shift = 39 - 9 * level;
            mem.write_u64(t[level] + ((va_a >> shift) & 0x1ff) * 8, t[level + 1] | 3)
                .unwrap();
        }
        let leaf = |va: u64, pa: u64| {
            mem.write_u64(
                t[3] + ((va >> 12) & 0x1ff) * 8,
                pa | 3 | 1 << 10 | 1 << 6 | 1 << 11,
            )
            .unwrap()
        };
        leaf(va_a, pa_a);
        leaf(va_b, pa_b1);
        leaf(va_c, pa_c);
        let mut cpu = Cpu::new(mem.clone());
        let mut cache = CodeCache::new(1 << 20).unwrap();
        cpu.state.mmu = MmuRegs {
            sctlr_el1: 1,
            tcr_el1: 16,
            ttbr0_el1: t[0] | 1 << 48,
            ..Default::default()
        };
        cpu.context_changed();
        cpu.flush_low();
        let run = |cpu: &mut Cpu, cache: &mut CodeCache, pc: u64| {
            cpu.state.pstate = 0; // EL0t
            cpu.state.x[0] = 0;
            cpu.state.x[1] = 0;
            cpu.state.pc = pc;
            let stop = cpu.run(cache);
            (cpu.state.x[0], stop)
        };
        for _ in 0..3 {
            assert_eq!(run(&mut cpu, &mut cache, va_a), (3, Stop::Brk(1)));
            assert_eq!(run(&mut cpu, &mut cache, va_c), (0, Stop::Brk(7)));
        }
        // An unrelated page's code goes (IC IVAU)...
        cpu.apply(Remote::CodePage(pa_c), &mut cache, false);
        // ...then B's page is another one, with TLBI VAE1.
        leaf(va_b, pa_b2);
        let key = cpu.state.jc_key[0];
        cpu.apply(Remote::FlushVa(va_b, Some(1), true), &mut cache, false);
        assert_eq!(run(&mut cpu, &mut cache, va_a), (30, Stop::Brk(2)));
        // (Exactly them: the address space's other entries and chains stay.)
        assert_eq!(cpu.state.jc_key[0] == key, exact_drop());
        // The same without the code cache at hand, and back and forth.
        cpu.apply(Remote::CodePage(pa_c), &mut cache, false);
        leaf(va_b, pa_b1);
        cpu.flush_va(va_b, Some(1));
        assert_eq!(run(&mut cpu, &mut cache, va_a), (3, Stop::Brk(1)));
        for _ in 0..3 {
            for (pa, want) in [(pa_b2, (30, Stop::Brk(2))), (pa_b1, (3, Stop::Brk(1)))] {
                leaf(va_b, pa);
                cpu.apply(Remote::FlushVa(va_b, Some(1), true), &mut cache, false);
                for _ in 0..2 {
                    assert_eq!(run(&mut cpu, &mut cache, va_a), want);
                    assert_eq!(run(&mut cpu, &mut cache, va_c), (0, Stop::Brk(7)));
                }
            }
        }
    }

    /// The block of a fetch abort that finds the code cache full empties it,
    /// as a translation does, and the jump caches must forget their entries
    /// then too: the next blocks are written where the old ones were, so a
    /// stale entry sends an indirect branch into another block. (New
    /// processes paging their code in after Claude Code was killed in a guest
    /// made many such blocks, and the CPUs ran into the middle of others.)
    #[test]
    fn a_fetch_abort_that_empties_the_cache_empties_the_jump_caches() {
        use crate::asm;
        use crate_core::memory::{HeapRam, RamBlock};
        const RAM: u64 = 0x4000_0000;
        let block: Arc<dyn RamBlock> = Arc::new(HeapRam::new(0x10_0000).unwrap());
        let mem = Arc::new(GuestMemory::new(vec![(RAM, block)]).unwrap());
        // A: x0 += 1; brk #1.  B: br x2, to A through the jump cache.
        let (a, b) = (RAM + 0x1000, RAM + 0x2000);
        mem.write_u32(a, asm::add_imm(true, 0, 0, 1, false))
            .unwrap();
        mem.write_u32(a + 4, asm::brk(1)).unwrap();
        mem.write_u32(b, asm::br(2)).unwrap();
        let mut cpu = Cpu::new(mem);
        // The fast paths, whatever the environment says: only they use the
        // jump caches.
        let mut cache = CodeCache::with_mode(1 << 16, true).unwrap();
        cpu.state.pstate = 0b0101; // EL1h, the MMU off
        let run = |cpu: &mut Cpu, cache: &mut CodeCache, pc: u64| {
            cpu.state.x[0] = 0;
            cpu.state.x[2] = a;
            cpu.state.pc = pc;
            let stop = cpu.run(cache);
            (cpu.state.x[0], stop)
        };
        // A first, the first block after the stubs; then B reaches it.
        assert_eq!(run(&mut cpu, &mut cache, a), (1, Stop::Brk(1)));
        assert_eq!(run(&mut cpu, &mut cache, b), (1, Stop::Brk(1)));
        // Fetches from outside RAM until one's block finds the cache full: the
        // block made once it is emptied is the first after the stubs, at A's
        // old address.
        for _ in 0..1 << 16 {
            if cache.epoch() != 0 {
                break;
            }
            assert_eq!(run(&mut cpu, &mut cache, 0x1000_0000).1, Stop::Exception);
        }
        assert_eq!(
            cache.epoch(),
            1,
            "the fetch aborts' blocks filled the cache"
        );
        assert_eq!(run(&mut cpu, &mut cache, b), (1, Stop::Brk(1)));
    }

    /// With a 16 KiB granule, one miss fills every 4 KiB piece of the page,
    /// and a TLBI of any piece drops them all, with no block to look for.
    #[test]
    fn a_16k_page_fills_and_drops_all_its_pieces() {
        use crate_core::memory::{HeapRam, RamBlock};
        const RAM: u64 = 0x4000_0000;
        let block: Arc<dyn RamBlock> = Arc::new(HeapRam::new(0x40_0000).unwrap());
        let mem = Arc::new(GuestMemory::new(vec![(RAM, block)]).unwrap());
        // T0SZ 17 (47 bits) with 16 KiB pages: three levels of 11 bits.
        let (l1, l2, l3) = (RAM + 0x10_0000, RAM + 0x10_4000, RAM + 0x10_8000);
        let va = 0x40_0000u64;
        let pa = RAM + 0x20_0000;
        mem.write_u64(l1 + ((va >> 36) & 0x7ff) * 8, l2 | 3)
            .unwrap();
        mem.write_u64(l2 + ((va >> 25) & 0x7ff) * 8, l3 | 3)
            .unwrap();
        mem.write_u64(l3 + ((va >> 14) & 0x7ff) * 8, pa | 3 | 1 << 10)
            .unwrap();
        mem.write_u64(pa + 0x2008, 0x1234_5678).unwrap();
        let mut cpu = Cpu::new(mem);
        cpu.state.pstate = 0b0101; // EL1h
        cpu.state.mmu = MmuRegs {
            sctlr_el1: 1,
            ttbr0_el1: l1,
            tcr_el1: 17 | 0b10 << 14, // TG0 16 KiB
            ..Default::default()
        };
        cpu.state.x[1] = va + 0x2008;
        // LDR x5, [x1]
        cpu.memory_access(0xf940_0025, 0).unwrap();
        assert_eq!(cpu.state.x[5], 0x1234_5678);
        let t = tlb_index(1, TlbKind::Load);
        for piece in 0..4 {
            assert!(holds(&cpu, t, va + piece * 0x1000), "piece {piece} filled");
        }
        assert!(cpu.tlbs.large[t][0].idx.is_empty(), "a page is no block");
        cpu.flush_va(va + 0x3000, None);
        for piece in 0..4 {
            assert!(
                !holds(&cpu, t, va + piece * 0x1000),
                "piece {piece} dropped"
            );
        }
    }

    #[test]
    fn misaligned_load_crossing_a_page_reads_both_frames() {
        let (mut cpu, va, pa_a, pa_b) = two_page_cpu();
        // Eight bytes at va+0xffc: four in page A, four in page B.
        cpu.mem
            .write(pa_a + 0xffc, &[0x11, 0x22, 0x33, 0x44])
            .unwrap();
        cpu.mem.write(pa_b, &[0x55, 0x66, 0x77, 0x88]).unwrap();
        cpu.state.x[1] = va + 0xffc;
        // LDR x5, [x1]
        cpu.memory_access(0xf940_0025, 0).unwrap();
        assert_eq!(cpu.state.x[5], 0x8877_6655_4433_2211);
    }

    #[test]
    fn detects_unprivileged_accesses() {
        use crate::decode::{self, Op};
        // STTR x0, [x1] and LDTR x2, [x1] are unprivileged; STUR/LDR/register-
        // offset forms are not.
        let unpriv = |w| matches!(decode::decode(w, 0), Op::Memory(m) if m.unprivileged);
        assert!(unpriv(0xf8000820)); // sttr x0, [x1]
        assert!(unpriv(0xf8400822)); // ldtr x2, [x1]
        assert!(!unpriv(0xf8000020)); // stur x0, [x1]
        assert!(!unpriv(0xf9000020)); // str x0, [x1] (unsigned offset)
        assert!(!unpriv(0xf8206820)); // str x0, [x1, x0] (register offset)
    }

    #[test]
    fn unprivileged_store_is_checked_at_el0() {
        // two_page_cpu maps its pages AP=00: EL1 read/write, EL0 no access.
        let (mut cpu, va, _pa_a, _pa_b) = two_page_cpu();
        cpu.state.x[1] = va;
        cpu.state.x[0] = 0x1234;
        // A normal store runs at EL1 and succeeds.
        assert!(cpu.memory_access(0xf9000020, 0).is_ok(), "str at EL1");
        // STTR is unprivileged -- the same page is forbidden at EL0.
        let err = cpu.memory_access(0xf8000820, 0).unwrap_err();
        assert_eq!(err.fsc & 0x3c, 0x0c, "STTR takes a permission fault at EL0");
    }

    #[test]
    fn misaligned_store_crossing_a_page_writes_both_frames() {
        let (mut cpu, va, pa_a, pa_b) = two_page_cpu();
        cpu.state.x[1] = va + 0xffc;
        cpu.state.x[7] = 0xaabb_ccdd_eeff_0011;
        // STR x7, [x1]
        cpu.memory_access(0xf900_0027, 0).unwrap();
        let (mut a, mut b) = ([0u8; 4], [0u8; 4]);
        cpu.mem.read(pa_a + 0xffc, &mut a).unwrap();
        cpu.mem.read(pa_b, &mut b).unwrap();
        assert_eq!(a, [0x11, 0x00, 0xff, 0xee]);
        assert_eq!(b, [0xdd, 0xcc, 0xbb, 0xaa]);
    }

    #[test]
    fn window_pages_load_store_and_fill_the_tlb_until_unmapped() {
        use crate_core::memory::{HeapRam, RamBlock};
        use crate_core::window::HostWindow;
        const RAM: u64 = 0x4000_0000;
        const WINDOW: u64 = 0xe_0000_0000;
        let block: Arc<dyn RamBlock> = Arc::new(HeapRam::new(0x20_0000).unwrap());
        let window = HostWindow::new(WINDOW, 0x10_0000).unwrap();
        let mem =
            Arc::new(GuestMemory::with_windows(vec![(RAM, block)], vec![window.clone()]).unwrap());
        let (l0, l1, l2, l3) = (RAM + 0x1000, RAM + 0x2000, RAM + 0x3000, RAM + 0x4000);
        let va = 0x4_0000u64;
        let pa = WINDOW + 0x3000;
        mem.write_u64(l0 + ((va >> 39) & 0x1ff) * 8, l1 | 3)
            .unwrap();
        mem.write_u64(l1 + ((va >> 30) & 0x1ff) * 8, l2 | 3)
            .unwrap();
        mem.write_u64(l2 + ((va >> 21) & 0x1ff) * 8, l3 | 3)
            .unwrap();
        mem.write_u64(l3 + ((va >> 12) & 0x1ff) * 8, pa | 3 | (1 << 10))
            .unwrap();
        let mut host = vec![0u64; 512];
        host[0] = 0x1234_5678;
        // SAFETY: the vector outlives every access below.
        unsafe {
            window
                .map(0x3000, host.as_mut_ptr().cast(), 0x1000)
                .unwrap()
        };

        let mut cpu = Cpu::new(mem);
        cpu.state.pstate = 0b0101; // EL1h
        cpu.state.mmu = MmuRegs {
            sctlr_el1: 1,
            ttbr0_el1: l0,
            tcr_el1: 16,
            ..Default::default()
        };
        cpu.state.x[1] = va;
        // LDR x5, [x1]: the host memory, and the TLB now points there.
        cpu.memory_access(0xf940_0025, 0).unwrap();
        assert_eq!(cpu.state.x[5], 0x1234_5678);
        let i = TlbEntry::index(0, va);
        assert_eq!(cpu.state.tlb[0].entries[i].tag, va >> 12);
        let through = cpu.state.tlb[0].entries[i].delta.wrapping_add(va);
        assert_eq!(through, host.as_ptr() as u64);
        // STR x7, [x1, #8], and LDAR x6, [x1] (the ordered path).
        cpu.state.x[7] = 0xfeed;
        cpu.memory_access(0xf900_0427, 0).unwrap();
        assert_eq!(host[1], 0xfeed);
        cpu.memory_access(0xc8df_fc26, 0).unwrap();
        assert_eq!(cpu.state.x[6], 0x1234_5678);

        // Unmapped: the posted flush empties the TLB, and the page is no
        // longer memory (with no board, an external abort).
        assert!(window.unmap(0x3000).unwrap().settled());
        cpu.flush_all();
        assert_eq!(cpu.state.tlb[0].entries[i].tag, TLB_INVALID);
        let fault = cpu.memory_access(0xf940_0025, 0).unwrap_err();
        assert_eq!(fault.fsc, 0x10);
    }

    #[test]
    fn tlb_fill_and_flush_by_address() {
        let (mut cpu, va, pa_a, _) = two_page_cpu();
        cpu.mem.write_u64(pa_a + 8, 0x55).unwrap();
        cpu.state.x[1] = va;
        // LDR x5, [x1, #8] fills the EL1 load TLB for the page.
        cpu.memory_access(0xf940_0425, 0).unwrap();
        let i = TlbEntry::index(0, va);
        assert_eq!(cpu.state.tlb[0].entries[i].tag, va >> 12);
        let host = cpu.state.tlb[0].entries[i].delta.wrapping_add(va + 8);
        // SAFETY: the host address of guest RAM the test owns.
        assert_eq!(unsafe { *(host as *const u64) }, 0x55);
        cpu.flush_va(va + 0x123, None);
        assert_eq!(cpu.state.tlb[0].entries[i].tag, TLB_INVALID);
    }

    /// TCR_EL1.TBI0 (Linux sets it for user space): a load through a tagged
    /// pointer reads the page of the untagged one, and keeps doing so after
    /// a remap and a TLBI of the page (no software-TLB entry under the
    /// tagged address that the TLBI could miss). Without TBI0 it faults.
    #[test]
    fn a_tagged_pointer_loads_with_tbi0_and_sees_a_remap_after_a_tlbi() {
        let (mut cpu, va, pa_a, pa_b) = two_page_cpu();
        cpu.mem.write_u64(pa_a + 8, 0xa).unwrap();
        cpu.mem.write_u64(pa_b + 8, 0xb).unwrap();
        let tagged = va | 0x5a << 56;
        cpu.state.x[1] = tagged;
        // LDR x5, [x1, #8], no TBI0: bits 63..48 must be clear.
        let fault = cpu.memory_access(0xf940_0425, 0).unwrap_err();
        assert_eq!(fault.fsc & 0x3c, 0x04, "a translation fault");
        cpu.state.mmu.tcr_el1 |= 1 << 37; // TBI0
        cpu.flush_all();
        for _ in 0..2 {
            cpu.memory_access(0xf940_0425, 0).unwrap();
            assert_eq!(cpu.state.x[5], 0xa);
        }
        for t in 0..4 {
            assert!(
                cpu.state.tlb[t]
                    .entries
                    .iter()
                    .all(|e| e.tag == TLB_INVALID || e.tag != tagged >> 12),
                "no entry under the tagged page"
            );
        }
        // Point the page at the other frame and invalidate it by its VA.
        let l3 = 0x4000_0000 + 0x10_3000u64;
        cpu.mem
            .write_u64(l3 + ((va >> 12) & 0x1ff) * 8, pa_b | 3 | (1 << 10))
            .unwrap();
        cpu.flush_va(va, None);
        cpu.memory_access(0xf940_0425, 0).unwrap();
        assert_eq!(cpu.state.x[5], 0xb, "the remapped page through the tag");
        // The untagged pointer fills the TLB as before.
        cpu.state.x[1] = va;
        cpu.memory_access(0xf940_0425, 0).unwrap();
        assert_eq!(cpu.state.x[5], 0xb);
        let i = TlbEntry::index(0, va);
        assert_eq!(cpu.state.tlb[0].entries[i].tag, va >> 12);
    }
}

/// Fastmem (see `fastmem`) against the guest's tables: loads and stores
/// through the windows, the faults they turn into, TLB maintenance, address
/// spaces, and addresses that try to leave the window.
#[cfg(all(test, target_os = "linux"))]
mod fastmem_tests {
    use super::*;
    use crate::asm;
    use crate_core::memory::RamBlock;

    const RAM: u64 = 0x4000_0000;
    const CODE: u64 = 0x40_0000;
    const D1: u64 = 0x10_0000;
    const D2: u64 = 0x10_1000;
    const TOP: u64 = 0x7f_ffff_f000;
    const BLOCK: u64 = 0x60_0000;
    const RW: u64 = 1 << 6;
    const RO: u64 = 3 << 6;

    /// Guest page tables (T0SZ 25: three levels from level 1), allocated
    /// from guest RAM upwards of `next`.
    struct Tables {
        mem: Arc<GuestMemory>,
        root: u64,
        next: u64,
    }

    impl Tables {
        fn new(mem: &Arc<GuestMemory>, at: u64) -> Self {
            Tables {
                mem: mem.clone(),
                root: at,
                next: at + 0x1000,
            }
        }

        fn table(&mut self, slot: u64) -> u64 {
            let d = self.mem.read_u64(slot).unwrap();
            if d & 3 == 3 {
                return d & 0x0000_ffff_ffff_f000;
            }
            let t = self.next;
            self.next += 0x1000;
            self.mem.fill(t, 0x1000, 0).unwrap();
            self.mem.write_u64(slot, t | 3).unwrap();
            t
        }

        /// A 4 KiB page: AF, `ap`, not global.
        fn page(&mut self, va: u64, pa: u64, ap: u64) {
            let l1 = self.root + ((va >> 30) & 0x1ff) * 8;
            let l2t = self.table(l1);
            let l3t = self.table(l2t + ((va >> 21) & 0x1ff) * 8);
            let d = if pa == 0 {
                0
            } else {
                pa | 3 | 1 << 10 | 1 << 11 | ap
            };
            self.mem
                .write_u64(l3t + ((va >> 12) & 0x1ff) * 8, d)
                .unwrap();
        }

        /// A 2 MiB block at level 2.
        fn block(&mut self, va: u64, pa: u64, ap: u64) {
            let l2t = self.table(self.root + ((va >> 30) & 0x1ff) * 8);
            let d = pa | 1 | 1 << 10 | 1 << 11 | ap;
            self.mem
                .write_u64(l2t + ((va >> 21) & 0x1ff) * 8, d)
                .unwrap();
        }
    }

    struct Machine {
        cpu: Box<Cpu>,
        cache: CodeCache,
        mem: Arc<GuestMemory>,
    }

    impl Machine {
        fn switch(&mut self, t: &Tables, asid: u64) {
            self.cpu.state.mmu.ttbr0_el1 = t.root | asid << 48;
            self.cpu.context_changed();
            self.cpu.flush_low();
        }

        /// Runs the program at `off` in the code page with x1, x2.
        fn run(&mut self, off: u64, x1: u64, x2: u64) -> (Stop, u64) {
            let cpu = &mut self.cpu;
            cpu.state.pstate = 0; // EL0t
            cpu.state.x[0] = 0;
            cpu.state.x[1] = x1;
            cpu.state.x[2] = x2;
            cpu.state.pc = CODE + off;
            let stop = cpu.run(&mut self.cache);
            (stop, cpu.state.x[0])
        }

        fn stats(&self) -> crate::fastmem::FmStats {
            self.cpu.fm.as_ref().unwrap().stats
        }
    }

    fn machine() -> (Machine, Tables, Tables) {
        machine_with(12)
    }

    /// The test machine, its windows made of host pages of 2^`hshift`
    /// bytes (14: iOS's 16 KiB pages, emulated on a 4 KiB host).
    fn machine_with(hshift: u32) -> (Machine, Tables, Tables) {
        let ram = crate_host::ram::MemfdRam::new(0x100_0000).unwrap();
        let block: Arc<dyn RamBlock> = Arc::new(ram);
        let mem = Arc::new(GuestMemory::new(vec![(RAM, block)]).unwrap());
        let code: [(u64, &[u32]); 11] = [
            (0x000, &[asm::ldr_imm(3, 0, 1, 0), asm::brk(1)]),
            (
                0x010,
                &[
                    asm::str_imm(3, 2, 1, 8),
                    asm::ldr_imm(3, 0, 1, 8),
                    asm::brk(2),
                ],
            ),
            (
                0x020,
                &[
                    asm::ldp(3, 4, 1, 16),
                    asm::add_reg(true, 0, 3, 4, asm::LSL, 0),
                    asm::brk(3),
                ],
            ),
            (
                0x040,
                &[
                    asm::ldr_imm(3, 3, 1, 0),
                    asm::ldr_imm(3, 4, 1, 8),
                    asm::str_imm(3, 4, 1, 24),
                    asm::add_reg(true, 0, 3, 4, asm::LSL, 0),
                    asm::brk(4),
                ],
            ),
            // LDXR x0, [x1]; STXR w3, x2, [x1]; mov x0... (x0 = old value)
            (0x060, &[0xc85f_7c20, 0xc803_7c22, asm::brk(5)]),
            // DC ZVA, x1
            (0x070, &[0xd50b_7421, asm::brk(6)]),
            // LDUR x0, [x1, #-8]
            (0x080, &[0xf85f_8020, asm::brk(7)]),
            // LDR x0, [x1, x2]
            (0x090, &[0xf862_6820, asm::brk(8)]),
            // STR x2, [x1]
            (0x0a0, &[asm::str_imm(3, 2, 1, 0), asm::brk(9)]),
            // CMP x2, #0; LDR x0, [x1]; CSET x4, EQ: the guest's flags live
            // across the access (its check must not touch the host's).
            (
                0x0b0,
                &[
                    0xf100_005f,
                    asm::ldr_imm(3, 0, 1, 0),
                    0x9a9f_17e4,
                    asm::brk(10),
                ],
            ),
            // The same around a group: CMP x2, #0; LDR x0, [x1]; LDR x5,
            // [x1, #8]; CSET x4, EQ.
            (
                0x0c0,
                &[
                    0xf100_005f,
                    asm::ldr_imm(3, 0, 1, 0),
                    asm::ldr_imm(3, 5, 1, 8),
                    0x9a9f_17e4,
                    asm::brk(11),
                ],
            ),
        ];
        let code_pa = RAM + 0x10_0000;
        for (off, words) in code {
            for (i, &w) in words.iter().enumerate() {
                mem.write_u32(code_pa + off + 4 * i as u64, w).unwrap();
            }
        }
        let mut t1 = Tables::new(&mem, RAM + 0x1000);
        let mut t2 = Tables::new(&mem, RAM + 0x8_0000);
        for t in [&mut t1, &mut t2] {
            t.page(CODE, code_pa, RW);
        }
        t1.page(D1, RAM + 0x20_0000, RW);
        t1.page(D2, RAM + 0x20_1000, RO);
        t1.page(TOP, RAM + 0x20_2000, RW);
        t1.block(BLOCK, RAM + 0x40_0000, RW);
        t2.page(D1, RAM + 0x30_0000, RW);
        let mut cpu = Cpu::new(mem.clone());
        cpu.fm = crate::fastmem::Fastmem::create_with(&mem, hshift);
        // Every address space at once.
        let fm = cpu.fm.as_deref_mut().unwrap();
        fm.after = 0;
        fm.hot_need = 0;
        fm.max_maps = 0;
        fm.max_misses = 0;
        fm.small_pages = true;
        cpu.state.mmu = MmuRegs {
            sctlr_el1: 1 | 1 << 14, // the MMU, DC ZVA at EL0
            tcr_el1: 25 | 1 << 37,  // T0SZ 25, TG0 4 KiB, TBI0, ASIDs in TTBR0
            ..Default::default()
        };
        let cache = CodeCache::with_mode(1 << 20, true).unwrap();
        let mut m = Machine { cpu, cache, mem };
        m.switch(&t1, 1);
        (m, t1, t2)
    }

    const Q: u64 = 0x50_0000;

    /// 16 KiB host pages, 4 KiB guest pages: four guest pages that are one
    /// physically contiguous run become one host mapping; once one of them
    /// moves (TLBI), the host page is gone and never comes back as a whole.
    #[test]
    fn a_16k_host_page_maps_four_contiguous_guest_pages_at_once() {
        let (mut m, mut t1, _t2) = machine_with(14);
        for i in 0..4u64 {
            t1.page(Q + i * 0x1000, RAM + 0x60_0000 + i * 0x1000, RW);
            m.mem
                .write_u64(RAM + 0x60_0000 + i * 0x1000, 0x100 + i)
                .unwrap();
        }
        assert_eq!(m.run(0x000, Q, 0), (Stop::Brk(1), 0x100));
        let first = m.stats();
        assert_eq!(first.fault_maps, 1, "{first:?}");
        for i in 1..4u64 {
            assert_eq!(m.run(0x000, Q + i * 0x1000, 0), (Stop::Brk(1), 0x100 + i));
        }
        assert_eq!(
            m.stats().faults,
            first.faults,
            "one host page: no more faults"
        );
        assert_eq!(m.run(0x010, Q + 0x2000, 0x77), (Stop::Brk(2), 0x77));
        assert_eq!(m.mem.read_u64(RAM + 0x60_2008).unwrap(), 0x77);
        // One piece moves elsewhere: the host page goes, and the run is no
        // longer contiguous, so every piece takes the slow path, right.
        t1.page(Q + 0x3000, RAM + 0x70_0000, RW);
        m.mem.write_u64(RAM + 0x70_0000, 0xabc).unwrap();
        m.cpu.flush_va(Q + 0x3000, Some(1));
        assert_eq!(m.run(0x000, Q + 0x3000, 0), (Stop::Brk(1), 0xabc));
        assert_eq!(m.run(0x000, Q, 0), (Stop::Brk(1), 0x100));
        let s = m.stats();
        assert!(s.unmappable >= 1, "{s:?}");
        assert_eq!(s.fault_maps, first.fault_maps, "never mapped again: {s:?}");
    }

    /// 16 KiB host pages: scattered guest pages are never one mapping, and a
    /// run with one read-only page maps read-only for all four; every access
    /// still sees its own guest page, and the read-only one stays so.
    #[test]
    fn a_16k_host_page_of_scattered_or_mixed_guest_pages_is_never_mapped_wrongly() {
        let (mut m, mut t1, _t2) = machine_with(14);
        let s0 = Q + 0x1_0000;
        for (i, p) in [0x3000u64, 0x1000, 0x2000, 0x0000].into_iter().enumerate() {
            t1.page(s0 + i as u64 * 0x1000, RAM + 0x61_0000 + p, RW);
            m.mem
                .write_u64(RAM + 0x61_0000 + p, 0x200 + i as u64)
                .unwrap();
        }
        for i in 0..4u64 {
            assert_eq!(m.run(0x000, s0 + i * 0x1000, 0), (Stop::Brk(1), 0x200 + i));
        }
        let s = m.stats();
        assert_eq!(s.fault_maps, 0, "{s:?}");
        assert!(s.unmappable >= 4, "{s:?}");
        // Mixed: contiguous, the third page read-only.
        let x0 = Q + 0x2_0000;
        for i in 0..4u64 {
            let ap = if i == 2 { RO } else { RW };
            t1.page(x0 + i * 0x1000, RAM + 0x62_0000 + i * 0x1000, ap);
            m.mem
                .write_u64(RAM + 0x62_0000 + i * 0x1000, 0x300 + i)
                .unwrap();
        }
        for i in 0..4u64 {
            assert_eq!(m.run(0x000, x0 + i * 0x1000, 0), (Stop::Brk(1), 0x300 + i));
        }
        assert_eq!(m.stats().fault_maps, 1, "mapped read-only once");
        // A store to a writable piece: through the slow path, and seen.
        assert_eq!(m.run(0x0a0, x0, 0x55).0, Stop::Brk(9));
        assert_eq!(m.mem.read_u64(RAM + 0x62_0000).unwrap(), 0x55);
        assert_eq!(m.run(0x000, x0, 0), (Stop::Brk(1), 0x55));
        // The read-only piece: the guest's permission fault, nothing written.
        assert_eq!(m.run(0x0a0, x0 + 0x2000, 0x66).0, Stop::Exception);
        assert_eq!(m.mem.read_u64(RAM + 0x62_2000).unwrap(), 0x302);
    }

    /// EL0 code whose window accesses keep faulting on guest memory that is
    /// not RAM (a GPU blob or device page mapped into a process) is demoted:
    /// its code page is translated with the software TLB from the next
    /// dispatcher visit on, and faults no more.
    #[test]
    fn el0_code_that_keeps_faulting_on_memory_that_is_not_ram_is_demoted() {
        let (mut m, mut t1, _t2) = machine();
        const CODE2: u64 = 0x50_0000;
        const DEV: u64 = 0x10_8000;
        // A copy of the code page of the test's own (demotions are by
        // physical page, for every machine of the process).
        let code2 = RAM + 0xd3_0000;
        for i in (0..0x1000).step_by(4) {
            let w = m.mem.read_u32(RAM + 0x10_0000 + i).unwrap();
            m.mem.write_u32(code2 + i, w).unwrap();
        }
        t1.page(CODE2, code2, RW);
        t1.page(DEV, 0x1000_0000, RW); // below RAM: no RAM there
        m.switch(&t1, 1);
        let run2_at = |m: &mut Machine, off: u64, x1: u64| {
            m.cpu.state.pstate = 0;
            m.cpu.state.x[1] = x1;
            m.cpu.state.x[2] = 7;
            m.cpu.state.pc = CODE2 + off;
            let stop = m.cpu.run(&mut m.cache);
            (stop, m.cpu.state.x[0])
        };
        let run2 = |m: &mut Machine, x1: u64| run2_at(m, 0, x1);
        assert!(!crate::fastmem::demoted(code2));
        let need = crate::fastmem::demote_after() as u64;
        for _ in 0..need {
            // No board: the slow path's external abort.
            assert_eq!(run2(&mut m, DEV).0, Stop::Exception);
        }
        let s = m.stats();
        assert_eq!(s.not_ram, need, "{s:?}");
        m.mem.write_u64(RAM + 0x20_0000, 0x42).unwrap();
        assert_eq!(run2(&mut m, D1), (Stop::Brk(1), 0x42));
        assert!(crate::fastmem::demoted(code2));
        assert_eq!(m.stats().demoted, 1);
        for _ in 0..8 {
            assert_eq!(run2(&mut m, DEV).0, Stop::Exception);
        }
        assert_eq!(run2(&mut m, D1), (Stop::Brk(1), 0x42));
        let s2 = m.stats();
        assert_eq!(s2.faults, s.faults, "the software TLB now: {s2:?}");
        // Other blocks, also of its page, keep fastmem.
        assert!(!crate::fastmem::demoted(RAM + 0x10_0000));
        assert!(!crate::fastmem::demoted(code2 + 0x10));
        assert_eq!(run2_at(&mut m, 0x10, D1), (Stop::Brk(2), 7));
    }

    /// A block that keeps faulting on the same guest page for any reason
    /// (here a store to a read-only page: the guest's permission fault every
    /// time, like a GC write barrier or a guard page) is demoted after
    /// `REPEAT_PAGE` x `demote_after` redirects; its faults show by reason.
    #[test]
    fn el0_code_that_keeps_faulting_on_one_page_is_demoted() {
        let (mut m, mut t1, _t2) = machine();
        const CODE3: u64 = 0x51_0000;
        let code3 = RAM + 0xd4_0000;
        for i in (0..0x1000).step_by(4) {
            let w = m.mem.read_u32(RAM + 0x10_0000 + i).unwrap();
            m.mem.write_u32(code3 + i, w).unwrap();
        }
        t1.page(CODE3, code3, RW);
        m.switch(&t1, 1);
        let run3 = |m: &mut Machine| {
            m.cpu.state.pstate = 0;
            m.cpu.state.x[1] = D2; // read-only
            m.cpu.state.x[2] = 5;
            m.cpu.state.pc = CODE3 + 0xa0; // STR x2, [x1]
            m.cpu.run(&mut m.cache)
        };
        let need = crate::fastmem::demote_after();
        for _ in 0..REPEAT_PAGE * need {
            assert_eq!(run3(&mut m), Stop::Exception);
        }
        let s = m.stats();
        let perm = crate::fastmem::Redirect::Permission as usize;
        assert_eq!(s.why[perm], (REPEAT_PAGE * need) as u64, "{s:?}");
        assert!(m.cpu.fm.as_ref().unwrap().top.top(1).contains("permission"));
        assert_eq!(run3(&mut m), Stop::Exception);
        assert!(crate::fastmem::demoted(code3 + 0xa0));
        assert_eq!(m.stats().demoted, 1);
        for _ in 0..8 {
            assert_eq!(run3(&mut m), Stop::Exception);
        }
        assert_eq!(m.stats().faults, s.faults, "the software TLB now");
    }

    #[test]
    fn loads_and_stores_go_through_the_window() {
        let (mut m, _t1, _t2) = machine();
        m.mem.write_u64(RAM + 0x20_0000, 0x1111).unwrap();
        m.mem.write_u64(RAM + 0x20_0010, 5).unwrap();
        m.mem.write_u64(RAM + 0x20_0018, 7).unwrap();
        assert_eq!(m.run(0x000, D1, 0), (Stop::Brk(1), 0x1111));
        let first = m.stats();
        assert_eq!(first.fault_maps, 1, "{first:?}");
        assert_eq!(m.run(0x000, D1, 0), (Stop::Brk(1), 0x1111));
        assert_eq!(
            m.stats().faults,
            first.faults,
            "mapped: no fault the second time"
        );
        assert_eq!(m.run(0x010, D1, 0xabcd), (Stop::Brk(2), 0xabcd));
        assert_eq!(m.mem.read_u64(RAM + 0x20_0008).unwrap(), 0xabcd);
        assert_eq!(m.run(0x020, D1, 0), (Stop::Brk(3), 12));
        // A group: two loads and a store off x1.
        assert_eq!(m.run(0x040, D1, 0), (Stop::Brk(4), 0x1111 + 0xabcd));
        assert_eq!(m.mem.read_u64(RAM + 0x20_0018).unwrap(), 0xabcd);
        // Exclusives.
        assert_eq!(m.run(0x060, D1, 0x77), (Stop::Brk(5), 0x1111));
        assert_eq!(m.cpu.state.x[3], 0, "the store-exclusive succeeded");
        assert_eq!(m.mem.read_u64(RAM + 0x20_0000).unwrap(), 0x77);
        // DC ZVA.
        assert_eq!(m.run(0x070, D1 + 0x40, 0).0, Stop::Brk(6));
        assert_eq!(m.mem.read_u64(RAM + 0x20_0040).unwrap(), 0);
        // A register offset, and a negative one.
        m.mem.write_u64(RAM + 0x20_0100, 0x2222).unwrap();
        assert_eq!(m.run(0x090, D1, 0x100), (Stop::Brk(8), 0x2222));
        assert_eq!(m.run(0x080, D1 + 0x108, 0), (Stop::Brk(7), 0x2222));
        assert!(m.stats().redirects == 0, "{:?}", m.stats());
    }

    /// Another CPU's TLBI of an address space this CPU does not run is
    /// only queued here (the poster waits for CPUs running it): when this
    /// CPU switches to that address space (inside translated code, with no
    /// visit to the dispatcher), its window must not serve the old page.
    #[test]
    fn a_tlbi_posted_while_another_address_space_runs_reaches_its_window() {
        let (mut m, mut t1, t2) = machine();
        let smp = Smp::new(2, Arc::new(crate_core::run::RunControl::new()));
        m.cpu.smp = &smp;
        m.cpu.cpu = 0;
        m.switch(&t1, 1);
        m.mem.write_u64(RAM + 0x20_0000, 0x1a).unwrap();
        m.mem.write_u64(RAM + 0x20_3000, 0x1b).unwrap();
        assert_eq!(m.run(0x000, D1, 0), (Stop::Brk(1), 0x1a));
        // Address space 2 runs here; CPU 1 remaps D1 of address space 1
        // and invalidates it everywhere.
        m.switch(&t2, 2);
        t1.page(D1, RAM + 0x20_3000, RW);
        smp.broadcast(1, Remote::FlushVa(D1, Some(1), true));
        // Back to address space 1, as a context switch does (TTBR0 only).
        m.cpu.state.mmu.ttbr0_el1 = t1.root | 1 << 48;
        m.cpu.context_changed();
        m.cpu.flush_low();
        assert_eq!(m.run(0x000, D1, 0), (Stop::Brk(1), 0x1b), "the new page");
        m.cpu.smp = std::ptr::null();
    }

    #[test]
    fn the_guests_flags_live_across_window_accesses() {
        let (mut m, _t1, _t2) = machine();
        m.mem.write_u64(RAM + 0x20_0000, 0x31).unwrap();
        m.mem.write_u64(RAM + 0x20_0008, 0x32).unwrap();
        // Twice each: the first run may go through the slow path.
        for _ in 0..2 {
            for (x2, eq) in [(0u64, 1u64), (5, 0)] {
                assert_eq!(m.run(0x0b0, D1, x2), (Stop::Brk(10), 0x31));
                assert_eq!(m.cpu.state.x[4], eq, "single access, x2 = {x2}");
                assert_eq!(m.run(0x0c0, D1, x2), (Stop::Brk(11), 0x31));
                assert_eq!(m.cpu.state.x[4], eq, "group, x2 = {x2}");
                assert_eq!(m.cpu.state.x[5], 0x32);
            }
        }
        // And when the address is outside the window (the slow path).
        for (x2, eq) in [(0u64, 1u64), (5, 0)] {
            assert_eq!(m.run(0x0b0, D1 | 0x7a << 56, x2), (Stop::Brk(10), 0x31));
            assert_eq!(m.cpu.state.x[4], eq, "tagged, x2 = {x2}");
        }
    }

    #[test]
    fn faults_are_the_guests() {
        let (mut m, mut t1, _t2) = machine();
        // Nothing mapped there.
        assert_eq!(m.run(0x000, 0x20_0000, 0).0, Stop::Exception);
        assert_eq!(m.cpu.state.exception_far, 0x20_0000);
        // Read-only: loads work, a store faults and changes nothing.
        m.mem.write_u64(RAM + 0x20_1008, 9).unwrap();
        assert_eq!(m.run(0x000, D2 + 8, 0), (Stop::Brk(1), 9));
        assert_eq!(m.run(0x010, D2, 0x55).0, Stop::Exception);
        assert_eq!(m.cpu.state.exception_far, D2 + 8);
        assert_eq!(m.mem.read_u64(RAM + 0x20_1008).unwrap(), 9);
        // Made writable (and invalidated): the store goes through.
        t1.page(D2, RAM + 0x20_1000, RW);
        m.cpu.flush_va(D2, Some(1));
        assert_eq!(m.run(0x010, D2, 0x55), (Stop::Brk(2), 0x55));
        // Made read-only again: the window must not let the store through.
        t1.page(D2, RAM + 0x20_1000, RO);
        m.cpu.flush_va(D2, Some(1));
        assert_eq!(m.run(0x0a0, D2, 0x66).0, Stop::Exception);
        assert_eq!(m.mem.read_u64(RAM + 0x20_1000).unwrap(), 0);
        // Read-only for the whole address space (as a fork write-protects
        // its parent: TLBI ASIDE1): the running window keeps the page for
        // loads, read-only.
        m.mem.write_u64(RAM + 0x20_0000, 0x99).unwrap();
        assert_eq!(m.run(0x0a0, D1, 0x98).0, Stop::Brk(9));
        t1.page(D1, RAM + 0x20_0000, RO);
        m.cpu.flush_user(1);
        assert_eq!(
            m.run(0x0a0, D1, 0x97).0,
            Stop::Exception,
            "store after the ASID flush"
        );
        assert_eq!(m.run(0x000, D1, 0), (Stop::Brk(1), 0x98));
        assert!(m.stats().downgrades > 0, "{:?}", m.stats());
        t1.page(D1, RAM + 0x20_0000, RW);
        m.cpu.flush_user(1);
        assert_eq!(m.run(0x0a0, D1, 0x96).0, Stop::Brk(9), "writable again");
        // Unmapped (and invalidated): a load faults.
        t1.page(D1, 0, RW);
        m.cpu.flush_va(D1, None);
        assert_eq!(m.run(0x000, D1, 0).0, Stop::Exception);
    }

    #[test]
    fn tlb_maintenance_and_address_spaces() {
        let (mut m, mut t1, t2) = machine();
        m.mem.write_u64(RAM + 0x20_0000, 1).unwrap();
        m.mem.write_u64(RAM + 0x30_0000, 2).unwrap();
        m.mem.write_u64(RAM + 0x20_3000, 3).unwrap();
        assert_eq!(m.run(0x000, D1, 0), (Stop::Brk(1), 1));
        m.switch(&t2, 2);
        assert_eq!(
            m.run(0x000, D1, 0),
            (Stop::Brk(1), 2),
            "the other address space"
        );
        m.switch(&t1, 1);
        let before = m.stats().faults;
        assert_eq!(m.run(0x000, D1, 0), (Stop::Brk(1), 1), "back");
        assert_eq!(m.stats().faults, before, "its window kept its page");
        // Remapped with a TLBI of the address for ASID 1.
        t1.page(D1, RAM + 0x20_3000, RW);
        m.cpu.flush_va(D1, Some(1));
        assert_eq!(m.run(0x000, D1, 0), (Stop::Brk(1), 3), "remapped");
        // A TLBI for another ASID leaves it (a stale entry is what a TLB
        // may keep), and one for the ASID drops it.
        t1.page(D1, RAM + 0x20_0000, RW);
        m.cpu.flush_user(2);
        m.cpu.flush_user(1);
        assert_eq!(m.run(0x000, D1, 0), (Stop::Brk(1), 1), "ASID flush");
        // A 2 MiB block: pieces mapped, a TLBI inside drops all of them.
        m.mem.write_u64(RAM + 0x40_1000, 0x41).unwrap();
        m.mem.write_u64(RAM + 0x40_5000, 0x45).unwrap();
        assert_eq!(m.run(0x000, BLOCK + 0x1000, 0), (Stop::Brk(1), 0x41));
        assert_eq!(m.run(0x000, BLOCK + 0x5000, 0), (Stop::Brk(1), 0x45));
        t1.block(BLOCK, RAM + 0x60_0000, RW);
        m.mem.write_u64(RAM + 0x60_1000, 0x61).unwrap();
        m.cpu.flush_va(BLOCK + 0x5000, Some(1));
        assert_eq!(
            m.run(0x000, BLOCK + 0x1000, 0),
            (Stop::Brk(1), 0x61),
            "the whole block went"
        );
        // More address spaces than windows: each still sees its own.
        let mut spaces = Vec::new();
        for k in 0..12u64 {
            let mut t = Tables::new(&m.mem, RAM + 0xa0_0000 + k * 0x1_0000);
            t.page(CODE, RAM + 0x10_0000, RW);
            t.page(D1, RAM + 0xe0_0000 + k * 0x1000, RW);
            m.mem
                .write_u64(RAM + 0xe0_0000 + k * 0x1000, 100 + k)
                .unwrap();
            spaces.push(t);
        }
        for round in 0..2 {
            for (k, t) in spaces.iter().enumerate() {
                m.switch(t, 10 + k as u64);
                assert_eq!(
                    m.run(0x000, D1, 0),
                    (Stop::Brk(1), 100 + k as u64),
                    "{round} {k}"
                );
            }
        }
        assert!(m.stats().evictions > 0);
        // VMALLE1.
        m.switch(&t1, 1);
        t1.page(D1, RAM + 0x20_3000, RW);
        m.cpu.flush_all();
        assert_eq!(m.run(0x000, D1, 0), (Stop::Brk(1), 3));
    }

    #[test]
    fn addresses_that_try_to_leave_the_window() {
        let (mut m, _t1, _t2) = machine();
        m.mem.write_u64(RAM + 0x20_2ff8, 0x70).unwrap();
        m.mem.write_u64(RAM + 0x20_0000, 0x10).unwrap();
        // The last word of the window, then one past it (the guard).
        assert_eq!(m.run(0x000, TOP + 0xff8, 0), (Stop::Brk(1), 0x70));
        assert_eq!(m.run(0x010, TOP + 0xff8, 1).0, Stop::Exception);
        assert_eq!(m.cpu.state.exception_far, 1 << 39);
        assert_eq!(
            m.run(0x020, TOP + 0xff8, 0).0,
            Stop::Exception,
            "a pair past the end"
        );
        // Addresses outside the guest's 39-bit range: the guest's MMU faults
        // them, and so does fastmem (they take the slow path). Tagged ones
        // (TBI0) load the page of the untagged address. Only the mask mode
        // (`CRATE_JIT_FASTMEM_MASK`, measurements) may reach the window's
        // page of the low bits (the guest's own memory, never the host's).
        let strict = !crate::fastmem::mask_mode();
        for va in [
            1u64 << 39 | D1,
            1 << 45 | D1,
            0xffff_ff80_0000_0000 | D1,
            0x00ff_0000_0000_0000 | D1,
            u64::MAX - 7,
            0x8000_0000_0000_0000 | D1,
        ] {
            let (stop, x0) = m.run(0x000, va, 0);
            let tbi = va >> 56 != 0 && va & 0x00ff_ff80_0000_0000 == 0;
            if strict || tbi {
                if tbi {
                    assert_eq!(
                        (stop, x0),
                        (Stop::Brk(1), 0x10),
                        "{va:#x}: top byte ignored"
                    );
                } else {
                    assert_eq!(stop, Stop::Exception, "{va:#x}");
                }
            } else {
                assert!(
                    stop == Stop::Exception || x0 == 0x10 || x0 == 0x70,
                    "{va:#x}: {stop:?} {x0:#x}"
                );
            }
        }
        // A register index that wraps the address round.
        let (stop, x0) = m.run(0x090, D1, 0u64.wrapping_sub(D1).wrapping_add(TOP + 0xff8));
        assert!(stop == Stop::Exception || x0 == 0x70, "{stop:?}");
        // An access that starts in the window and runs past its end reaches
        // the guard: the host fault sends it to the slow path, where the
        // guest's MMU faults its second half.
        let before = m.stats().redirects;
        assert_eq!(m.run(0x000, TOP + 0xffc, 0).0, Stop::Exception);
        assert!(m.stats().redirects > before, "{:?}", m.stats());
    }
}
