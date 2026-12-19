// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Translating one block: guest instructions from one 4 KiB page, starting at
//! a guest PC, into host code. Most instructions are copied; the rest are
//! rewritten here.
//!
//! **Loads and stores** take an inline fast path: the guest address is
//! computed into a scratch host register, its page looked up in the software
//! TLB for this exception level and kind of access, and on a hit the host
//! performs the guest's own instruction with its base register replaced by the
//! base's host address. A miss, a device, an access that crosses a page or one
//! that is misaligned where the architecture requires alignment, goes out of
//! line to the shared slow path, which calls into Rust; the Rust side performs
//! the access and fills the TLB entry.
//!
//! **Scratch registers.** Guest X15..X17 live in their slots of the state
//! between blocks, so their host registers are the fast path's scratch until
//! an instruction names one (`RegCache`). When the fast path needs others it
//! borrows them, preferring ones the rest of the block overwrites, and puts
//! them back only when an instruction names them or the block leaves.
//!
//! **Branches** to the same page end in a branch the dispatcher patches to
//! jump straight to the target block once it exists (chaining). Direct
//! branches to another page are chained too, behind a guard that the target
//! address still finds the block they were chained to (see
//! `Block::emit_guarded_chain`); indirect branches look the target up in the
//! jump cache. Backward chained branches and every jump-cache lookup test the
//! CPU's exit request first, so no loop of translated code can keep the CPU
//! from its dispatcher.
//!
//! **Calls** (BL, BLR) do not end a block: each is a host BL to a tail that
//! sets the link and goes to the target, and the code the call returns to
//! follows the BL, as an entry of its own. A return's jump-cache lookup finds
//! that entry and jumps there with RET, so the CPU predicts guest returns
//! from its own return stack.
//!
//! A block never crosses a 4 KiB page, so an unguarded chained branch never
//! leaves the page its block came from: invalidating a page's code throws
//! away every block that could reach another through one, and a guarded one
//! fails its guard from then on.
//!
//! With the fast paths off (`Ctx::fast` false), every load and store calls the
//! slow path and every branch returns to the dispatcher: the slow, simple
//! translation, kept to tell a fast-path bug from any other.

use crate::asm::*;
use crate::decode::{self, CallKind, CondKind, Mem, MemKind, Op};
use crate::emit::{self, ExitInfo, JUMP_REG, Next, Stubs};
use std::mem::offset_of;

use crate::state::{
    Banked, Exit, MmuRegs, TLB_BITS, TLB_NEAR, TLB_SHIFT, TlbEntry, TlbKind, offsets, tlb_index,
};

/// What every block of one translation context shares.
#[derive(Clone, Copy, Debug)]
pub struct Ctx {
    /// The exception level the block runs at: it picks the TLBs and the jump
    /// cache, and the system registers that may be inlined.
    pub el: u32,
    /// Fast paths on: the inline TLB, chaining, the jump cache, inline system
    /// registers.
    pub fast: bool,
    /// Self-hosted debug is armed: one instruction per block, every load and
    /// store through the slow path (which checks watchpoints), no chaining.
    pub debug: bool,
    pub stubs: Stubs,
    /// The CPU's MPIDR_EL1, which its code reads as a constant.
    pub mpidr: u64,
    /// For code every CPU runs (`cache::SharedCode`): the first slot of the
    /// CPUs' guard tables the block's guarded chains take, one each. A
    /// shared block keeps no CPU's key in its code: each CPU's guard key is
    /// in its own table (`CpuState::guard_table`).
    pub guard_slots: Option<u32>,
    /// EL0 loads and stores go through the host MMU (see `fastmem`), not the
    /// software TLB.
    pub fastmem: bool,
    /// EL1 loads and stores of the kernel's half (bits 63..kbits set) go
    /// through the CPU's kernel window (`fastmem::el1`); others take the
    /// software TLB's slow path.
    pub fastmem_el1: bool,
}

/// `EON Xd, XZR, Xm, ASR #shift`: `!(m >> shift)` (arithmetic), zero
/// exactly when bits 63..shift of `m` are all set. Sets no flags.
pub(crate) fn eon_asr_zr(rd: Reg, rm: Reg, shift: u32) -> u32 {
    0xca20_0000 | 2 << 22 | rm << 16 | (shift & 63) << 10 | 31 << 5 | rd
}

/// A fastmem access (see `fastmem`): the words from `start` to `end` of its
/// section that may fault in a window, and the slow path a fault the window
/// cannot serve goes to, with the registers as they are at the access.
#[derive(Clone, Copy, Debug)]
pub struct FmSite {
    pub cold: bool,
    pub start: u32,
    pub end: u32,
    pub slow: Label,
}

impl Ctx {
    fn fast_paths(&self) -> bool {
        self.fast && !self.debug
    }
}

/// The key a guarded chain's literal starts with, which no target makes: a
/// key is a 4-byte aligned PC with a number in its top bits.
pub const NEVER_KEY: u64 = 1;

/// Markers packed into an exit's syndrome field the dispatcher recognises.
pub const FETCH_ABORT: u64 = 1 << 40;
pub const ERET_MARKER: u64 = 1 << 41;
/// A Sysreg exit whose encoding is this marker carries a whole instruction
/// word in the syndrome, for MSR-immediate and maintenance ops.
pub const SYSTEM_WORD_MARKER: u16 = 0xffff;

pub fn call_kind_code(kind: CallKind) -> u32 {
    match kind {
        CallKind::Svc => 0,
        CallKind::Hvc => 1,
        CallKind::Smc => 2,
        CallKind::Brk => 3,
    }
}

/// A load or store's out-of-line call into the slow path, in the cold
/// section; a fast path in the code section branches to it through a branch
/// after the block's code (a conditional branch reaches only 1 MiB).
struct SlowSite {
    label: Label,
    resume: Label,
    word: u32,
    pc: u64,
    /// Where the registers were at the access: the site puts every one back
    /// in its slot or host register before the call.
    cache: RegCache,
    /// The instruction's operands among X19..X29.
    regs: Regs,
    /// Registers pinned by a group of accesses (see `Group`), which the call
    /// destroys: the site keeps them in the state across it.
    pinned: u32,
}

/// A short list of registers, without allocating.
#[derive(Clone, Copy, Default)]
struct Regs {
    r: [u32; 8],
    n: usize,
}

impl Regs {
    /// Adds a register; the zero register (31) and repeats are dropped.
    fn push(&mut self, r: u32) {
        if r != 31 && !self.as_slice().contains(&r) && self.n < 8 {
            self.r[self.n] = r;
            self.n += 1;
        }
    }

    fn as_slice(&self) -> &[u32] {
        &self.r[..self.n]
    }

    fn mask(&self) -> u32 {
        self.as_slice().iter().fold(0, |m, &r| m | 1 << r)
    }

    /// The ones among X19..X29, which the slow path's call preserves and so
    /// a call site stores and reloads itself.
    fn callee_saved(&self) -> Regs {
        let mut out = Regs::default();
        for &r in self.as_slice() {
            if (19..=29).contains(&r) {
                out.push(r);
            }
        }
        out
    }
}

/// X15..X17, whose guest values are in their slots of the state wherever
/// one block hands over to another (see `state`).
const HOME: u32 = 0b111 << 15;

/// The other host registers a block may borrow for scratch, best first: the
/// temporaries are the least likely to be operands.
const BORROWABLE: [Reg; 26] = [
    14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
];

/// Where the guest's general registers are, at one point of a block, when
/// they are not simply in the host register of the same number.
///
/// X15..X17 are in their slots at the block's start; `loaded` are the ones the
/// block has since loaded into their host registers, and `dirty` the loaded
/// ones it has changed since. `borrowed` are other registers whose host
/// register the block took for scratch after storing the guest's value in its
/// slot; an instruction that names one reloads it first. Before anything
/// leaves the block (a branch, an exit, a call into the memory slow path)
/// every register goes back where a block boundary has it: dirty ones are
/// stored and borrowed ones reloaded, so the guest's state at a fault or an
/// exit is exact.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct RegCache {
    loaded: u32,
    dirty: u32,
    borrowed: u32,
}

/// Emits what puts every register of `c` back where a block boundary has it:
/// stores of the dirty ones among X15..X17 and reloads of the borrowed ones,
/// pairing neighbours.
fn emit_sync(asm: &mut Asm, c: RegCache) {
    pairs(c.dirty, |r, both| {
        asm.emit(if both {
            stp(r, r + 1, SP, offsets::x(r) as i32)
        } else {
            str_imm(3, r, SP, offsets::x(r))
        })
    });
    pairs(c.borrowed, |r, both| {
        asm.emit(if both {
            ldp(r, r + 1, SP, offsets::x(r) as i32)
        } else {
            ldr_imm(3, r, SP, offsets::x(r))
        })
    });
}

/// Puts the register of `pinned` (a group's host base, if any) in the state
/// before a call that destroys it (`save`), or takes it back after.
fn keep(asm: &mut Asm, pinned: u32, save: bool) {
    if pinned == 0 {
        return;
    }
    debug_assert_eq!(pinned.count_ones(), 1, "groups do not overlap");
    let r = pinned.trailing_zeros();
    let off = offsets::scratch(3);
    asm.emit(if save {
        str_imm(3, r, SP, off)
    } else {
        ldr_imm(3, r, SP, off)
    });
}

/// Calls `f(r, true)` for each pair of neighbours r, r+1 in `mask` and
/// `f(r, false)` for each register left over, lowest first.
fn pairs(mut mask: u32, mut f: impl FnMut(Reg, bool)) {
    while mask != 0 {
        let r = mask.trailing_zeros();
        let both = r < 31 && mask & (2 << r) != 0;
        f(r, both);
        mask &= !(1 << r);
        if both {
            mask &= !(2 << r);
        }
    }
}

/// The general registers an instruction reads and the ones it writes, as
/// masks (register 31 dropped); one it writes without reading it writes
/// whole. A memory access counts as reading every register it names: if it
/// faults, the guest must find even its destination as it was.
fn uses(op: &Op, word: u32) -> (u32, u32) {
    let bit = |r: u32| if r < 31 { 1u32 << r } else { 0 };
    match *op {
        Op::Copy => copy_uses(word),
        Op::PcRel { rd, .. } => (0, bit(rd)),
        Op::AddSubSpImm { rd, rn, .. } => (bit(rn), bit(rd)),
        Op::AddSubSpExt { rd, rn, rm, .. } => (bit(rn) | bit(rm), bit(rd)),
        Op::LogicalSpImm { word } => (bit((word >> 5) & 31), 0),
        Op::Memory(m) => (Block::gpr_operands(&m).mask(), 0),
        Op::LiteralLoad { rt, vector, .. } => (if vector { 0 } else { bit(rt) }, 0),
        Op::DcZva { rt } => (bit(rt), 0),
        Op::CondBranch { kind, .. } => match kind {
            CondKind::Cbz { rt, .. }
            | CondKind::Cbnz { rt, .. }
            | CondKind::Tbz { rt, .. }
            | CondKind::Tbnz { rt, .. } => (bit(rt), 0),
            CondKind::Cond => (0, 0),
        },
        // A call's callee may read any register.
        Op::IndBranch { link: true, .. } | Op::Branch { link: true, .. } => (!0 >> 1, 1 << 30),
        Op::IndBranch { rn, .. } => (bit(rn), 0),
        Op::Sysreg { read: true, rt, .. } => (0, bit(rt)),
        Op::Sysreg {
            read: false, rt, ..
        } => (bit(rt), 0),
        Op::System { word } => (bit(word & 31), 0),
        Op::Branch { link: false, .. }
        | Op::Nop
        | Op::MsrImm { .. }
        | Op::Call { .. }
        | Op::Wait { .. }
        | Op::Isb
        | Op::Clrex
        | Op::Eret
        | Op::Undefined => (0, 0),
    }
}

/// `uses` for a copied instruction: every general-register field is read,
/// except the destination of the forms that write it whole, and the field at
/// bit 0 is taken to be written in any case.
fn copy_uses(word: u32) -> (u32, u32) {
    let write_only = rd_write_only(word);
    let (mut reads, mut writes) = (0, 0);
    for &p in gpr_field_positions(word) {
        let r = (word >> p) & 31;
        if r == 31 {
            continue;
        }
        if p == 0 {
            writes |= 1 << r;
        }
        if p != 0 || !write_only {
            reads |= 1 << r;
        }
    }
    (reads, writes)
}

/// Whether a copied instruction's field at bit 0 is a destination it writes
/// whole without reading (Arm ARM, the A64 encoding index): not MOVK, BFM, the
/// pointer-authentication forms of the one-source group, or a field that is a
/// source (conditional compare, MSR, the moves into SIMD registers).
fn rd_write_only(word: u32) -> bool {
    match (word >> 25) & 0xf {
        0b1000 | 0b1001 => match (word >> 23) & 7 {
            0b010 | 0b100 | 0b111 => true,
            0b101 => (word >> 29) & 3 != 0b11,
            0b110 => (word >> 29) & 3 != 0b01,
            _ => false,
        },
        0b0101 | 0b1101 => {
            if (word >> 28) & 1 == 0 {
                true
            } else {
                match (word >> 21) & 0xf {
                    0b0000 | 0b0100 => true,
                    0b0110 => (word >> 30) & 1 == 0 || (word >> 16) & 0x1f == 0,
                    o => o & 0b1000 != 0,
                }
            }
        }
        0b0111 | 0b1111 => simd_gpr_field(word) == [0],
        0b1010 | 0b1011 => word >> 22 == 0b11_0101_0100 && (word >> 20) & 3 == 3,
        _ => false,
    }
}

/// How many conditional branches an EL0 block may go on past, translating
/// the code after each (the way it falls through) instead of ending there:
/// the way it is taken leaves from a tail after the block's code, so falling
/// through costs nothing. `CRATE_JIT_SUPERBLOCK=N` (0: off); 8 by default.
pub fn superblock_branches() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CRATE_JIT_SUPERBLOCK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8)
    })
}

/// Whether a forward conditional branch in the page may be patched to go
/// straight to its target (`CRATE_JIT_COND_DIRECT=0`: no).
fn cond_direct() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CRATE_JIT_COND_DIRECT").map_or(true, |v| v != "0"))
}

/// Whether indirect branches and returns of code at `el` look their target
/// up in the jump cache with code of their own rather than a branch to a
/// shared copy. EL0's only by default, which keeps the kernel's code smaller
/// (EL1 code too cost the boot 0.25% more for nothing measurable);
/// `CRATE_JIT_INLINE_JC=all` for both, `=0` for the shared copies only.
fn inline_jc_at(el: u32) -> bool {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("CRATE_JIT_INLINE_JC").as_deref() {
        Ok("0") => 0,
        Ok("all") => 2,
        _ => 1,
    });
    mode == 2 || mode == 1 && el == 0
}

/// Whether a conditional branch back to its block's start goes straight there
/// (`Block::emit_self_loop`; `CRATE_JIT_SELF_LOOP=0`: no).
fn self_loop() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CRATE_JIT_SELF_LOOP").map_or(true, |v| v != "0"))
}

/// `CRATE_JIT_STATS` (set: count jump-cache lookups, as the stubs do).
fn jit_stats() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CRATE_JIT_STATS").is_some())
}

/// Whether a group of accesses may span the conditional branches a block goes
/// on past (`CRATE_JIT_GROUP_PAST=0`: no).
fn group_past_branches() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CRATE_JIT_GROUP_PAST").map_or(true, |v| v != "0"))
}

/// Whether an instruction always ends the block it is in, so looking further
/// ahead is pointless. With `calls` a call does not: the block goes on with
/// the code it returns to (see `Block::emit_call`).
fn ends_block(op: &Op, calls: bool) -> bool {
    match op {
        Op::Branch { link: true, .. } | Op::IndBranch { link: true, .. } => !calls,
        _ => ends_block_always(op),
    }
}

fn ends_block_always(op: &Op) -> bool {
    matches!(
        op,
        Op::Branch { .. }
            | Op::CondBranch { .. }
            | Op::IndBranch { .. }
            | Op::Call { .. }
            | Op::Wait { .. }
            | Op::Eret
            | Op::Undefined
            | Op::System { .. }
    )
}

/// Loads and stores off one base register, in one stretch of a block, that
/// one TLB check covers. The group's base is the register's value after its
/// first access (which may be pre-indexed; its last may be post-indexed), and
/// every byte any of them touches lies `lo..=hi` from it, so when the check
/// finds that range in one page each access is a single host instruction at
/// `hb`, the base's host address, kept in one of X15..X17 for the stretch
/// (and in the state across any slow path in it). A failed check runs a copy
/// of the whole stretch instead, in the cold section, translated with each
/// access through its own check, and rejoins after it.
#[derive(Clone, Copy, Debug)]
struct Group {
    first: usize,
    last: usize,
    base: u32,
    lo: i64,
    hi: i64,
    store: bool,
    hb: Reg,
}

/// Whether an access can be in a group: one or two registers at a base
/// register plus an immediate, not X18 (as base or data, which take scratch
/// registers of their own), and with a writeback only if its data registers
/// are not the base.
fn groupable(m: &Mem) -> bool {
    let gpr = matches!(m.kind, MemKind::Gpr | MemKind::Pair);
    let pair = matches!(m.kind, MemKind::Pair | MemKind::VecPair);
    matches!(
        m.kind,
        MemKind::Gpr | MemKind::Vec | MemKind::Pair | MemKind::VecPair
    ) && m.index_reg.is_none()
        && m.rn != 18
        && !m.unprivileged
        && m.align <= 1
        && !(gpr && (m.rt == 18 || (pair && m.rt2 == 18)))
        && !(m.writeback && gpr && (m.rt == m.rn || (pair && m.rt2 == m.rn)))
}

/// Whether an access loads into register `r`.
fn loads_into(m: &Mem, r: u32) -> bool {
    let pair = matches!(m.kind, MemKind::Pair | MemKind::LoadExclusive);
    m.load
        && matches!(
            m.kind,
            MemKind::Gpr | MemKind::Pair | MemKind::LoadExclusive | MemKind::LoadAcquire
        )
        && (m.rt == r || (pair && m.rt2 == r))
}

/// Whether an instruction changes guest register `r` (31: SP).
fn changes(op: &Op, word: u32, r: u32) -> bool {
    match *op {
        Op::Memory(m) => {
            (m.writeback && m.rn == r)
                || (r != 31
                    && (loads_into(&m, r)
                        || (matches!(m.kind, MemKind::StoreExclusive | MemKind::Cas) && m.rs == r)
                        || (m.kind == MemKind::CasPair && (m.rs == r || m.rs + 1 == r))
                        || (m.kind == MemKind::Atomic && m.rt == r)))
        }
        Op::AddSubSpImm { rd, set_flags, .. } | Op::AddSubSpExt { rd, set_flags, .. } => {
            rd == r && !(r == 31 && set_flags)
        }
        Op::LogicalSpImm { .. } => r == 31,
        Op::LiteralLoad { rt, vector, .. } => !vector && rt == r,
        _ if r == 31 => false,
        _ => uses(op, word).1 & 1 << r != 0,
    }
}

/// Whether a group cannot reach past an instruction: anything that may leave
/// the block, call, or take a slow path inline.
fn stops_group(op: &Op) -> bool {
    match op {
        Op::Memory(m) => Block::needs_slow(m),
        Op::Sysreg { .. }
        | Op::MsrImm { .. }
        | Op::System { .. }
        | Op::Isb
        | Op::Call { .. }
        | Op::Wait { .. }
        | Op::Eret
        | Op::Undefined
        | Op::Branch { .. }
        | Op::CondBranch { .. }
        | Op::IndBranch { .. } => true,
        _ => false,
    }
}

/// The groups among a block's instructions, greedily from the first access
/// of each, and the group each instruction belongs to. Groups do not
/// overlap: a second host base would leave the other accesses of the stretch
/// one free register (measured: slower).
fn plan_groups(ops: &[(Op, u32, u64)], groups: &mut Vec<Group>, member: &mut Vec<Option<usize>>) {
    member.resize(ops.len(), None);
    let mut i = 0;
    while i < ops.len() {
        let Op::Memory(m0) = ops[i].0 else {
            i += 1;
            continue;
        };
        if !groupable(&m0) || (m0.writeback && !m0.pre) || loads_into(&m0, m0.rn) {
            i += 1;
            continue;
        }
        let base = m0.rn;
        let off0 = if m0.writeback { 0 } else { m0.offset };
        let (mut lo, mut hi, mut store) = (off0, off0 + m0.total as i64 - 1, !m0.load);
        let mut members = vec![i];
        for (j, &(op, word, _)) in ops.iter().enumerate().skip(i + 1) {
            // A conditional branch the block goes on past (not its last
            // instruction) does not: its taken way leaves from a tail after
            // the block, where the host base is not needed.
            let past = matches!(op, Op::CondBranch { .. }) && j + 1 < ops.len();
            if stops_group(&op) && !(past && group_past_branches()) {
                break;
            }
            if let Op::Memory(m) = op {
                if m.rn == base && groupable(&m) && !(m.writeback && m.pre) {
                    let off = if m.writeback { 0 } else { m.offset };
                    let (l, h) = (lo.min(off), hi.max(off + m.total as i64 - 1));
                    if h - l >= MAX_GROUP_SPAN {
                        break;
                    }
                    (lo, hi) = (l, h);
                    store |= !m.load;
                    members.push(j);
                    if m.writeback || loads_into(&m, base) {
                        break;
                    }
                    continue;
                }
            }
            if changes(&op, word, base) {
                break;
            }
        }
        let last = *members.last().unwrap();
        // The host base needs one of X15..X17 that nothing in the stretch
        // names, and the stretch must leave another free for the sequences
        // that need one; X18 operands, which need more, end the idea.
        let named = ops[i..=last].iter().fold(0u32, |n, (op, word, _)| {
            let (r, w) = uses(op, *word);
            n | r | w
        });
        let free: Vec<Reg> = [17, 16, 15]
            .into_iter()
            .filter(|&r| named & 1 << r == 0)
            .collect();
        if members.len() >= 2 && free.len() >= 2 && named & 1 << 18 == 0 {
            let g = groups.len();
            for &k in &members {
                member[k] = Some(g);
            }
            groups.push(Group {
                first: i,
                last,
                base,
                lo,
                hi,
                store,
                hb: free[0],
            });
            i = last + 1;
        } else {
            i += 1;
        }
    }
}

/// The most bytes a group's accesses may span. A wider group crosses a page
/// boundary, and so fails its check, more often.
const MAX_GROUP_SPAN: i64 = 4096;

/// One block being built.
pub struct Block {
    pub asm: Asm,
    ctx: Ctx,
    /// The guest page (`pc >> 12`) the block's code is in.
    page: u64,
    terminated: bool,
    /// The block ended because an instruction fetch faulted, so it must not be
    /// cached: once the guest handles the abort (demand-paging the code) and
    /// retries, the dispatcher has to re-translate the now-mapped instruction
    /// rather than re-run this abort forever.
    pub fetch_faulted: bool,
    /// The code holds a value of this CPU alone (its MPIDR_EL1), so it may
    /// not serve another CPU.
    pub per_cpu: bool,
    /// Guard-table slots the block's guarded chains took (`Ctx::guard_slots`).
    pub guard_count: u32,
    /// Where each guard slot is named, in the order taken: its ADD and LDR
    /// (section, offset) and its literal, for moving a copy of the block to
    /// other slots (`slot_places`).
    pub slot_sites: Vec<((bool, u32), (bool, u32), Label)>,
    slow: Vec<SlowSite>,
    /// The slow-path literals (the instruction word, and its offset in the
    /// page), placed after the code of the section that uses them.
    literals: Vec<(Label, u32, u64, bool)>,
    cache: RegCache,
    /// For each instruction of the block, from what follows it: the registers
    /// named again, and the ones written whole before they are next read.
    ahead: Vec<(u32, u32)>,
    /// The index in `ahead` of the instruction being translated.
    at: usize,
    /// The guest PC the block starts at.
    pub start: u64,
    /// Further entries: where each call in the block returns to, with the
    /// guest PC of the instruction there (see `emit_call`).
    pub entries: Vec<(u64, Label)>,
    /// The calls' tails, emitted after the block's code: the label each
    /// call's BL goes to, the link value, the call's PC, and the target
    /// (None: in X16).
    calls: Vec<(Label, u64, u64, Option<u64>, u32)>,
    /// The taken ways of the conditional branches the block goes on past
    /// (see `superblock_branches`): the label the branch goes to, the
    /// target, the branch's PC, and the branch's offset in the code (if it is
    /// in the code section).
    cond_tails: Vec<(Label, u64, u64, Option<u32>)>,
    /// The link value of a call just translated: the next instruction, if it
    /// is translated right after the call, is an entry.
    returns_to: Option<u64>,
    /// Host registers no scratch choice may take: a group's host base.
    pinned: u32,
    /// Where a group's failed check goes (its stretch's cold copy), and the
    /// registers as they were there.
    group_fail: Option<(Label, RegCache)>,
    /// Translating a group's stretch again, every access on its own.
    copying: bool,
    /// The groups of accesses one TLB check covers, and for each instruction
    /// of the block the group it belongs to.
    groups: Vec<Group>,
    member: Vec<Option<usize>>,
    /// The block's decoded instructions, which a group's stretch is
    /// translated from a second time (see `Group`).
    ops: Vec<(Op, u32, u64)>,
    /// Branches after the block's code to the region's stubs, for its own
    /// jump-cache lookups' conditional branches (which reach 1 MiB): each
    /// stub's address and the label of the branch there.
    far: Vec<(u64, u32, Label)>,
    /// The block's first word, its entry (see `emit_self_loop`).
    entry: Label,
    /// The block's fastmem accesses.
    pub fm_sites: Vec<FmSite>,
}

/// The memory a translation works in, kept from one to the next by a code
/// cache: allocating and freeing it for every block was a fifth of the time
/// translation took.
#[derive(Default)]
pub struct Spare {
    asm: Asm,
    ops: Vec<(Op, u32, u64)>,
    slow: Vec<SlowSite>,
    literals: Vec<(Label, u32, u64, bool)>,
    ahead: Vec<(u32, u32)>,
    entries: Vec<(u64, Label)>,
    calls: Vec<(Label, u64, u64, Option<u64>, u32)>,
    cond_tails: Vec<(Label, u64, u64, Option<u32>)>,
    groups: Vec<Group>,
    member: Vec<Option<usize>>,
}

/// Translates guest code at `pc`, whose words up to the end of its 4 KiB page
/// are `words`, into a block of host code, in `spare` (a cache passes what the
/// last translation left). `limit` caps the instructions.
pub fn translate(ctx: Ctx, pc: u64, words: &[u32], limit: usize, spare: Spare) -> Block {
    let mut t = Block::new(ctx, pc, spare);
    // Decode up to the first instruction that surely ends the block, so the
    // choice of scratch registers can look ahead.
    let mut ops = std::mem::take(&mut t.ops);
    let mut cur = pc;
    let mut past = if ctx.fast_paths() && ctx.el == 0 {
        superblock_branches()
    } else {
        0
    };
    for &word in words.iter().take(limit.max(1)) {
        let op = decode::decode(word, cur);
        ops.push((op, word, cur));
        if past > 0 && matches!(op, Op::CondBranch { .. }) {
            past -= 1;
        } else if ends_block(&op, ctx.fast_paths()) {
            break;
        }
        cur = cur.wrapping_add(4);
    }
    if ctx.fast_paths() {
        plan_groups(&ops, &mut t.groups, &mut t.member);
    }
    t.ahead.resize(ops.len(), (0, 0));
    let (mut named, mut dead) = (0u32, 0u32);
    for (i, &(op, word, _)) in ops.iter().enumerate().rev() {
        t.ahead[i] = (named, dead);
        let (reads, writes) = uses(&op, word);
        named |= reads | writes;
        dead = (dead & !(reads | writes)) | (writes & !reads);
    }
    t.ops = ops;
    t.entry = t.asm.label();
    t.asm.bind(t.entry);
    let mut next = pc;
    for i in 0..t.ops.len() {
        let (op, word, at) = t.ops[i];
        t.at = i;
        if t.returns_to.take() == Some(at) {
            // A call's return point, translated right after it: from now on
            // the block for this PC (see `Block::emit_call`).
            let entry = t.asm.label();
            t.asm.bind(entry);
            t.entries.push((at, entry));
        }
        next = at.wrapping_add(4);
        if t.emit(op, word, at) {
            break;
        }
    }
    if !t.terminated {
        t.goto_const(next, None, next.wrapping_sub(4));
    }
    t.emit_cond_tails();
    t.emit_call_tails();
    t.emit_far();
    t.emit_slow_sites();
    t
}

/// `Block::slot_places` of a block's `slot_sites` and finished `asm`.
pub fn slot_places(
    sites: &[((bool, u32), (bool, u32), Label)],
    asm: &Asm,
) -> Vec<[(bool, u32); 3]> {
    sites
        .iter()
        .map(|&(add, ldr, lit)| [add, ldr, asm.place_of(lit)])
        .collect()
}

/// A block that only raises the instruction abort for a fetch at `pc` that
/// faulted with status `fsc`.
pub fn fetch_fault(ctx: Ctx, pc: u64, fsc: u8, spare: Spare) -> Block {
    let mut t = Block::new(ctx, pc, spare);
    t.fetch_faulted = true;
    t.exit(
        Exit::Exception as u32,
        Next::None,
        ExitInfo {
            pc: Some(pc),
            syndrome: Some(FETCH_ABORT | (fsc as u64 & 0x3f)),
            ..Default::default()
        },
    );
    t
}

impl Block {
    fn new(ctx: Ctx, pc: u64, spare: Spare) -> Block {
        Block {
            asm: spare.asm,
            ctx,
            page: pc >> 12,
            terminated: false,
            fetch_faulted: false,
            per_cpu: false,
            guard_count: 0,
            slot_sites: Vec::new(),
            slow: spare.slow,
            literals: spare.literals,
            cache: RegCache::default(),
            ahead: spare.ahead,
            at: 0,
            start: pc,
            entries: spare.entries,
            calls: spare.calls,
            cond_tails: spare.cond_tails,
            returns_to: None,
            pinned: 0,
            group_fail: None,
            copying: false,
            groups: spare.groups,
            member: spare.member,
            ops: spare.ops,
            far: Vec::new(),
            entry: Label::default(),
            fm_sites: Vec::new(),
        }
    }

    /// How many guest words, from the start, the block was translated from:
    /// the same words at the same PC (in the same context) translate the same.
    pub fn guest_len(&self) -> usize {
        self.ops.len()
    }

    /// After the code is laid out: for each guard slot taken, in order, the
    /// (section is cold, byte offset) of its ADD, its LDR and its literal's
    /// value.
    pub fn slot_places(&self) -> Vec<[(bool, u32); 3]> {
        slot_places(&self.slot_sites, &self.asm)
    }

    /// The block's memory, emptied, for the next translation.
    pub fn into_spare(self) -> Spare {
        let mut spare = Spare {
            asm: self.asm,
            ops: self.ops,
            slow: self.slow,
            literals: self.literals,
            ahead: self.ahead,
            entries: self.entries,
            calls: self.calls,
            cond_tails: self.cond_tails,
            groups: self.groups,
            member: self.member,
        };
        spare.asm.clear();
        spare.ops.clear();
        spare.slow.clear();
        spare.literals.clear();
        spare.ahead.clear();
        spare.entries.clear();
        spare.calls.clear();
        spare.cond_tails.clear();
        spare.groups.clear();
        spare.member.clear();
        spare
    }

    /// Emits an exit to the save stub.
    fn exit(&mut self, code: u32, next: Next, info: ExitInfo) {
        self.sync();
        emit::exit(
            &mut self.asm,
            self.ctx.stubs.save,
            self.page << 12,
            code,
            next,
            info,
        );
        self.terminated = true;
    }

    /// Emits one instruction. Returns true if it ended the block.
    fn emit(&mut self, op: Op, word: u32, pc: u64) -> bool {
        match op {
            Op::Copy => {
                self.emit_copy(word);
                false
            }
            Op::Nop => false,
            Op::PcRel { rd, imm, .. } => {
                self.set_reg_va(rd, imm as u64);
                false
            }
            Op::AddSubSpImm {
                sub,
                sf,
                set_flags,
                rd,
                rn,
                imm12,
                shift12,
            } => {
                self.emit_sp_imm(sub, sf, set_flags, rd, rn, imm12, shift12);
                false
            }
            Op::AddSubSpExt {
                sub,
                sf,
                set_flags,
                rd,
                rn,
                rm,
                option,
                amount,
            } => {
                self.emit_sp_ext(sub, sf, set_flags, rd, rn, rm, option, amount);
                false
            }
            Op::LogicalSpImm { word } => {
                self.emit_logical_sp(word);
                false
            }
            Op::Memory(m) => {
                match self.member.get(self.at).copied().flatten() {
                    Some(g) if !self.copying => self.emit_member(self.groups[g], m),
                    _ => self.emit_memory(m, None, pc),
                }
                false
            }
            Op::LiteralLoad {
                rt,
                addr,
                size,
                signed,
                vector,
            } => {
                self.emit_literal(word, rt, addr, size, signed, vector, pc);
                false
            }
            Op::DcZva { rt } => {
                self.emit_dc_zva(word, rt, pc);
                false
            }
            Op::Branch { link: true, target } if self.ctx.fast_paths() => {
                self.emit_call(pc, Some(target), 31);
                false
            }
            Op::Branch { link, target } => {
                self.goto_const(target, link.then_some(pc.wrapping_add(4)), pc);
                true
            }
            // One the block goes on past: the decode went on after it.
            Op::CondBranch { word, kind, taken } if self.at + 1 < self.ops.len() => {
                self.emit_cond_branch_past(word, kind, taken, pc);
                false
            }
            Op::CondBranch { word, kind, taken } => {
                self.emit_cond_branch(word, kind, taken, pc);
                true
            }
            Op::IndBranch { link: true, rn, .. } if self.ctx.fast_paths() => {
                self.emit_call(pc, None, rn);
                false
            }
            Op::IndBranch { link, ret, rn } => {
                self.goto_reg(rn, link.then_some(pc.wrapping_add(4)), ret, pc);
                true
            }
            Op::Sysreg { read, reg, rt } => {
                if self.ctx.fast_paths() && self.emit_inline_sysreg(read, reg, rt, word, pc) {
                    return self.terminated;
                }
                if self.ctx.fast_paths()
                    && self.ctx.el == 1
                    && (sysreg_by_call(reg) || !read && sysreg_write_by_call(reg))
                {
                    self.emit_sysreg_call(read, rt, word, pc);
                    return self.terminated;
                }
                self.exit(
                    Exit::Sysreg as u32,
                    Next::Const(pc.wrapping_add(4)),
                    ExitInfo {
                        sysreg: Some((reg, rt, read)),
                        pc: Some(pc),
                        ..Default::default()
                    },
                );
                true
            }
            Op::MsrImm { op1, op2, crm } => {
                if self.ctx.fast_paths()
                    && self.ctx.el == 1
                    && op1 == 0b011
                    && (op2 == 0b110 || op2 == 0b111)
                {
                    self.emit_daif_imm(op2 == 0b110, crm, pc);
                    return self.terminated;
                }
                self.system_exit(word, pc);
                true
            }
            Op::System { .. }
                if self.ctx.el == 1
                    && self.ctx.fast_paths()
                    && (is_tlbi_word(word) || is_ic_ivau_word(word))
                    && fast_tlbi() =>
            {
                // A TLB invalidation (or an IC IVAU of a page no CPU has
                // translated code from) through the memory stub's helper,
                // which does what the dispatcher would; the block then goes
                // on to the next instruction (a System op still ends the
                // block). The helper leaves for the dispatcher otherwise.
                self.emit_sysreg_call(false, word & 31, word, pc);
                self.goto_const(pc.wrapping_add(4), None, pc);
                true
            }
            Op::System { .. } => {
                self.system_exit(word, pc);
                true
            }
            Op::Isb => {
                if self.ctx.fast_paths() {
                    self.exit_if_requested(pc.wrapping_add(4));
                }
                false
            }
            Op::Clrex => {
                self.asm.emit(str_imm(3, XZR, SP, offsets::MONITOR));
                false
            }
            Op::Call {
                kind: CallKind::Svc,
                imm,
            } if self.ctx.el == 0 && self.ctx.fast_paths() && fast_exceptions() => {
                self.emit_svc_inline(imm, pc);
                true
            }
            Op::Call { kind, imm } => {
                self.exit(
                    Exit::Call as u32,
                    Next::Const(pc.wrapping_add(4)),
                    ExitInfo {
                        pc: Some(pc),
                        syndrome: Some(((call_kind_code(kind) as u64) << 16) | imm as u64),
                        ..Default::default()
                    },
                );
                true
            }
            Op::Wait { event } => {
                self.exit(
                    if event {
                        Exit::WaitForEvent as u32
                    } else {
                        Exit::WaitForInterrupt as u32
                    },
                    Next::Const(pc.wrapping_add(4)),
                    ExitInfo::default(),
                );
                true
            }
            Op::Eret if self.ctx.el == 1 && self.ctx.fast_paths() && fast_exceptions() => {
                self.emit_eret_inline(pc);
                true
            }
            Op::Eret => {
                self.exit(
                    Exit::Exception as u32,
                    Next::None,
                    ExitInfo {
                        pc: Some(pc),
                        syndrome: Some(ERET_MARKER),
                        ..Default::default()
                    },
                );
                true
            }
            Op::Undefined => {
                self.exit(
                    Exit::Undefined as u32,
                    Next::None,
                    ExitInfo {
                        pc: Some(pc),
                        syndrome: Some(word as u64),
                        ..Default::default()
                    },
                );
                true
            }
        }
    }

    fn system_exit(&mut self, word: u32, pc: u64) {
        // Handled by a helper that takes the whole word.
        self.exit(
            Exit::Sysreg as u32,
            Next::Const(pc.wrapping_add(4)),
            ExitInfo {
                sysreg: Some((SYSTEM_WORD_MARKER, word & 31, false)),
                pc: Some(pc),
                syndrome: Some(word as u64),
                ..Default::default()
            },
        );
    }

    // ------------------------------------------------------------ registers

    /// A victim host register to borrow for a short sequence, not equal to
    /// any in `avoid`. The sequence parks it in a scratch slot and puts it
    /// back, so whatever it held (a guest value or nothing) survives.
    fn victim(avoid: &[u32]) -> u32 {
        (9..=15).find(|r| !avoid.contains(r)).unwrap()
    }

    /// Makes guest register `r` live in its host register for an
    /// instruction that reads it, writes it whole, or both: loads it from its
    /// slot when it is one of X15..X17 not loaded yet, or a borrowed register,
    /// and the instruction reads it.
    fn need(&mut self, r: u32, read: bool, write: bool) {
        if r >= 30 || r == 18 {
            return;
        }
        let bit = 1 << r;
        let c = &mut self.cache;
        if HOME & bit != 0 {
            if c.loaded & bit == 0 {
                if read {
                    self.asm.emit(ldr_imm(3, r, SP, offsets::x(r)));
                }
                c.loaded |= bit;
            }
            if write {
                c.dirty |= bit;
            }
        } else if c.borrowed & bit != 0 {
            if read {
                self.asm.emit(ldr_imm(3, r, SP, offsets::x(r)));
            }
            c.borrowed &= !bit;
        }
    }

    /// Puts every register back where a block boundary has it (see
    /// `RegCache`). X15..X17 stay loaded, now equal to their slots.
    fn sync(&mut self) {
        emit_sync(&mut self.asm, self.cache);
        self.cache.dirty = 0;
        self.cache.borrowed = 0;
    }

    /// One of X15..X17 not in `avoid`, free for a short sequence (stored
    /// first if the block changed it), or None if the instruction names all
    /// three.
    fn temp(&mut self, avoid: u32) -> Option<Reg> {
        let avoid = avoid | self.pinned;
        let r = [16, 17, 15].into_iter().find(|&r| avoid & 1 << r == 0)?;
        let bit = 1 << r;
        if self.cache.dirty & bit != 0 {
            self.asm.emit(str_imm(3, r, SP, offsets::x(r)));
        }
        self.cache.loaded &= !bit;
        self.cache.dirty &= !bit;
        Some(r)
    }

    /// Two scratch registers, as `scratch` chooses them.
    fn scratch2(&mut self, avoid: u32) -> [Reg; 2] {
        let mut out = [0; 2];
        self.scratch_into(avoid, &mut out);
        out
    }

    /// Three host registers for a fast path to compute with, none of them in
    /// `avoid` (which needs not name X18, X30 or SP): X16, X17 and X15 when
    /// free (a dirty one is stored first), then registers the block already
    /// borrowed, then new ones, chosen by what the rest of the block does with
    /// them: best one it overwrites before reading (it never needs reloading),
    /// then one it does not name again (reloaded once, as the block leaves).
    fn scratch(&mut self, avoid: u32) -> [Reg; 3] {
        let mut out = [0; 3];
        self.scratch_into(avoid, &mut out);
        out
    }

    /// Fills `out` with scratch registers, as `scratch` chooses them.
    fn scratch_into(&mut self, avoid: u32, out: &mut [Reg]) {
        let want = out.len();
        let avoid = avoid | 1 << 18 | self.pinned;
        let mut n = 0;
        for r in [16, 17, 15] {
            if n < want && avoid & 1 << r == 0 {
                let bit = 1 << r;
                if self.cache.dirty & bit != 0 {
                    self.asm.emit(str_imm(3, r, SP, offsets::x(r)));
                }
                self.cache.loaded &= !bit;
                self.cache.dirty &= !bit;
                out[n] = r;
                n += 1;
            }
        }
        for &r in BORROWABLE.iter() {
            if n < want && avoid & 1 << r == 0 && self.cache.borrowed & 1 << r != 0 {
                out[n] = r;
                n += 1;
            }
        }
        if n < want {
            let (named, dead) = self.ahead.get(self.at).copied().unwrap_or((!0, 0));
            let mut fresh = 0u32;
            for rank in 0..3 {
                for &r in BORROWABLE.iter() {
                    let bit = 1 << r;
                    let fits = match rank {
                        0 => dead & bit != 0,
                        1 => named & bit == 0,
                        _ => true,
                    };
                    if n < want && fits && (avoid | self.cache.borrowed | fresh) & bit == 0 {
                        out[n] = r;
                        n += 1;
                        fresh |= bit;
                    }
                }
            }
            pairs(fresh, |r, both| {
                self.asm.emit(if both {
                    stp(r, r + 1, SP, offsets::x(r) as i32)
                } else {
                    str_imm(3, r, SP, offsets::x(r))
                })
            });
            self.cache.borrowed |= fresh;
        }
    }

    /// Rd = a guest virtual address in or near this block's page (an ADR or
    /// ADRP result), computed from the run-time page; Rd may be virtual X18
    /// or the zero register.
    fn set_reg_va(&mut self, rd: u32, va: u64) {
        self.need(rd, false, true);
        let page = self.page << 12;
        let far =
            va.wrapping_sub(page) as i64 >= 1 << 24 || (va.wrapping_sub(page) as i64) <= -(1 << 24);
        match rd {
            31 => {}
            18 => {
                let v = self.temp(0).unwrap();
                let t = self.temp(1 << v).unwrap();
                emit::guest_va(&mut self.asm, v, va, page, t);
                self.asm.emit(str_imm(3, v, SP, offsets::x(18)));
            }
            r if far => {
                let t = self.temp(1 << r).unwrap();
                emit::guest_va(&mut self.asm, r, va, page, t);
            }
            r => emit::guest_va(&mut self.asm, r, va, page, 31),
        }
    }

    /// Rd = a constant, where Rd may be virtual X18 (or the zero register).
    fn set_reg_const(&mut self, rd: u32, value: u64) {
        self.need(rd, false, true);
        if rd == 18 {
            let v = self.temp(0).unwrap();
            self.asm.mov_imm(v, value);
            self.asm.emit(str_imm(3, v, SP, offsets::x(18)));
        } else if rd != 31 {
            self.asm.mov_imm(rd, value);
        }
    }

    /// Copies a word, rewriting it to run against a borrowed register when it
    /// names guest X18 in a general-register field.
    fn emit_copy(&mut self, word: u32) {
        let fields = gpr_field_positions(word);
        let (reads, writes) = copy_uses(word);
        for &p in fields {
            let r = (word >> p) & 0x1f;
            self.need(r, reads & 1 << r != 0, writes & 1 << r != 0);
        }
        if fields.iter().any(|&p| (word >> p) & 0x1f == 18) {
            self.emit_x18_copy(word, fields);
        } else {
            self.asm.emit(word);
        }
    }

    /// Emits a verbatim instruction that names guest X18 in one or more GPR
    /// fields. X18 is the platform register: the host OS reserves it and
    /// clobbers it (macOS zeroes it on return from preemption), so guest X18
    /// cannot live in host x18 -- it lives in `state.x[18]`, like SP. The
    /// instruction runs against a victim register loaded from, and stored back
    /// to, that slot. `cands` are the GPR field bit-positions for this word;
    /// a field at bit 0 is the destination of every form that reaches here
    /// (or a source that the store back leaves unchanged).
    fn emit_x18_copy(&mut self, word: u32, cands: &[u32]) {
        let mut avoid = [0u32; 4];
        for (i, &p) in cands.iter().enumerate() {
            avoid[i] = (word >> p) & 0x1f;
        }
        let named = avoid[..cands.len()].iter().fold(0u32, |m, &r| m | 1 << r);
        let free = self.temp(named);
        let v = free.unwrap_or_else(|| Self::victim(&avoid[..cands.len()]));
        if free.is_none() {
            self.asm.emit(str_imm(3, v, SP, offsets::SCRATCH));
        }
        self.asm.emit(ldr_imm(3, v, SP, offsets::x(18)));
        let mut w = word;
        let mut writes_x18 = false;
        for &p in cands {
            if (word >> p) & 0x1f == 18 {
                w = (w & !(0x1f << p)) | (v << p);
                writes_x18 |= p == 0;
            }
        }
        self.asm.emit(w);
        if writes_x18 {
            self.asm.emit(str_imm(3, v, SP, offsets::x(18)));
        }
        if free.is_none() {
            self.asm.emit(ldr_imm(3, v, SP, offsets::SCRATCH));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_sp_imm(
        &mut self,
        sub: bool,
        sf: bool,
        set_flags: bool,
        rd: u32,
        rn: u32,
        imm12: u32,
        shift12: bool,
    ) {
        let discard = rd == 31 && set_flags;
        self.need(rn, true, false);
        self.need(rd, false, true);
        // Compute in Rd when it is a general register, else in a free one of
        // X15..X17. SP and X18 live in the state.
        let real = |r: u32| r != 31 && r != 18;
        let t = if real(rd) {
            rd
        } else {
            self.temp(1 << rn).unwrap()
        };
        let src = match rn {
            31 | 18 => {
                let slot = if rn == 31 {
                    offsets::SP
                } else {
                    offsets::x(18)
                };
                self.asm.emit(ldr_imm(3, t, SP, slot));
                t
            }
            r => r,
        };
        if imm12 != 0 || set_flags || src != t {
            self.asm.emit(match (sub, set_flags) {
                (false, false) => add_imm(sf, t, src, imm12, shift12),
                (true, false) => sub_imm(sf, t, src, imm12, shift12),
                (false, true) => adds_imm(sf, t, src, imm12, shift12),
                (true, true) => subs_imm(sf, t, src, imm12, shift12),
            });
        }
        if !discard && !real(rd) {
            let slot = if rd == 31 {
                offsets::SP
            } else {
                offsets::x(18)
            };
            self.asm.emit(str_imm(3, t, SP, slot));
        }
    }

    /// AND, ORR or EOR (immediate) into the guest's SP: the same instruction
    /// into a free register, stored to the state's SP. A 32-bit form's
    /// result is zero-extended, as a write of WSP is.
    fn emit_logical_sp(&mut self, word: u32) {
        let rn = (word >> 5) & 31;
        self.need(rn, true, false);
        let t = self.temp(1 << rn).unwrap();
        let mut w = (word & !31) | t;
        if rn == 18 {
            self.asm.emit(ldr_imm(3, t, SP, offsets::x(18)));
            w = (w & !(31 << 5)) | (t << 5);
        }
        self.asm.emit(w);
        self.asm.emit(str_imm(3, t, SP, offsets::SP));
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_sp_ext(
        &mut self,
        sub: bool,
        sf: bool,
        set_flags: bool,
        rd: u32,
        rn: u32,
        rm: u32,
        option: u32,
        amount: u32,
    ) {
        let discard = rd == 31 && set_flags;
        self.need(rn, true, false);
        self.need(rm, true, false);
        self.need(rd, false, true);
        // One of Rd and Rn is SP, so at least one of X15..X17 is free.
        let mask = |r: u32| if r < 31 { 1u32 << r } else { 0 };
        let t = self.temp(mask(rd) | mask(rn) | mask(rm)).unwrap();
        let src = match rn {
            31 => {
                self.asm.emit(ldr_imm(3, t, SP, offsets::SP));
                t
            }
            18 => {
                self.asm.emit(ldr_imm(3, t, SP, offsets::x(18)));
                t
            }
            r => r,
        };
        // Rm is never SP (register 31 there is the zero register), but may be
        // X18; then a second one of X15..X17 is free, since Rd or Rn is SP.
        let m = if rm == 18 {
            let u = self.temp(mask(rd) | mask(rn) | 1 << t).unwrap();
            self.asm.emit(ldr_imm(3, u, SP, offsets::x(18)));
            u
        } else {
            rm
        };
        let dst = if rd != 31 && rd != 18 { rd } else { t };
        let _ = sf; // extended-register add/sub here is always 64-bit (SP form)
        self.asm.emit(match (sub, set_flags) {
            (false, false) => add_ext(dst, src, m, option, amount),
            (true, false) => sub_ext(dst, src, m, option, amount),
            (false, true) => adds_ext(dst, src, m, option, amount),
            (true, true) => subs_ext(dst, src, m, option, amount),
        });
        if !discard {
            match rd {
                31 => self.asm.emit(str_imm(3, t, SP, offsets::SP)),
                18 => self.asm.emit(str_imm(3, t, SP, offsets::x(18))),
                _ => {}
            }
        }
    }

    // ------------------------------------------------------------ memory

    #[allow(clippy::too_many_arguments)]
    fn emit_literal(
        &mut self,
        word: u32,
        rt: u32,
        addr: u64,
        size: u32,
        signed: bool,
        vector: bool,
        pc: u64,
    ) {
        // A load from a constant address: the general path, with the address
        // materialised instead of computed from a base register. The slow
        // path decodes the literal form from the word itself.
        let (size_field, opc) = match (vector, size, signed) {
            (false, 2, false) => (2, 0b01),
            (false, 3, _) => (3, 0b01),
            (false, _, true) => (2, 0b10),
            (true, 2, _) => (2, 0b01),
            (true, 3, _) => (3, 0b01),
            _ => (0, 0b11), // Q
        };
        let host_word = size_field << 30 | (vector as u32) << 26 | opc << 22 | rt;
        let m = Mem {
            word: host_word,
            kind: if vector { MemKind::Vec } else { MemKind::Gpr },
            size,
            signed,
            reg64: size == 3 || signed,
            load: true,
            rn: 31,
            rt,
            rt2: 31,
            rs: 31,
            offset: 0,
            writeback: false,
            pre: true,
            index_reg: None,
            wb_reg: None,
            total: 1 << size,
            align: 1,
            acquire: false,
            release: false,
            unprivileged: false,
        };
        self.emit_memory_with(m, Some(addr), word, pc);
    }

    fn emit_memory(&mut self, m: Mem, literal: Option<u64>, pc: u64) {
        self.emit_memory_with(m, literal, m.word, pc);
    }

    /// The general registers an access names (each role that is a general
    /// register; register 31 dropped).
    fn gpr_operands(m: &Mem) -> Regs {
        let mut v = Regs::default();
        v.push(m.rn);
        if let Some((rm, _, _)) = m.index_reg {
            v.push(rm);
        }
        if let Some(rm) = m.wb_reg {
            v.push(rm);
        }
        let gpr_data = !matches!(m.kind, MemKind::Vec | MemKind::VecPair | MemKind::VecStruct);
        if gpr_data {
            v.push(m.rt);
            v.push(m.rt2);
            if m.kind == MemKind::CasPair {
                v.push(m.rt + 1);
            }
        }
        v.push(m.rs);
        if m.kind == MemKind::CasPair {
            v.push(m.rs + 1);
        }
        v
    }

    /// Whether this access always takes the slow path: the exclusive pairs,
    /// and the ordered and atomic forms whose data registers include X18 (the
    /// fast path rewrites X18 only for plain loads and stores).
    fn needs_slow(m: &Mem) -> bool {
        match m.kind {
            MemKind::Gpr
            | MemKind::Pair
            | MemKind::Vec
            | MemKind::VecPair
            | MemKind::VecStruct
            | MemKind::LoadAcquire
            | MemKind::StoreRelease => false,
            MemKind::LoadExclusive | MemKind::StoreExclusive if m.rt2 != 31 => true,
            MemKind::CasPair => [m.rt, m.rs, m.rt + 1, m.rs + 1].contains(&18),
            _ => m.rt == 18 || m.rs == 18,
        }
    }

    fn emit_memory_with(&mut self, m: Mem, literal: Option<u64>, word: u32, pc: u64) {
        let ops = Self::gpr_operands(&m);
        for &r in ops.as_slice() {
            self.need(r, true, true);
        }
        let regs = ops.callee_saved();
        if !self.ctx.fast_paths() || Self::needs_slow(&m) {
            self.emit_slow_inline(word, pc, regs.as_slice());
            return;
        }
        let [a, b, c] = self.scratch(ops.mask());
        let cache = self.cache;
        let slow = self.asm.label();
        let resume = self.asm.label();

        let va = self.emit_va(&m, literal, a, c);
        if m.align > 1 {
            self.asm.emit(and_imm(true, c, va, (m.align - 1) as u64));
            self.asm.cbnz(true, c, slow);
        }
        let el = if m.unprivileged { 0 } else { self.ctx.el };
        let kind = if m.load
            && !matches!(
                m.kind,
                MemKind::Cas | MemKind::CasPair | MemKind::Atomic | MemKind::StoreExclusive
            ) {
            TlbKind::Load
        } else {
            TlbKind::Store
        };
        let crosses = m.total > 1 && m.align < m.total;
        let fm0 = self.ctx.fastmem && el == 0 && !m.unprivileged;
        // EL1's own accesses (not LDTR/STTR, which are EL0's: `el` is 0
        // for them) through the kernel window.
        let fm1 = self.ctx.fastmem_el1 && el == 1;
        let fm = fm0 || fm1;
        let mut window = b;
        let mut window_off = c;
        // A kernel-window access whose address is outside the window takes
        // the software TLB's inline check instead (in the cold section).
        let kfail = self.asm.label();
        let join = self.asm.label();
        let indexed = if fm {
            // The window: W + (va & WIN_MASK), then the access, which faults
            // in the window unless the page is there (see `fastmem`).
            let (wb, off) = if fm1 {
                self.emit_kernel_window_address(va, b, c, kfail)
            } else {
                self.emit_window_address(va, b, c, slow)
            };
            let gpr = matches!(m.kind, MemKind::Gpr | MemKind::Pair);
            let pair = matches!(m.kind, MemKind::Pair | MemKind::VecPair);
            let x18 = gpr && (m.rt == 18 || (pair && m.rt2 == 18));
            let indexed = matches!(m.kind, MemKind::Gpr | MemKind::Vec) && !x18;
            if !indexed {
                self.asm.emit(add_reg(true, b, wb, off, LSL, 0));
            }
            window = wb;
            window_off = off;
            indexed
        } else {
            self.emit_tlb_check(m.total, crosses, tlb_index(el, kind), va, b, c, slow);
            // A single register's access adds the offset to the host page
            // itself (`[va, b]`); the others run at the host address with no
            // offset.
            let indexed = matches!(m.kind, MemKind::Gpr | MemKind::Vec);
            if !indexed {
                self.asm.emit(add_reg(true, b, b, va, LSL, 0));
            }
            indexed
        };
        // `a` is free unless it holds the address an exclusive still needs or
        // a writeback starts from.
        let free = if va == a
            && (matches!(m.kind, MemKind::LoadExclusive | MemKind::StoreExclusive)
                || (m.writeback && (m.rn == 31 || m.rn == 18)))
        {
            None
        } else {
            Some(a)
        };
        let (cold, start) = (self.asm.is_cold(), self.asm.here());
        if fm && indexed {
            // `[W, va]`: the window's base and the offset (`va`, or
            // `va & WIN_MASK` in `c`).
            self.emit_access(&m, window, window_off, c, free, true);
        } else {
            self.emit_access(&m, va, b, c, free, indexed);
        }
        if fm {
            let end = self.asm.here();
            self.fm_sites.push(FmSite {
                cold,
                start,
                end,
                slow,
            });
        }
        self.asm.bind(join);
        self.emit_writeback(&m, va, c, free);
        self.asm.bind(resume);
        self.slow.push(SlowSite {
            label: slow,
            resume,
            word,
            pc,
            cache,
            regs,
            pinned: self.pinned,
        });
        if fm1 {
            // Outside the kernel window (the lower half, the rest of the
            // kernel half with a window for its bottom only, a tagged
            // pointer): the software TLB's check and the access at the host
            // address it gives (a miss: the slow path), then back to the
            // writeback, with the registers as the window's access leaves
            // them. In the cold section; inside a stretch's copy (already
            // cold), jumped over.
            let was_cold = self.asm.is_cold();
            let over = self.asm.label();
            if was_cold {
                self.asm.b(over);
            }
            self.asm.set_cold(true);
            self.asm.bind(kfail);
            self.emit_tlb_check(m.total, crosses, tlb_index(el, kind), va, b, c, slow);
            let ix = matches!(m.kind, MemKind::Gpr | MemKind::Vec);
            if !ix {
                self.asm.emit(add_reg(true, b, b, va, LSL, 0));
            }
            self.emit_access(&m, va, b, c, free, ix);
            self.asm.b(join);
            self.asm.set_cold(was_cold);
            if was_cold {
                self.asm.bind(over);
            }
        }
    }

    /// An access of a group (see `Group`): the group's check before its
    /// first, then the access at the host base; after its last, the copy of
    /// the stretch a failed check runs.
    fn emit_member(&mut self, g: Group, m: Mem) {
        let ops = Self::gpr_operands(&m);
        for &r in ops.as_slice() {
            self.need(r, true, true);
        }
        if self.at == g.first {
            // Nothing in the group names it, but the block may hold a guest
            // value there from before.
            let hb = self.temp(!(1 << g.hb)).unwrap();
            debug_assert_eq!(hb, g.hb);
            self.pinned |= 1 << g.hb;
            self.emit_group_check(&g, &m, ops.mask());
        }
        let hb = g.hb;
        // With fastmem, each access has its own slow path, which a fault the
        // window cannot serve goes to: the group's check cannot fail.
        let fm = self.fm_any();
        let fm_site = fm.then(|| {
            (
                self.cache,
                self.asm.label(),
                self.asm.label(),
                self.asm.is_cold(),
                self.asm.here(),
            )
        });
        self.asm.emit(match (m.writeback, m.kind) {
            // A pre-indexed first or post-indexed last access is at the
            // group's base itself.
            (true, MemKind::Pair | MemKind::VecPair) => {
                (m.word & 0xc440_0000) | 0x2900_0000 | m.rt2 << 10 | hb << 5 | m.rt
            }
            (true, _) => (m.word & 0xc4c0_0000) | 0x3800_0000 | hb << 5 | m.rt,
            (false, _) => (m.word & !(0x1f << 5)) | hb << 5,
        });
        if m.writeback {
            match m.rn {
                31 => {
                    let t = self.temp(0).unwrap();
                    self.asm.emit(ldr_imm(3, t, SP, offsets::SP));
                    self.asm.emit_all(add_const(t, t, m.offset, t));
                    self.asm.emit(str_imm(3, t, SP, offsets::SP));
                }
                rn => {
                    self.need(rn, true, true);
                    self.asm.emit_all(add_const(rn, rn, m.offset, rn));
                }
            }
        }
        if let Some((cache, slow, resume, cold, start)) = fm_site {
            self.fm_sites.push(FmSite {
                cold,
                start,
                end: start + 4,
                slow,
            });
            self.asm.bind(resume);
            let pc = self.ops[self.at].2;
            self.slow.push(SlowSite {
                label: slow,
                resume,
                word: m.word,
                pc,
                cache,
                regs: ops.callee_saved(),
                pinned: self.pinned,
            });
        }
        if self.at == g.last {
            self.pinned &= !(1 << g.hb);
            if self.group_fail.is_some() {
                self.emit_group_copy(g);
            }
        }
    }

    /// The copy of a group's stretch its failed check goes to, in the cold
    /// section: the same instructions, from the registers as the check left
    /// them, each access through its own check; then back after the stretch
    /// with every register where the code there has it.
    fn emit_group_copy(&mut self, g: Group) {
        let (fail, at_check) = self.group_fail.take().expect("the group's check");
        let after = self.cache;
        let back = self.asm.label();
        self.asm.bind(back);
        self.asm.set_cold(true);
        self.asm.bind(fail);
        self.cache = at_check;
        self.copying = true;
        for k in g.first..=g.last {
            self.at = k;
            let (op, word, at) = self.ops[k];
            let left = self.emit(op, word, at);
            debug_assert!(!left && self.asm.is_cold(), "a stretch only runs on");
        }
        self.copying = false;
        self.reconcile(after);
        self.asm.b(back);
        self.asm.set_cold(false);
    }

    /// The group's TLB check, with its first access's operands (`avoid`) in
    /// place: the entry for the page of the highest byte any access touches,
    /// its tag compared with the page of the lowest; `hb` gets the host
    /// address of the group's base, and a failure goes to the stretch's copy.
    fn emit_group_check(&mut self, g: &Group, m0: &Mem, avoid: u32) {
        let hb = g.hb;
        let [b, c] = self.scratch2(avoid);
        // The lowest address, from the base before the first access's
        // writeback.
        let low = if m0.writeback { m0.offset } else { 0 } + g.lo;
        let anchor = match g.base {
            31 => {
                self.asm.emit(ldr_imm(3, c, SP, offsets::SP));
                if low != 0 {
                    self.asm.emit_all(add_const(c, c, low, b));
                }
                c
            }
            r if low == 0 => r,
            r => {
                self.asm.emit_all(add_const(c, r, low, b));
                c
            }
        };
        if self.fm_kernel() {
            // hb = K + anchor - lo once the lowest address is known to be in
            // the kernel window's range (bits 63..kbits set; else the
            // stretch's copy); the span (under 64 KiB) ends in the guard at
            // worst, also where the guest's address wraps past 2^64.
            let fail = self.asm.label();
            let off = if crate::fastmem::kbottom() {
                self.asm
                    .emit(eor_imm(true, b, anchor, crate::fastmem::KHALF_MASK));
                self.asm.emit(lsr_imm(hb, b, crate::fastmem::kbits()));
                self.asm.cbnz(true, hb, fail);
                b
            } else {
                self.asm
                    .emit(eon_asr_zr(b, anchor, crate::fastmem::kbits()));
                self.asm.cbnz(true, b, fail);
                anchor
            };
            self.group_fail = Some((fail, self.cache));
            self.asm.emit(ldr_imm(3, hb, SP, offsets::FK_BASE));
            self.asm.emit(add_reg(true, hb, hb, off, LSL, 0));
            if g.lo != 0 {
                self.asm.emit_all(add_const(hb, hb, -g.lo, b));
            }
            return;
        }
        if self.ctx.fastmem && self.ctx.el == 0 {
            // hb = W + anchor - lo, once the lowest address is known to be in
            // the window (bits 63..39 clear; else the stretch's copy, whose
            // accesses each take their slow path); the group's span (under
            // 64 KiB) ends in the window's guard at worst. With
            // `fastmem::mask_mode`: W + (anchor & WIN_MASK) - lo, no test.
            let mask = crate::fastmem::mask_mode();
            if !mask {
                let fail = self.asm.label();
                // No TST: the host flags may hold the guest's NZCV.
                self.asm
                    .emit(lsr_imm(b, anchor, crate::fastmem::win_bits()));
                self.asm.cbnz(true, b, fail);
                self.group_fail = Some((fail, self.cache));
            }
            let wb = if crate::fastmem::x18() {
                18
            } else {
                self.asm.emit(ldr_imm(3, hb, SP, offsets::FM_BASE));
                hb
            };
            if mask {
                self.asm
                    .emit(and_imm(true, b, anchor, crate::fastmem::win_mask()));
                self.asm.emit(add_reg(true, hb, wb, b, LSL, 0));
            } else {
                self.asm.emit(add_reg(true, hb, wb, anchor, LSL, 0));
            }
            if g.lo != 0 {
                self.asm.emit_all(add_const(hb, hb, -g.lo, b));
            }
            return;
        }
        let span = (g.hi - g.lo) as u32;
        if span > 0 {
            self.asm.emit(add_imm(true, b, anchor, span, false));
            self.asm.emit(ubfx(b, b, TLB_SHIFT, TLB_BITS));
        } else {
            self.asm.emit(ubfx(b, anchor, TLB_SHIFT, TLB_BITS));
        }
        let kind = if g.store {
            TlbKind::Store
        } else {
            TlbKind::Load
        };
        let at = self.emit_tlb_entry(b, tlb_index(self.ctx.el, kind));
        self.asm.emit(ldp(hb, b, b, at));
        self.asm
            .emit(emit::sub_reg_shifted(hb, hb, anchor, LSR, TLB_SHIFT));
        let fail = self.asm.label();
        self.asm.cbnz(true, hb, fail);
        self.group_fail = Some((fail, self.cache));
        self.asm.emit(add_reg(true, hb, b, anchor, LSL, 0));
        if g.lo != 0 {
            self.asm.emit_all(add_const(hb, hb, -g.lo, b));
        }
    }

    /// Emits what brings the registers from where they are now to `target`:
    /// what is dirty here only, or borrowed there only, stored; what is
    /// loaded there only, or borrowed here only, loaded (a group's copy
    /// rejoining the code after its stretch, which may have chosen other
    /// scratch registers).
    fn reconcile(&mut self, target: RegCache) {
        // Stored: what is dirty here only, and what holds the guest's value
        // here but is borrowed there, where its slot is what counts.
        let store = (self.cache.dirty & !target.dirty) | (target.borrowed & !self.cache.borrowed);
        pairs(store, |r, both| {
            self.asm.emit(if both {
                stp(r, r + 1, SP, offsets::x(r) as i32)
            } else {
                str_imm(3, r, SP, offsets::x(r))
            })
        });
        let reload =
            (target.loaded & !self.cache.loaded) | (self.cache.borrowed & !target.borrowed);
        pairs(reload, |r, both| {
            self.asm.emit(if both {
                ldp(r, r + 1, SP, offsets::x(r) as i32)
            } else {
                ldr_imm(3, r, SP, offsets::x(r))
            })
        });
        self.cache = target;
    }

    /// The guest virtual address of the access's first byte: the base
    /// register itself when the access is at its value, or computed into `a`
    /// (with `c` as a temporary).
    fn emit_va(&mut self, m: &Mem, literal: Option<u64>, a: Reg, c: Reg) -> Reg {
        if let Some(addr) = literal {
            emit::guest_va(&mut self.asm, a, addr, self.page << 12, c);
            return a;
        }
        let base = match m.rn {
            31 => {
                self.asm.emit(ldr_imm(3, a, SP, offsets::SP));
                a
            }
            18 => {
                self.asm.emit(ldr_imm(3, a, SP, offsets::x(18)));
                a
            }
            r => r,
        };
        if let Some((rm, option, amount)) = m.index_reg {
            let idx = if rm == 18 {
                self.asm.emit(ldr_imm(3, c, SP, offsets::x(18)));
                c
            } else {
                rm
            };
            self.asm.emit(add_ext(a, base, idx, option, amount));
            return a;
        }
        if m.pre && m.offset != 0 {
            self.asm.emit_all(add_const(a, base, m.offset, c));
            return a;
        }
        base
    }

    /// A fastmem address: the running window's base and the offset of `va`
    /// in it, as (base register, offset register). The base is loaded into
    /// `b` (or lives in X18, `fastmem::x18`). The offset is `va` itself
    /// once a test sent any `va` with a bit of 63..39 set to `slow` (an
    /// address outside the guest's 39-bit user range, a tagged pointer):
    /// so every such address takes the slow path, whose walk raises the
    /// guest's fault (or does the tagged access). The test is LSR + CBNZ,
    /// not TST: the host flags may hold the guest's NZCV.
    /// `fastmem::mask_mode` (measurements only): `c` = `va & WIN_MASK`, no
    /// test (such addresses alias into the window).
    fn emit_window_address(&mut self, va: Reg, b: Reg, c: Reg, slow: Label) -> (Reg, Reg) {
        let mask = crate::fastmem::mask_mode();
        if !mask {
            self.asm.emit(lsr_imm(c, va, crate::fastmem::win_bits()));
            self.asm.cbnz(true, c, slow);
        }
        let base = if crate::fastmem::x18() {
            18
        } else {
            self.asm.emit(ldr_imm(3, b, SP, offsets::FM_BASE));
            b
        };
        if mask {
            self.asm
                .emit(and_imm(true, c, va, crate::fastmem::win_mask()));
            (base, c)
        } else {
            (base, va)
        }
    }

    /// A kernel-window address (`fastmem::el1`): (base register, offset
    /// register) for EL1's access at `va`. Any `va` whose bits 63..kbits are
    /// not all set (the lower half, an address below the window, a tagged
    /// pointer) goes to `slow` first: `EON c, XZR, va, ASR #kbits` is zero
    /// exactly for the others (no flags: the host's hold the guest's). Then
    /// `fk_base + va` (wrapping) is `kwin + (va + 2^kbits)`, inside the
    /// window.
    ///
    /// With a window for the bottom of the kernel half only
    /// (`fastmem::kbottom`): `EOR c, va, #bits 63..36` is the window offset
    /// (zero high bits exactly for the kernel half), and `LSR b, c, #kbits`
    /// + `CBNZ` sends any `va` outside the window's 2^kbits to `slow`; then
    /// `[fk_base, c]`.
    fn emit_kernel_window_address(&mut self, va: Reg, b: Reg, c: Reg, slow: Label) -> (Reg, Reg) {
        if crate::fastmem::kbottom() {
            self.asm
                .emit(eor_imm(true, c, va, crate::fastmem::KHALF_MASK));
            self.asm.emit(lsr_imm(b, c, crate::fastmem::kbits()));
            self.asm.cbnz(true, b, slow);
            self.asm.emit(ldr_imm(3, b, SP, offsets::FK_BASE));
            return (b, c);
        }
        self.asm.emit(eon_asr_zr(c, va, crate::fastmem::kbits()));
        self.asm.cbnz(true, c, slow);
        self.asm.emit(ldr_imm(3, b, SP, offsets::FK_BASE));
        (b, va)
    }

    /// Whether this block's accesses go through a window: EL0 code with
    /// fastmem, or EL1 code with the kernel window.
    fn fm_any(&self) -> bool {
        (self.ctx.fastmem && self.ctx.el == 0) || self.fm_kernel()
    }

    fn fm_kernel(&self) -> bool {
        self.ctx.fastmem_el1 && self.ctx.el == 1
    }

    /// The software-TLB lookup for `total` bytes at the address in `va`: on a
    /// hit `b` holds the delta to the host address; a miss branches to `slow`.
    /// An access that may cross a page looks up the page of its last byte and
    /// compares the entry's tag with the page of its first, so one that
    /// crosses never matches. Uses `b` and `c`; `va` is left as it is.
    #[allow(clippy::too_many_arguments)]
    fn emit_tlb_check(
        &mut self,
        total: u32,
        crosses: bool,
        tlb: usize,
        va: Reg,
        b: Reg,
        c: Reg,
        slow: Label,
    ) {
        if crosses {
            self.asm.emit(add_imm(true, c, va, total - 1, false));
            self.asm.emit(ubfx(b, c, TLB_SHIFT, TLB_BITS));
        } else {
            self.asm.emit(ubfx(b, va, TLB_SHIFT, TLB_BITS));
        }
        let at = self.emit_tlb_entry(b, tlb);
        self.asm.emit(ldp(c, b, b, at));
        self.asm
            .emit(emit::sub_reg_shifted(c, c, va, LSR, TLB_SHIFT));
        self.asm.cbnz(true, c, slow);
    }

    /// Makes `b`, an entry's index in TLB `tlb`, the address its entry is
    /// loaded from at the offset this returns: the near table's (EL0 loads,
    /// see `CpuState::tlb`) in one instruction, any other's in two.
    fn emit_tlb_entry(&mut self, b: Reg, tlb: usize) -> i32 {
        if tlb == TLB_NEAR {
            self.asm.emit(sub_ext(b, SP, b, EXT_UXTX, 4));
            return -(std::mem::size_of::<TlbEntry>() as i32);
        }
        self.asm.emit(add_ext(b, SP, b, EXT_UXTX, 4));
        let below = offsets::tlb_below(tlb);
        debug_assert_eq!(below & 0xfff, 0);
        self.asm.emit(sub_imm(true, b, b, below >> 12, true));
        0
    }

    /// The access itself, at the host address in `b`: the guest's own
    /// instruction with that as its base and no offset (the writeback is done
    /// apart), or, `indexed`, a single register's at `va` plus the offset of
    /// its host page in `b`. `c` is scratch for X18 data, and `free`, when
    /// there is one, for a store-exclusive.
    fn emit_access(&mut self, m: &Mem, va: Reg, b: Reg, c: Reg, free: Option<Reg>, indexed: bool) {
        match m.kind {
            MemKind::Gpr | MemKind::Vec | MemKind::Pair | MemKind::VecPair => {
                let gpr = matches!(m.kind, MemKind::Gpr | MemKind::Pair);
                let pair = matches!(m.kind, MemKind::Pair | MemKind::VecPair);
                // Guest X18 as data goes through `c` (both of a pair's
                // registers, if both are X18: they are the same value).
                let x18 = (gpr && m.rt == 18) || (gpr && pair && m.rt2 == 18);
                let sub = |r: u32| if gpr && r == 18 { c } else { r };
                let (rt, rt2) = (sub(m.rt), sub(m.rt2));
                let w = if pair {
                    // LDP/STP (signed offset) of the same kind, at [b].
                    (m.word & 0xc440_0000) | 0x2900_0000 | rt2 << 10 | b << 5 | rt
                } else if indexed {
                    // LDR/STR (register offset) of the same size and kind, at
                    // [va, b].
                    (m.word & 0xc4c0_0000) | 0x3820_6800 | b << 16 | va << 5 | rt
                } else {
                    // LDUR/STUR of the same size and kind, at [b].
                    (m.word & 0xc4c0_0000) | 0x3800_0000 | b << 5 | rt
                };
                if x18 && !m.load {
                    self.asm.emit(ldr_imm(3, c, SP, offsets::x(18)));
                }
                self.asm.emit(w);
                if x18 && m.load {
                    self.asm.emit(str_imm(3, c, SP, offsets::x(18)));
                }
            }
            MemKind::VecStruct => {
                // The no-offset form at [b]; the writeback is done apart.
                self.asm
                    .emit((m.word & !(0x1f << 16) & !(1 << 23) & !(0x1f << 5)) | b << 5);
            }
            MemKind::LoadExclusive => {
                // The reservation's address first: `va` may be the guest's
                // base register, which the load overwrites when it is also
                // the destination (musl's `ldaxr w0, [x0]`). Recorded after
                // the load, the monitor held the loaded value instead, every
                // store-exclusive failed and the guest's retry loop spun
                // forever.
                self.asm.emit(str_imm(3, va, SP, offsets::MONITOR));
                if m.acquire {
                    self.asm.emit(ldar(m.size, m.rt, b));
                } else {
                    self.asm.emit(ldr_imm(m.size, m.rt, b, 0));
                }
                self.asm.emit(str_imm(3, m.rt, SP, offsets::MONITOR_VALUE));
            }
            MemKind::StoreExclusive => {
                // Succeeds only if the reservation is for this address and
                // memory still holds what the load-exclusive read; the check
                // and the store are one compare-and-swap.
                let fail = self.asm.label();
                let done = self.asm.label();
                self.asm.emit(ldr_imm(3, c, SP, offsets::MONITOR));
                self.asm.emit(emit::sub_reg(true, c, c, va));
                self.asm.cbnz(true, c, fail);
                // From here the address is not needed: `va` may be reused.
                let copy = free.unwrap_or(va);
                self.asm.emit(ldr_imm(3, c, SP, offsets::MONITOR_VALUE));
                self.asm.emit(mov(copy, c));
                self.asm.emit(cas(m.size, false, m.release, c, m.rt, b));
                self.asm.emit(emit::sub_reg(true, c, c, copy));
                self.asm.cbnz(true, c, fail);
                self.asm.emit(movz(false, m.rs, 0, 0));
                self.asm.b(done);
                self.asm.bind(fail);
                self.asm.emit(movz(false, m.rs, 1, 0));
                self.asm.bind(done);
                self.asm.emit(str_imm(3, XZR, SP, offsets::MONITOR));
            }
            MemKind::LoadAcquire | MemKind::StoreRelease => {
                let rt = if m.rt == 18 { c } else { m.rt };
                if m.load {
                    self.asm.emit(ldar(m.size, rt, b));
                    if m.rt == 18 {
                        self.asm.emit(str_imm(3, c, SP, offsets::x(18)));
                    }
                } else {
                    if m.rt == 18 {
                        self.asm.emit(ldr_imm(3, c, SP, offsets::x(18)));
                    }
                    self.asm.emit(stlr(m.size, rt, b));
                }
            }
            MemKind::Cas | MemKind::CasPair | MemKind::Atomic => {
                // The host's own instruction on the host address.
                self.asm.emit((m.word & !(0x1f << 5)) | b << 5);
            }
        }
    }

    /// The base register's update of a pre- or post-indexed access: the base
    /// plus the offset or the register (pre-indexed, that is the address). For
    /// SP and X18 it starts from `va`, which `emit_memory_with` keeps for it
    /// (the address, or the base itself when post-indexed); `c` and `free`
    /// are scratch.
    fn emit_writeback(&mut self, m: &Mem, va: Reg, c: Reg, free: Option<Reg>) {
        if !m.writeback {
            return;
        }
        let slot = match m.rn {
            31 => offsets::SP,
            18 => offsets::x(18),
            rn => {
                match m.wb_reg {
                    Some(18) => {
                        self.asm.emit(ldr_imm(3, c, SP, offsets::x(18)));
                        self.asm.emit(add_reg(true, rn, rn, c, LSL, 0));
                    }
                    Some(rm) => self.asm.emit(add_reg(true, rn, rn, rm, LSL, 0)),
                    None => self.asm.emit_all(add_const(rn, rn, m.offset, c)),
                }
                return;
            }
        };
        if m.pre {
            self.asm.emit(str_imm(3, va, SP, slot));
            return;
        }
        let tmp = free.unwrap_or(c);
        match m.wb_reg {
            Some(18) => {
                self.asm.emit(ldr_imm(3, c, SP, offsets::x(18)));
                self.asm.emit(add_reg(true, c, va, c, LSL, 0));
            }
            Some(rm) => self.asm.emit(add_reg(true, c, va, rm, LSL, 0)),
            None => self.asm.emit_all(add_const(c, va, m.offset, tmp)),
        }
        self.asm.emit(str_imm(3, c, SP, slot));
    }

    fn emit_dc_zva(&mut self, word: u32, rt: u32, pc: u64) {
        self.need(rt, true, false);
        let mut regs = Regs::default();
        if (19..=29).contains(&rt) {
            regs.push(rt);
        }
        if !self.ctx.fast_paths() {
            self.emit_slow_inline(word, pc, regs.as_slice());
            return;
        }
        let avoid = if rt < 31 { 1 << rt } else { 0 };
        let [a, b, c] = self.scratch(avoid);
        let cache = self.cache;
        let slow = self.asm.label();
        let resume = self.asm.label();
        match rt {
            31 => self.asm.emit(movz(true, a, 0, 0)),
            18 => {
                self.asm.emit(ldr_imm(3, a, SP, offsets::x(18)));
                self.asm.emit(and_imm(true, a, a, !63));
            }
            r => self.asm.emit(and_imm(true, a, r, !63)),
        }
        // A 64-byte aligned block never crosses a page.
        let fm = self.fm_any();
        let kfail = self.asm.label();
        let stores = self.asm.label();
        if fm {
            let (wb, off) = if self.fm_kernel() {
                // Outside the kernel window: the software TLB (below).
                self.emit_kernel_window_address(a, b, c, kfail)
            } else {
                self.emit_window_address(a, b, c, slow)
            };
            self.asm.emit(add_reg(true, b, wb, off, LSL, 0));
        } else {
            let tlb = tlb_index(self.ctx.el, TlbKind::Store);
            self.emit_tlb_check(64, false, tlb, a, b, c, slow);
            self.asm.emit(add_reg(true, b, b, a, LSL, 0));
        }
        if self.fm_kernel() {
            // The software TLB's check for a block outside the kernel window,
            // in the cold section, then the same stores at the host address
            // it gives (RAM's own mapping: they never fault).
            let was_cold = self.asm.is_cold();
            let over = self.asm.label();
            if was_cold {
                self.asm.b(over);
            }
            self.asm.set_cold(true);
            self.asm.bind(kfail);
            let tlb = tlb_index(self.ctx.el, TlbKind::Store);
            self.emit_tlb_check(64, false, tlb, a, b, c, slow);
            self.asm.emit(add_reg(true, b, b, a, LSL, 0));
            self.asm.b(stores);
            self.asm.set_cold(was_cold);
            if was_cold {
                self.asm.bind(over);
            }
        }
        self.asm.bind(stores);
        let (cold, start) = (self.asm.is_cold(), self.asm.here());
        for off in [0, 16, 32, 48] {
            self.asm.emit(stp(XZR, XZR, b, off));
        }
        if fm {
            let end = self.asm.here();
            self.fm_sites.push(FmSite {
                cold,
                start,
                end,
                slow,
            });
        }
        self.asm.bind(resume);
        self.slow.push(SlowSite {
            label: slow,
            resume,
            word,
            pc,
            cache,
            regs,
            pinned: self.pinned,
        });
    }

    /// The call into the memory slow path, with every register where a block
    /// boundary has it: stores the operand registers the Rust side reads from
    /// among X19..X29 (it reads the rest from the state the stub fills), and
    /// X30; then the BL with the site's literal in X17; then reloads those
    /// operands. X15..X17 are left in their slots.
    fn emit_slow_call(&mut self, word: u32, pc: u64, regs: &[Reg]) {
        for &r in regs {
            self.asm.emit(str_imm(3, r, SP, offsets::x(r)));
        }
        self.asm.emit(str_imm(3, 30, SP, offsets::x(30)));
        let literal = self.asm.label();
        let off = pc.wrapping_sub(self.page << 12);
        self.literals.push((literal, word, off, self.asm.is_cold()));
        self.asm.adr(17, literal);
        self.asm.bl_abs(self.ctx.stubs.mem);
        for &r in regs {
            self.asm.emit(ldr_imm(3, r, SP, offsets::x(r)));
        }
    }

    fn emit_slow_inline(&mut self, word: u32, pc: u64, regs: &[Reg]) {
        self.sync();
        keep(&mut self.asm, self.pinned, true);
        self.emit_slow_call(word, pc, regs);
        self.cache.loaded = 0;
        keep(&mut self.asm, self.pinned, false);
    }

    /// The out-of-line slow paths of the block's fast loads and stores, in
    /// the cold section, which their conditional branches reach directly (it
    /// is in the same segment of the code region); then the literals of every
    /// slow-path call, in the section of the call.
    fn emit_slow_sites(&mut self) {
        let sites = std::mem::take(&mut self.slow);
        self.asm.set_cold(true);
        for site in sites {
            self.asm.bind(site.label);
            emit_sync(&mut self.asm, site.cache);
            keep(&mut self.asm, site.pinned, true);
            self.emit_slow_call(site.word, site.pc, site.regs.as_slice());
            // The access's operands among X15..X17 are loaded where it
            // resumes (the slow path may have written one).
            pairs(site.cache.loaded, |r, both| {
                self.asm.emit(if both {
                    ldp(r, r + 1, SP, offsets::x(r) as i32)
                } else {
                    ldr_imm(3, r, SP, offsets::x(r))
                })
            });
            keep(&mut self.asm, site.pinned, false);
            self.asm.b(site.resume);
        }
        for cold in [true, false] {
            self.asm.set_cold(cold);
            for &(label, word, off, _) in self.literals.iter().filter(|l| l.3 == cold) {
                self.asm.bind(label);
                self.asm.emit_all([word, 0, off as u32, (off >> 32) as u32]);
            }
        }
        self.literals.clear();
    }

    // ------------------------------------------------------------ branches

    /// Leaves for the dispatcher at `next` if another thread asked this CPU to
    /// come back (`exit_request`); otherwise carries on. Borrows X16.
    fn exit_if_requested(&mut self, next: u64) {
        let go = self.asm.label();
        let cont = self.asm.label();
        self.asm.emit(str_imm(3, 16, SP, offsets::scratch(0)));
        // Order the requests after the loads before the ISB: a CPU that read
        // another's "code is ready" flag must also see the invalidation that
        // came before it. The exit and sync requests are one doubleword.
        self.asm.emit(DMB_ISHLD);
        self.asm.emit(ldr_imm(3, 16, SP, offsets::EXIT_REQUEST));
        self.asm.cbnz(true, 16, go);
        self.asm.emit(ldr_imm(3, 16, SP, offsets::scratch(0)));
        self.asm.b(cont);
        self.asm.bind(go);
        self.asm.emit(ldr_imm(3, 16, SP, offsets::scratch(0)));
        let (terminated, cache) = (self.terminated, self.cache);
        self.exit(Exit::Branch as u32, Next::Const(next), ExitInfo::default());
        (self.terminated, self.cache) = (terminated, cache);
        self.asm.bind(cont);
    }

    /// Continues at a constant guest address, with an optional link value for
    /// X30. `pc` is the branch's own address (to tell backward from forward).
    fn goto_const(&mut self, target: u64, link: Option<u64>, pc: u64) {
        if !self.ctx.fast_paths() {
            self.exit(
                Exit::Branch as u32,
                Next::Const(target),
                ExitInfo {
                    link,
                    ..Default::default()
                },
            );
            return;
        }
        self.sync();
        if let Some(ret) = link {
            emit::guest_va(&mut self.asm, 30, ret, self.page << 12, 31);
        }
        // With every register back in place, X15..X17 are scratch.
        if target >> 12 == self.page && target & 3 == 0 {
            // Same page: a branch the dispatcher can patch to the target block.
            let exit = self.asm.label();
            let site = self.asm.label();
            if target <= pc {
                // Backward: a chained loop must still let the CPU leave.
                self.asm.emit(ldr_imm(2, 16, SP, offsets::EXIT_REQUEST));
                self.asm.cbnz(false, 16, exit);
            }
            self.asm.bind(site);
            self.asm.b(exit);
            // The exit runs until the site is patched: it goes in the cold
            // section.
            self.asm.set_cold(true);
            self.asm.bind(exit);
            self.exit(
                Exit::Branch as u32,
                Next::Const(target),
                ExitInfo {
                    chain_site: Some(site),
                    ..Default::default()
                },
            );
            self.asm.set_cold(false);
            return;
        }
        // Another page: chained behind a guard, or through the jump cache. A
        // link value is a guest address already in a register.
        match link {
            Some(ret) => {
                self.asm
                    .emit_all(add_const(JUMP_REG, 30, target.wrapping_sub(ret) as i64, 17))
            }
            None => emit::guest_va(&mut self.asm, JUMP_REG, target, self.page << 12, 17),
        }
        if target & 3 == 0 {
            self.emit_guarded_chain(target <= pc);
        } else {
            self.asm
                .b_abs(self.ctx.stubs.jc_for(self.ctx.el.min(1) as usize, pc));
        }
        self.terminated = true;
    }

    /// A branch to the block for the guest address in X16, in another page,
    /// which the dispatcher patches to jump straight there, behind a guard.
    ///
    /// A block serves every virtual address its physical page is mapped at,
    /// so the target address, though a constant offset from the branch's,
    /// may be another page of code each time, or none. The guard compares a
    /// key -- the target address with the jump-cache key of the exception
    /// level XORed into its top bits (`CpuState::jc_key`) -- with the one the
    /// branch was patched for, kept in a literal with the branch's address.
    /// The key changes whenever the jump cache would drop an entry for the
    /// target: with the address space (an EL0 context number), and on every
    /// TLB or code invalidation that reaches the target (a new number or
    /// generation). So the branch is taken exactly when a jump-cache lookup
    /// would have found the block it goes to.
    ///
    /// A failed guard looks the target up in the jump cache instead, through
    /// the lookup that records the literal for the dispatcher to patch the
    /// branch and its key anew. A backward branch also tests the exit
    /// request, like one in its page.
    fn emit_guarded_chain(&mut self, backward: bool) {
        let el = self.ctx.el.min(1);
        let fail = self.asm.label();
        let site = self.asm.label();
        // Shared code: the literal holds the slot of the CPU's own key
        // instead of the key.
        let slot = self.ctx.guard_slots.map(|first| {
            let slot = first + self.guard_count;
            self.guard_count += 1;
            slot
        });
        self.asm.set_cold(true);
        let literal = self
            .asm
            .value_and_address_literal(slot.map_or(NEVER_KEY, |s| s as u64), site);
        self.asm.set_cold(false);
        self.asm.emit(ldr_imm(3, 17, SP, offsets::jc_key(el)));
        self.asm.emit(eor_reg(true, 17, 17, JUMP_REG, LSL, 0));
        match slot {
            None => self.asm.ldr_literal(15, literal),
            Some(slot) => {
                let at = slot * 8;
                assert!(at < 1 << 24, "guard slot {slot} out of reach");
                self.asm.emit(ldr_imm(3, 15, SP, offsets::GUARD_TABLE));
                // The ADD even for the first slots, so a copy of the block
                // can be given any slots (`slot_places`).
                let add = (self.asm.is_cold(), self.asm.here());
                self.asm.emit(add_imm(true, 15, 15, at >> 12, true));
                let ldr = (self.asm.is_cold(), self.asm.here());
                self.asm.emit(ldr_imm(3, 15, 15, at & 0xfff));
                self.slot_sites.push((add, ldr, literal));
            }
        }
        self.asm.emit(emit::sub_reg(true, 17, 17, 15));
        self.asm.cbnz(true, 17, fail);
        self.asm.emit(and_imm(true, 15, JUMP_REG, !0xfff));
        self.asm.emit(str_imm(3, 15, SP, offsets::PAGE_VA));
        // EL0's key is spoiled while an exit is requested (`CpuState::kick`):
        // the guard fails.
        if backward && (el != 0 || !crate::state::kick_key()) {
            self.asm.emit(ldr_imm(2, 17, SP, offsets::EXIT_REQUEST));
            self.asm.cbnz(false, 17, fail);
        }
        self.asm.bind(site);
        self.asm.b(fail);
        self.asm.set_cold(true);
        self.asm.bind(fail);
        self.asm.adr(15, literal);
        self.asm.b_abs(self.ctx.stubs.jc_chain[el as usize]);
        self.asm.set_cold(false);
    }

    /// Continues at the address in guest register `rn` (BR, BLR, RET at
    /// `pc`).
    fn goto_reg(&mut self, rn: u32, link: Option<u64>, ret: bool, pc: u64) {
        if !self.ctx.fast_paths() {
            self.exit(
                Exit::Branch as u32,
                Next::Reg(rn),
                ExitInfo {
                    link,
                    ..Default::default()
                },
            );
            return;
        }
        let el = self.ctx.el.min(1) as usize;
        // The return's lookup reads the PC from X30 itself; a RET that names
        // another register takes the indirect branch's.
        if ret && rn == 30 && link.is_none() {
            self.sync();
            if inline_jc_at(self.ctx.el) {
                self.emit_jc_inline(true, None);
            } else {
                self.asm.b_abs(self.ctx.stubs.jc_ret[el]);
            }
            self.terminated = true;
            return;
        }
        self.target_into_jump_reg(rn);
        if let Some(link) = link {
            emit::guest_va(&mut self.asm, 30, link, self.page << 12, 31);
        }
        self.jc_jump(pc, (link.is_none() || rn != 30).then_some(rn));
        self.terminated = true;
    }

    /// The jump-cache lookup of the PC in X16, every register in place: the
    /// block's own copy, or a branch to the region's for `pc`. Guest
    /// register `rn`, if any, still holds the PC.
    fn jc_jump(&mut self, pc: u64, rn: Option<u32>) {
        if inline_jc_at(self.ctx.el) {
            self.emit_jc_inline(false, rn);
        } else {
            let el = self.ctx.el.min(1) as usize;
            self.asm.b_abs(self.ctx.stubs.jc_for(el, pc));
        }
    }

    /// The block's own copy of the jump-cache lookup (`emit::jc_lookup`) of
    /// the PC in X16, or in X30 for a return (`ret`): the indirect branch it
    /// ends with is the site's own, for the CPU to predict, and no branch
    /// to a shared copy goes before it. A miss or an exit request goes on in
    /// the region's stubs.
    ///
    /// With EL0's exit requests spoiling its key (`state::kick_key`), a
    /// miss of X16 cannot recover the PC from the key (see `emit::jc_stubs`):
    /// it reloads it from guest register `rn` on its way to the stubs, or
    /// without one the lookup saves it in NEXT_PC first.
    fn emit_jc_inline(&mut self, ret: bool, rn: Option<u32>) {
        let el = self.ctx.el.min(1) as usize;
        let kick = el == 0 && crate::state::kick_key();
        let s = self.ctx.stubs;
        let kicked = if kick {
            // Not taken: the lookup tests no exit request.
            self.asm.label()
        } else if ret {
            self.far_label(s.jc_kicked_ret[el], 0)
        } else {
            self.far_label(s.jc_kicked[el], 0)
        };
        let reload = rn.and_then(|r| match r {
            15..=18 => Some(ldr_imm(3, JUMP_REG, SP, offsets::x(r))),
            30 => None,
            31 => Some(movz(true, JUMP_REG, 0, 0)),
            r => Some(mov(JUMP_REG, r)),
        });
        let mut save_pc = false;
        let miss = if ret {
            self.far_label(s.jc_miss_ret[el], 0)
        } else if !kick {
            self.far_label(s.jc_miss[el], 0)
        } else if let Some(word) = reload {
            self.far_label(s.jc_miss_pc[el], word)
        } else {
            save_pc = true;
            self.far_label(s.jc_miss_saved[el], 0)
        };
        emit::jc_lookup(
            &mut self.asm,
            el as u32,
            ret,
            false,
            jit_stats(),
            kick,
            save_pc,
            kicked,
            miss,
            None,
        );
    }

    /// The label of a branch after the block's code to `target`, after the
    /// instruction `pre` (0: none).
    fn far_label(&mut self, target: u64, pre: u32) -> Label {
        if let Some(&(_, _, l)) = self.far.iter().find(|f| f.0 == target && f.1 == pre) {
            return l;
        }
        let l = self.asm.label();
        self.far.push((target, pre, l));
        l
    }

    /// The branches `far_label` handed out, in the code section.
    fn emit_far(&mut self) {
        let cold = self.asm.is_cold();
        self.asm.set_cold(false);
        for (target, pre, l) in std::mem::take(&mut self.far) {
            self.asm.bind(l);
            if pre != 0 {
                self.asm.emit(pre);
            }
            self.asm.b_abs(target);
        }
        self.asm.set_cold(cold);
    }

    /// Puts every register back in place and guest register `rn` in X16, for
    /// the jump cache.
    fn target_into_jump_reg(&mut self, rn: u32) {
        self.need(rn, true, false);
        self.sync();
        match rn {
            JUMP_REG => {}
            15 | 17 => self.asm.emit(mov(JUMP_REG, rn)),
            18 => self.asm.emit(ldr_imm(3, JUMP_REG, SP, offsets::x(rn))),
            31 => self.asm.emit(movz(true, JUMP_REG, 0, 0)),
            r => self.asm.emit(mov(JUMP_REG, r)),
        }
    }

    /// A call (BL, or BLR to the address in `rn` when `target` is None) at
    /// `pc`: a host BL to the call's tail, which sets the link and goes to
    /// the target, with the code the call returns to right after the BL. So
    /// the CPU's return stack holds the host address of the return point: the
    /// jump cache finds that same address for the link value (it is the
    /// entry of the block for the instruction after the call), and the
    /// return's lookup jumps there with RET, which the CPU predicts. The
    /// block goes on from the return point as if it had just been entered.
    fn emit_call(&mut self, pc: u64, target: Option<u64>, rn: u32) {
        let link = pc.wrapping_add(4);
        if target.is_some() {
            self.sync();
        } else {
            // Before the BL, which overwrites X30 (BLR X30).
            self.target_into_jump_reg(rn);
        }
        let tail = self.asm.label();
        self.asm.bl(tail);
        self.calls.push((tail, link, pc, target, rn));
        self.cache = RegCache::default();
        // Only if the instruction there is translated next: what the block
        // ends with otherwise (a branch to the block for the link value) must
        // not be that block itself.
        self.returns_to = Some(link);
    }

    /// The calls' tails: the link value in X30, then the jump to the target.
    fn emit_call_tails(&mut self) {
        for (tail, link, pc, target, rn) in std::mem::take(&mut self.calls) {
            self.asm.bind(tail);
            self.cache = RegCache::default();
            match target {
                Some(target) => self.goto_const(target, Some(link), pc),
                None => {
                    emit::guest_va(&mut self.asm, 30, link, self.page << 12, 31);
                    self.jc_jump(pc, (rn != 30).then_some(rn));
                }
            }
        }
    }

    /// A conditional branch the block goes on past: every register back in
    /// place (as for any exit), then the branch to a tail after the block's
    /// code, which goes to the target; the code after the branch follows.
    fn emit_cond_branch_past(&mut self, word: u32, kind: CondKind, taken: u64, pc: u64) {
        if self.emit_self_loop(word, kind, taken, pc) {
            return;
        }
        let tail = self.asm.label();
        let at = self.cond_branch_to(word, kind, tail);
        self.cond_tails.push((tail, taken, pc, at));
    }

    /// The taken ways of the branches the block went on past: each from the
    /// registers in place, like a block's start.
    ///
    /// A forward branch in the page ends in a chain (a B the dispatcher
    /// patches) with a marker after it, never run: a UDF whose immediate is
    /// the distance back to the conditional branch, in words. When the
    /// dispatcher patches the B it also points the conditional branch
    /// straight at the target block if that is within its reach
    /// (`CodeCache::chain`), so the taken way is one branch as in the guest.
    /// Like any chain in the page, it goes when the page's code does.
    fn emit_cond_tails(&mut self) {
        for (tail, taken, pc, at) in std::mem::take(&mut self.cond_tails) {
            self.asm.bind(tail);
            self.cache = RegCache::default();
            let direct = taken >> 12 == self.page && taken & 3 == 0 && taken > pc;
            match at {
                Some(at) if direct && cond_direct() => {
                    let exit = self.asm.label();
                    let site = self.asm.label();
                    self.asm.bind(site);
                    let back = (self.asm.here() - at) / 4;
                    self.asm.b(exit);
                    if back <= 0xffff {
                        self.asm.emit(back);
                    }
                    self.asm.set_cold(true);
                    self.asm.bind(exit);
                    self.exit(
                        Exit::Branch as u32,
                        Next::Const(taken),
                        ExitInfo {
                            chain_site: Some(site),
                            ..Default::default()
                        },
                    );
                    self.asm.set_cold(false);
                }
                _ => self.goto_const(taken, None, pc),
            }
        }
        self.terminated = true;
    }

    /// A conditional branch back to the block's own start (a loop of one
    /// block): the exit-request test first, then the guest's branch straight
    /// to the block's entry, so a turn of the loop costs the test and the
    /// branch (it was the branch to a tail, the test and a chained B there).
    /// On a request the CPU leaves at the branch itself, which runs again
    /// from the dispatcher. Returns false (nothing emitted) for any other
    /// branch. `CRATE_JIT_SELF_LOOP=0`: off.
    fn emit_self_loop(&mut self, word: u32, kind: CondKind, taken: u64, pc: u64) -> bool {
        if !self.ctx.fast_paths() || !self_loop() || taken != self.start || taken & 3 != 0 {
            return false;
        }
        if self.asm.is_cold() || self.copying {
            return false;
        }
        let near = self.asm.here() + 64 < 30 * 1024;
        if matches!(kind, CondKind::Tbz { .. } | CondKind::Tbnz { .. }) && !near {
            return false;
        }
        let rt = match kind {
            CondKind::Cbz { rt, .. }
            | CondKind::Cbnz { rt, .. }
            | CondKind::Tbz { rt, .. }
            | CondKind::Tbnz { rt, .. } => rt,
            CondKind::Cond => 31,
        };
        // A scratch register for the test: one of X15..X17 that is not the
        // branch's operand nor a group's host base, which the code after the
        // branch (the way it falls through) still uses.
        let avoid = 1 << rt | self.pinned;
        if rt == 18 || [17, 16, 15].iter().all(|&c| avoid & 1 << c != 0) {
            return false;
        }
        self.need(rt, true, false);
        self.sync();
        let c = self.temp(1 << rt).expect("checked above");
        let exit = self.asm.label();
        self.asm.emit(ldr_imm(2, c, SP, offsets::EXIT_REQUEST));
        self.asm.cbnz(false, c, exit);
        let entry = self.entry;
        match kind {
            CondKind::Cond => self.asm.b_cond(word & 0xf, entry),
            CondKind::Cbz { sf, .. } => self.asm.cbz(sf, rt, entry),
            CondKind::Cbnz { sf, .. } => self.asm.cbnz(sf, rt, entry),
            CondKind::Tbz { bit, .. } => self.asm.tbz(rt, bit, entry),
            CondKind::Tbnz { bit, .. } => self.asm.tbnz(rt, bit, entry),
        }
        let (terminated, cache) = (self.terminated, self.cache);
        self.asm.set_cold(true);
        self.asm.bind(exit);
        self.exit(Exit::Branch as u32, Next::Const(pc), ExitInfo::default());
        self.asm.set_cold(false);
        (self.terminated, self.cache) = (terminated, cache);
        true
    }

    /// Syncs the registers and emits the branch of `kind` to `label`; returns
    /// the branch's offset if it is in the code section.
    fn cond_branch_to(&mut self, word: u32, kind: CondKind, label: Label) -> Option<u32> {
        let rt = match kind {
            CondKind::Cbz { rt, .. }
            | CondKind::Cbnz { rt, .. }
            | CondKind::Tbz { rt, .. }
            | CondKind::Tbnz { rt, .. } => rt,
            CondKind::Cond => 31,
        };
        self.need(rt, true, false);
        self.sync();
        let r = if rt == 18 {
            // Not a group's host base, which the code after the branch
            // still uses.
            let t = self.temp(0).expect("X15..X17 are not all pinned");
            self.asm.emit(ldr_imm(3, t, SP, offsets::x(18)));
            t
        } else {
            rt
        };
        let at = (!self.asm.is_cold()).then(|| self.asm.here());
        // TBZ and TBNZ reach 32 KiB: from a group's copy in the cold section,
        // or from far up a long block, the inverse test skips a B instead.
        let near = at.is_some_and(|here| {
            let rest = (self.ops.len() - self.at) as u32;
            here + rest * 64 + 4096 < 30 * 1024
        });
        match kind {
            CondKind::Cond => self.asm.b_cond(word & 0xf, label),
            CondKind::Cbz { sf, .. } => self.asm.cbz(sf, r, label),
            CondKind::Cbnz { sf, .. } => self.asm.cbnz(sf, r, label),
            CondKind::Tbz { bit, .. } if near => self.asm.tbz(r, bit, label),
            CondKind::Tbnz { bit, .. } if near => self.asm.tbnz(r, bit, label),
            CondKind::Tbz { bit, .. } | CondKind::Tbnz { bit, .. } => {
                let skip = self.asm.label();
                if matches!(kind, CondKind::Tbz { .. }) {
                    self.asm.tbnz(r, bit, skip);
                } else {
                    self.asm.tbz(r, bit, skip);
                }
                self.asm.b(label);
                self.asm.bind(skip);
                // Not the conditional branch to the tail: no direct chain.
                return None;
            }
        }
        at
    }

    fn emit_cond_branch(&mut self, word: u32, kind: CondKind, taken: u64, pc: u64) {
        if self.emit_self_loop(word, kind, taken, pc) {
            self.goto_const(pc.wrapping_add(4), None, pc);
            self.terminated = true;
            return;
        }
        let taken_label = self.asm.label();
        let rt = match kind {
            CondKind::Cbz { rt, .. }
            | CondKind::Cbnz { rt, .. }
            | CondKind::Tbz { rt, .. }
            | CondKind::Tbnz { rt, .. } => rt,
            CondKind::Cond => 31,
        };
        // Both ways leave the block, so every register goes back first (the
        // stores and loads leave the flags as they are). Then X16 is scratch,
        // for guest X18, which is virtual.
        self.need(rt, true, false);
        self.sync();
        let r = if rt == 18 {
            self.asm.emit(ldr_imm(3, 16, SP, offsets::x(18)));
            self.cache.loaded &= !(1 << 16);
            16
        } else {
            rt
        };
        match kind {
            CondKind::Cond => self.asm.b_cond(word & 0xf, taken_label),
            CondKind::Cbz { sf, .. } => self.asm.cbz(sf, r, taken_label),
            CondKind::Cbnz { sf, .. } => self.asm.cbnz(sf, r, taken_label),
            CondKind::Tbz { bit, .. } => self.asm.tbz(r, bit, taken_label),
            CondKind::Tbnz { bit, .. } => self.asm.tbnz(r, bit, taken_label),
        }
        self.goto_const(pc.wrapping_add(4), None, pc);
        self.asm.bind(taken_label);
        self.goto_const(taken, None, pc);
        self.terminated = true;
    }

    // ------------------------------------------------------------ system registers

    /// The system registers that are plain state, or the host's own, inlined.
    /// Returns false to leave the access to the dispatcher.
    fn emit_inline_sysreg(&mut self, read: bool, reg: u16, rt: u32, word: u32, _pc: u64) -> bool {
        use crate::state::offsets as o;
        let el1 = self.ctx.el == 1;
        // Registers that are plain fields of the state: the dispatcher reads
        // them where it needs them (ELR, SPSR and VBAR when it takes an
        // exception or returns from one).
        let state_slot = match reg {
            r if r == sr::TPIDR_EL0 => Some(o::TPIDR_EL0),
            r if r == sr::TPIDRRO_EL0 && (read || el1) => Some(o::TPIDRRO_EL0),
            _ if !el1 => None,
            r if r == sr::TPIDR_EL1 => Some(o::TPIDR_EL1),
            r if r == sr::SP_EL0 => Some(o::SP_EL0),
            r if r == sr::ELR_EL1 => Some(o::banked(offset_of!(Banked, elr_el1))),
            r if r == sr::SPSR_EL1 => Some(o::banked(offset_of!(Banked, spsr_el1))),
            r if r == sr::ESR_EL1 => Some(o::banked(offset_of!(Banked, esr_el1))),
            r if r == sr::FAR_EL1 => Some(o::banked(offset_of!(Banked, far_el1))),
            r if r == sr::VBAR_EL1 => Some(o::banked(offset_of!(Banked, vbar_el1))),
            r if r == sr::PAR_EL1 => Some(o::banked(offset_of!(Banked, par_el1))),
            r if r == sr::CPACR_EL1 => Some(o::banked(offset_of!(Banked, cpacr_el1))),
            r if r == sr::CONTEXTIDR_EL1 => {
                Some(o::MMU + offset_of!(MmuRegs, contextidr_el1) as u32)
            }
            r if r == sr::MDSCR_EL1 && read => Some(o::banked(offset_of!(Banked, mdscr_el1))),
            _ => None,
        };
        if let Some(off) = state_slot {
            if read {
                self.load_state_into(rt, off);
            } else {
                self.store_reg_to_state(rt, off);
            }
            return true;
        }
        let host_reg = reg == sr::NZCV
            || reg == sr::FPCR
            || reg == sr::FPSR
            || (read && (reg == sr::CNTVCT_EL0 || reg == sr::CNTPCT_EL0 || reg == sr::CNTFRQ_EL0));
        if host_reg {
            // The host register holds the guest's value (NZCV, FPCR, FPSR), or
            // the guest's counter is the host's (CNTVCT, CNTPCT, CNTFRQ).
            self.need(rt, !read, read);
            if rt == 18 {
                self.emit_x18_copy(word, &[0]);
            } else {
                self.asm.emit(word);
            }
            return true;
        }
        // Registers that are constants of the machine or of this CPU.
        let constant = match reg {
            _ if !read => None,
            r if r == sr::CURRENT_EL && el1 => Some(1 << 2),
            r if r == sr::DCZID_EL0 => Some(crate::backend::DCZID_EL0),
            r if r == sr::CTR_EL0 => Some(crate::backend::CTR_EL0),
            r if r == sr::MIDR_EL1 && el1 => Some(crate::backend::MIDR_EL1),
            r if r == sr::MPIDR_EL1 && el1 => {
                self.per_cpu = true;
                Some(self.ctx.mpidr)
            }
            _ => None,
        };
        if let Some(v) = constant {
            self.set_reg_const(rt, v);
            return true;
        }
        // The translation controls read back as their fields (writes change
        // what translations hold, so they go to the dispatcher).
        let mmu = |off: usize| Some(o::MMU + off as u32);
        let mmu_slot = match reg {
            _ if !read || !el1 => None,
            r if r == sr::SCTLR_EL1 => mmu(offset_of!(MmuRegs, sctlr_el1)),
            r if r == sr::TTBR0_EL1 => mmu(offset_of!(MmuRegs, ttbr0_el1)),
            r if r == sr::TTBR1_EL1 => mmu(offset_of!(MmuRegs, ttbr1_el1)),
            r if r == sr::TCR_EL1 => mmu(offset_of!(MmuRegs, tcr_el1)),
            r if r == sr::MAIR_EL1 => mmu(offset_of!(MmuRegs, mair_el1)),
            _ => None,
        };
        if let Some(off) = mmu_slot {
            self.load_state_into(rt, off);
            return true;
        }
        if reg == sr::DAIF && el1 {
            if read {
                self.load_state_into(rt, o::PSTATE);
                if rt != 31 {
                    let r = if rt == 18 { 16 } else { rt };
                    if rt == 18 {
                        self.asm.emit(str_imm(3, 16, SP, o::scratch(0)));
                        self.asm.emit(ldr_imm(3, 16, SP, o::x(18)));
                    }
                    self.asm.emit(and_imm(true, r, r, 0x3c0));
                    if rt == 18 {
                        self.asm.emit(str_imm(3, 16, SP, o::x(18)));
                        self.asm.emit(ldr_imm(3, 16, SP, o::scratch(0)));
                    }
                }
            } else {
                self.emit_daif_write(rt, _pc);
            }
            return true;
        }
        false
    }

    /// An access to a timer or interrupt-controller register (see
    /// `sysreg_by_call`) through the memory slow path's stub, which calls the
    /// same Rust handler the dispatcher would, on the state's copies of the
    /// registers, without leaving the block. If the access made an interrupt
    /// takeable (or anything else asked this CPU back), the handler has set
    /// the exit request, and the block leaves at the next instruction.
    fn emit_sysreg_call(&mut self, read: bool, rt: u32, word: u32, pc: u64) {
        self.need(rt, !read, read);
        let mut regs = Regs::default();
        if (19..=29).contains(&rt) {
            regs.push(rt);
        }
        self.emit_slow_inline(word, pc, regs.as_slice());
        // Leave at the next instruction if the call (or anyone) asked to; no
        // barrier, unlike at an ISB: the request that matters is this
        // thread's own.
        let go = self.asm.label();
        let cont = self.asm.label();
        self.asm.emit(str_imm(3, 16, SP, offsets::scratch(0)));
        self.asm.emit(ldr_imm(2, 16, SP, offsets::EXIT_REQUEST));
        self.asm.cbnz(false, 16, go);
        self.asm.emit(ldr_imm(3, 16, SP, offsets::scratch(0)));
        self.asm.b(cont);
        self.asm.set_cold(true);
        self.asm.bind(go);
        self.asm.emit(ldr_imm(3, 16, SP, offsets::scratch(0)));
        let (terminated, cache) = (self.terminated, self.cache);
        self.exit(
            Exit::Branch as u32,
            Next::Const(pc.wrapping_add(4)),
            ExitInfo::default(),
        );
        (self.terminated, self.cache) = (terminated, cache);
        self.asm.set_cold(false);
        self.asm.bind(cont);
    }

    /// An SVC at EL0 taken without leaving translated code: the exception
    /// entry the dispatcher's `take_exception` makes (ESR, ELR, SPSR, the
    /// stack pointer banked, EL1h with DAIF masked, the monitor cleared),
    /// then the jump-cache lookup of the vector. It leaves for the dispatcher
    /// as before when that must look first: self-hosted debug is active, or
    /// another CPU's instruction-cache invalidation waits for this context
    /// synchronization.
    fn emit_svc_inline(&mut self, imm: u32, pc: u64) {
        self.sync();
        let slow = self.asm.label();
        // X15..X17 are free: the guest's values are in their slots.
        self.asm.emit(ldr_imm(2, 15, SP, offsets::SYNC_REQUEST));
        self.asm.emit(ldr_imm(2, 16, SP, offsets::EXC_SLOW));
        self.asm.emit(orr_reg(false, 15, 15, 16, LSL, 0));
        self.asm.cbnz(false, 15, slow);
        self.asm.mov_imm(15, (0x15 << 26) | (1 << 25) | imm as u64);
        self.asm
            .emit(str_imm(3, 15, SP, banked(offset_of!(Banked, esr_el1))));
        emit::guest_va(&mut self.asm, 15, pc.wrapping_add(4), self.page << 12, 16);
        self.asm
            .emit(str_imm(3, 15, SP, banked(offset_of!(Banked, elr_el1))));
        // SPSR: the flags and PSTATE, whose only bits are SPSel, EL (0
        // here), DAIF and SS, where the SPSR has them.
        self.asm.emit(mrs(15, NZCV));
        self.asm.emit(ldr_imm(3, 16, SP, offsets::PSTATE));
        self.asm.emit(orr_reg(true, 15, 15, 16, LSL, 0));
        self.asm
            .emit(str_imm(3, 15, SP, banked(offset_of!(Banked, spsr_el1))));
        // EL1h, D, A, I and F masked, SS clear.
        self.asm.emit(and_imm(true, 16, 16, !PSTATE_SS_BIT));
        self.asm.emit(orr_imm(true, 16, 16, 0x3c0));
        self.asm.emit(orr_imm(true, 16, 16, 0b100));
        self.asm.emit(orr_imm(true, 16, 16, 0b1));
        self.asm.emit(str_imm(3, 16, SP, offsets::PSTATE));
        // SP_EL0 = SP; SP = SP_EL1.
        self.asm.emit(ldr_imm(3, 15, SP, offsets::SP));
        self.asm
            .emit(str_imm(3, 15, SP, banked(offset_of!(Banked, sp_el0))));
        self.asm
            .emit(ldr_imm(3, 15, SP, banked(offset_of!(Banked, sp_el1))));
        self.asm.emit(str_imm(3, 15, SP, offsets::SP));
        self.asm.emit(str_imm(3, XZR, SP, offsets::MONITOR));
        // The vector: VBAR, lower EL using AArch64, synchronous.
        self.asm.emit(ldr_imm(
            3,
            JUMP_REG,
            SP,
            banked(offset_of!(Banked, vbar_el1)),
        ));
        self.asm.emit(and_imm(true, JUMP_REG, JUMP_REG, !0x7ff));
        self.asm
            .emit(add_imm(true, JUMP_REG, JUMP_REG, 0x400, false));
        self.asm.b_abs(self.ctx.stubs.jc_for(1, pc));
        self.asm.set_cold(true);
        self.asm.bind(slow);
        self.exit(
            Exit::Call as u32,
            Next::Const(pc.wrapping_add(4)),
            ExitInfo {
                pc: Some(pc),
                syndrome: Some(((call_kind_code(CallKind::Svc) as u64) << 16) | imm as u64),
                ..Default::default()
            },
        );
        self.asm.set_cold(false);
        self.terminated = true;
    }

    /// An ERET at EL1 without leaving translated code, as the dispatcher's
    /// `eret` does it (the stack pointer unbanked for EL0, the monitor
    /// cleared, NZCV and PSTATE from the SPSR), then the jump-cache lookup of
    /// ELR at the EL it returns to. It leaves for the dispatcher as before
    /// when debug is active, an invalidation waits for this context
    /// synchronization, an interrupt may be pending (the return may unmask
    /// it), ELR is misaligned, or the SPSR is anything but EL0t, EL1t or EL1h
    /// with IL and SS clear. Uses no flags before it commits, so the slow
    /// way sees the guest's.
    fn emit_eret_inline(&mut self, pc: u64) {
        self.sync();
        let slow = self.asm.label();
        let el1 = self.asm.label();
        let to_el1 = self.asm.label();
        self.asm
            .emit(ldr_imm(3, 15, SP, banked(offset_of!(Banked, spsr_el1))));
        self.asm.emit(and_imm(true, 16, 15, 0b11000)); // M[4:3]: AArch32, EL2, EL3
        self.asm.cbnz(true, 16, slow);
        // (TBNZ reaches only 32 KiB, not the cold section.)
        self.asm.emit(and_imm(true, 16, 15, 0b10)); // M[1]: reserved
        self.asm.cbnz(true, 16, slow);
        self.asm.emit(and_imm(true, 16, 15, 0b11 << 20)); // SS, IL
        self.asm.cbnz(true, 16, slow);
        self.asm.emit(ldr_imm(2, 16, SP, offsets::IRQ_HINT));
        self.asm.cbnz(false, 16, slow);
        self.asm.emit(ldr_imm(2, 16, SP, offsets::SYNC_REQUEST));
        self.asm.emit(ldr_imm(2, 17, SP, offsets::EXC_SLOW));
        self.asm.emit(orr_reg(false, 16, 16, 17, LSL, 0));
        self.asm.cbnz(false, 16, slow);
        self.asm
            .emit(ldr_imm(3, 17, SP, banked(offset_of!(Banked, elr_el1))));
        self.asm.emit(and_imm(true, 16, 17, 3));
        self.asm.cbnz(true, 16, slow);
        // Returning to EL0: SP_EL1 = SP; SP = SP_EL0.
        self.asm.tbnz(15, 2, to_el1);
        self.asm.emit(ldr_imm(3, 16, SP, offsets::SP));
        self.asm
            .emit(str_imm(3, 16, SP, banked(offset_of!(Banked, sp_el1))));
        self.asm
            .emit(ldr_imm(3, 16, SP, banked(offset_of!(Banked, sp_el0))));
        self.asm.emit(str_imm(3, 16, SP, offsets::SP));
        self.asm.bind(to_el1);
        self.asm.emit(str_imm(3, XZR, SP, offsets::MONITOR));
        self.asm.emit(and_imm(true, 16, 15, 0xf000_0000));
        self.asm.emit(msr(NZCV, 16));
        // PSTATE: DAIF, EL (M[3:2]) and SPSel (M[0]); M[1] is clear.
        self.asm.emit(and_imm(true, 16, 15, 0x3c0));
        self.asm.emit(and_imm(true, 15, 15, 0xf));
        self.asm.emit(orr_reg(true, 15, 15, 16, LSL, 0));
        self.asm.emit(str_imm(3, 15, SP, offsets::PSTATE));
        self.asm.emit(mov(JUMP_REG, 17));
        self.asm.tbnz(15, 2, el1);
        self.asm.b_abs(self.ctx.stubs.jc_for(0, pc));
        self.asm.bind(el1);
        self.asm.b_abs(self.ctx.stubs.jc_for(1, pc));
        self.asm.set_cold(true);
        self.asm.bind(slow);
        self.exit(
            Exit::Exception as u32,
            Next::None,
            ExitInfo {
                pc: Some(pc),
                syndrome: Some(ERET_MARKER),
                ..Default::default()
            },
        );
        self.asm.set_cold(false);
        self.terminated = true;
    }

    /// Rt = the 64-bit state field at `off` (Rt may be X18 or the zero
    /// register).
    fn load_state_into(&mut self, rt: u32, off: u32) {
        self.need(rt, false, true);
        match rt {
            31 => {}
            18 => {
                self.asm.emit(str_imm(3, 16, SP, offsets::scratch(0)));
                self.asm.emit(ldr_imm(3, 16, SP, off));
                self.asm.emit(str_imm(3, 16, SP, offsets::x(18)));
                self.asm.emit(ldr_imm(3, 16, SP, offsets::scratch(0)));
            }
            r => self.asm.emit(ldr_imm(3, r, SP, off)),
        }
    }

    fn store_reg_to_state(&mut self, rt: u32, off: u32) {
        self.need(rt, true, false);
        match rt {
            18 => {
                self.asm.emit(str_imm(3, 16, SP, offsets::scratch(0)));
                self.asm.emit(ldr_imm(3, 16, SP, offsets::x(18)));
                self.asm.emit(str_imm(3, 16, SP, off));
                self.asm.emit(ldr_imm(3, 16, SP, offsets::scratch(0)));
            }
            r => self.asm.emit(str_imm(3, r, SP, off)),
        }
    }

    /// MSR DAIF, Xt: replaces PSTATE.DAIF; if that unmasks IRQ or FIQ while an
    /// interrupt may be pending, leaves for the dispatcher to take it.
    fn emit_daif_write(&mut self, rt: u32, pc: u64) {
        self.need(rt, true, false);
        self.asm.emit(stp(16, 17, SP, offsets::scratch(0) as i32));
        // The new bits first: Rt may be X16 or X17.
        match rt {
            31 => self.asm.emit(movz(true, 17, 0, 0)),
            18 => {
                self.asm.emit(ldr_imm(3, 17, SP, offsets::x(18)));
                self.asm.emit(and_imm(true, 17, 17, 0x3c0));
            }
            r => self.asm.emit(and_imm(true, 17, r, 0x3c0)),
        }
        self.asm.emit(ldr_imm(3, 16, SP, offsets::PSTATE));
        self.asm.emit(and_imm(true, 16, 16, !0x3c0));
        self.asm.emit(orr_reg(true, 16, 16, 17, LSL, 0));
        self.asm.emit(str_imm(3, 16, SP, offsets::PSTATE));
        // Unmasked I or F (bits 7:6 clear in the new value) and a hint set?
        self.asm.emit(eor_imm(true, 17, 17, 0xc0));
        self.asm.emit(and_imm(true, 17, 17, 0xc0));
        self.unmask_check(pc);
    }

    /// MSR DAIFSet/DAIFClr, #imm.
    fn emit_daif_imm(&mut self, set: bool, crm: u32, pc: u64) {
        let mask = ((crm as u64) & 0xf) << 6;
        if mask == 0 {
            return;
        }
        self.asm.emit(stp(16, 17, SP, offsets::scratch(0) as i32));
        self.asm.emit(ldr_imm(3, 16, SP, offsets::PSTATE));
        if set {
            self.asm.emit(orr_imm(true, 16, 16, mask));
            self.asm.emit(str_imm(3, 16, SP, offsets::PSTATE));
            self.asm.emit(ldp(16, 17, SP, offsets::scratch(0) as i32));
            return;
        }
        self.asm.emit(and_imm(true, 16, 16, !mask));
        self.asm.emit(str_imm(3, 16, SP, offsets::PSTATE));
        if mask & 0xc0 == 0 {
            self.asm.emit(ldp(16, 17, SP, offsets::scratch(0) as i32));
            return;
        }
        self.asm.emit(movz(true, 17, 1, 0));
        self.unmask_check(pc);
    }

    /// With X16/X17 borrowed (saved in scratch 0/1) and X17 non-zero when the
    /// write unmasked IRQ or FIQ: if an interrupt may be pending, exit to the
    /// dispatcher at the next instruction; otherwise restore and carry on.
    fn unmask_check(&mut self, pc: u64) {
        let cont = self.asm.label();
        let go = self.asm.label();
        self.asm.cbz(true, 17, cont);
        self.asm.emit(ldr_imm(2, 16, SP, offsets::IRQ_HINT));
        self.asm.cbnz(false, 16, go);
        self.asm.bind(cont);
        let done = self.asm.label();
        self.asm.emit(ldp(16, 17, SP, offsets::scratch(0) as i32));
        self.asm.b(done);
        self.asm.bind(go);
        self.asm.emit(ldp(16, 17, SP, offsets::scratch(0) as i32));
        let (terminated, cache) = (self.terminated, self.cache);
        self.exit(
            Exit::Branch as u32,
            Next::Const(pc.wrapping_add(4)),
            ExitInfo::default(),
        );
        (self.terminated, self.cache) = (terminated, cache);
        self.asm.bind(done);
    }
}

fn adds_imm(sf: bool, rd: Reg, rn: Reg, imm12: u32, shift12: bool) -> u32 {
    (sf as u32) << 31 | 0x3100_0000 | (shift12 as u32) << 22 | imm12 << 10 | rn << 5 | rd
}
fn subs_imm(sf: bool, rd: Reg, rn: Reg, imm12: u32, shift12: bool) -> u32 {
    (sf as u32) << 31 | 0x7100_0000 | (shift12 as u32) << 22 | imm12 << 10 | rn << 5 | rd
}
fn adds_ext(rd: Reg, rn: Reg, rm: Reg, option: u32, amount: u32) -> u32 {
    0xab20_0000 | rm << 16 | option << 13 | amount << 10 | rn << 5 | rd
}
fn subs_ext(rd: Reg, rn: Reg, rm: Reg, option: u32, amount: u32) -> u32 {
    0xeb20_0000 | rm << 16 | option << 13 | amount << 10 | rn << 5 | rd
}
fn eor_imm(sf: bool, rd: Reg, rn: Reg, value: u64) -> u32 {
    let f = logical_imm(value, sf).expect("not a logical immediate");
    (sf as u32) << 31 | 0x5200_0000 | f << 10 | rn << 5 | rd
}
const DMB_ISHLD: u32 = 0xd503_39bf;

/// LDAR of `size` (log2 bytes).
fn ldar(size: u32, rt: Reg, rn: Reg) -> u32 {
    size << 30 | 0x08df_fc00 | rn << 5 | rt
}
/// STLR of `size`.
fn stlr(size: u32, rt: Reg, rn: Reg) -> u32 {
    size << 30 | 0x089f_fc00 | rn << 5 | rt
}

/// Whether an EL1 access to `reg` goes through a call from the block (see
/// `Block::emit_sysreg_call`) rather than an exit: the generic timer's
/// CNTP/CNTV CTL, CVAL and TVAL (S3_3_C14_C2_0..2 and S3_3_C14_C3_0..2) and
/// the GICv3 CPU interface (S3_0_C12_C8..C12_*, and ICC_PMR_EL1 at
/// S3_0_C4_C6_0) -- every access a guest timer tick makes. Their handlers
/// change no translation, and the CPU's state only through its registers.
pub(crate) fn sysreg_by_call(reg: u16) -> bool {
    let (op0, op1, crn, crm, op2) = (
        reg >> 14,
        (reg >> 11) & 7,
        (reg >> 7) & 0xf,
        (reg >> 3) & 0xf,
        reg & 7,
    );
    match (op0, op1, crn) {
        (3, 3, 14) => (crm == 2 || crm == 3) && op2 <= 2,
        (3, 0, 12) => (8..=12).contains(&crm),
        (3, 0, 4) => crm == 6 && op2 == 0,
        _ => false,
    }
}

/// Whether SVC (from EL0) and ERET (at EL1) are taken in translated code
/// (`CRATE_JIT_FAST_EXC=0` sends them to the dispatcher, as before).
pub(crate) fn fast_exceptions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CRATE_JIT_FAST_EXC").map_or(true, |v| v != "0"))
}

/// Whether TLB invalidations at EL1 are done by a call from translated code
/// instead of an exit (`CRATE_JIT_FAST_TLBI=0` turns it off).
pub(crate) fn fast_tlbi() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CRATE_JIT_FAST_TLBI").map_or(true, |v| v != "0"))
}

/// TLBI (SYS with op1 0, CRn 8) at EL1.
pub(crate) fn is_tlbi_word(word: u32) -> bool {
    word & 0xfff8_f000 == 0xd508_8000
}

/// IC IVAU (SYS #3, C7, C5, #1).
pub(crate) fn is_ic_ivau_word(word: u32) -> bool {
    word & 0xffff_ffe0 == 0xd50b_7520
}

/// PSTATE.SS in `CpuState::pstate`.
const PSTATE_SS_BIT: u64 = 1 << 21;

/// The offset of a field of `Banked` (by its offset there) from SP.
const fn banked(off: usize) -> u32 {
    offsets::banked(off)
}

/// Whether an EL1 write of `reg` goes through a call from the block rather
/// than an exit: TTBR0_EL1, TTBR1_EL1 and CNTKCTL_EL1, which a context
/// switch writes (the
/// handler changes translations, the jump caches' keys and the ASID other
/// CPUs see, none of which needs the dispatcher; when chain keys must be
/// forgotten, it asks to leave at the next instruction). Off with
/// `CRATE_JIT_FAST_TLBI=0`.
pub(crate) fn sysreg_write_by_call(reg: u16) -> bool {
    (reg == sr::TTBR0_EL1 || reg == sr::TTBR1_EL1 || reg == sr::CNTKCTL_EL1) && fast_tlbi()
}

/// Whether `word` is an MRS or MSR (register), as opposed to the memory
/// instructions that also reach the memory stub.
pub(crate) fn is_sysreg_word(word: u32) -> bool {
    word & 0xffd0_0000 == 0xd510_0000
}

/// System-register encodings the translator inlines, packed as `SysReg`.
mod sr {
    const fn enc(op0: u16, op1: u16, crn: u16, crm: u16, op2: u16) -> u16 {
        (op0 << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2
    }
    pub const NZCV: u16 = enc(3, 3, 4, 2, 0);
    pub const DAIF: u16 = enc(3, 3, 4, 2, 1);
    pub const FPCR: u16 = enc(3, 3, 4, 4, 0);
    pub const FPSR: u16 = enc(3, 3, 4, 4, 1);
    pub const CURRENT_EL: u16 = enc(3, 0, 4, 2, 2);
    pub const SP_EL0: u16 = enc(3, 0, 4, 1, 0);
    pub const TPIDR_EL0: u16 = enc(3, 3, 13, 0, 2);
    pub const TPIDRRO_EL0: u16 = enc(3, 3, 13, 0, 3);
    pub const TPIDR_EL1: u16 = enc(3, 0, 13, 0, 4);
    pub const CNTFRQ_EL0: u16 = enc(3, 3, 14, 0, 0);
    pub const CNTPCT_EL0: u16 = enc(3, 3, 14, 0, 1);
    pub const CNTVCT_EL0: u16 = enc(3, 3, 14, 0, 2);
    pub const ELR_EL1: u16 = enc(3, 0, 4, 0, 1);
    pub const SPSR_EL1: u16 = enc(3, 0, 4, 0, 0);
    pub const ESR_EL1: u16 = enc(3, 0, 5, 2, 0);
    pub const FAR_EL1: u16 = enc(3, 0, 6, 0, 0);
    pub const VBAR_EL1: u16 = enc(3, 0, 12, 0, 0);
    pub const PAR_EL1: u16 = enc(3, 0, 7, 4, 0);
    pub const CPACR_EL1: u16 = enc(3, 0, 1, 0, 2);
    pub const CONTEXTIDR_EL1: u16 = enc(3, 0, 13, 0, 1);
    pub const MDSCR_EL1: u16 = enc(2, 0, 0, 2, 2);
    pub const DCZID_EL0: u16 = enc(3, 3, 0, 0, 7);
    pub const CTR_EL0: u16 = enc(3, 3, 0, 0, 1);
    pub const MIDR_EL1: u16 = enc(3, 0, 0, 0, 0);
    pub const MPIDR_EL1: u16 = enc(3, 0, 0, 0, 5);
    pub const SCTLR_EL1: u16 = enc(3, 0, 1, 0, 0);
    pub const TTBR0_EL1: u16 = enc(3, 0, 2, 0, 0);
    pub const TTBR1_EL1: u16 = enc(3, 0, 2, 0, 1);
    pub const CNTKCTL_EL1: u16 = enc(3, 0, 14, 1, 0);
    pub const TCR_EL1: u16 = enc(3, 0, 2, 0, 2);
    pub const MAIR_EL1: u16 = enc(3, 0, 10, 2, 0);
}

/// The bit-positions of the GPR operand fields a verbatim-copied instruction
/// uses -- Rd at 0, Rn at 5, Rm at 16, Ra at 10, as its class needs them.
/// Empty for anything with no GPR operand. Used only to find and rewrite guest
/// X18, which cannot live in the host's reserved x18.
pub fn gpr_field_positions(word: u32) -> &'static [u32] {
    const RD_RN: &[u32] = &[0, 5];
    const RD: &[u32] = &[0];
    const RN: &[u32] = &[5];
    const RD_RN_RM: &[u32] = &[0, 5, 16];
    const RD_RN_RM_RA: &[u32] = &[0, 5, 16, 10];
    const RN_RM: &[u32] = &[5, 16];
    match (word >> 25) & 0xf {
        // Data processing -- immediate. Add/sub, logical and bitfield take Rd and
        // Rn; move-wide only Rd; extract also Rm. (PC-rel and tagged add/sub are
        // decoded elsewhere, never as Copy.)
        0b1000 | 0b1001 => match (word >> 23) & 7 {
            0b010 | 0b100 | 0b110 => RD_RN,
            0b101 => RD,
            0b111 => RD_RN_RM,
            _ => &[],
        },
        // Data processing -- register.
        0b0101 | 0b1101 => {
            if (word >> 28) & 1 == 0 {
                // Logical, add/sub shifted, add/sub extended: Rd, Rn, Rm.
                RD_RN_RM
            } else {
                match (word >> 21) & 0xf {
                    0b0000 => RD_RN_RM, // add/sub with carry
                    0b0010 => {
                        // conditional compare: no Rd
                        if word & (1 << 11) == 0 { RN_RM } else { RN }
                    }
                    0b0100 => RD_RN_RM, // conditional select
                    0b0110 => {
                        // 1- / 2-source
                        if (word >> 30) & 1 == 1 {
                            RD_RN
                        } else {
                            RD_RN_RM
                        }
                    }
                    o if o & 0b1000 != 0 => RD_RN_RM_RA, // 3-source (Ra)
                    _ => RD_RN_RM,                       // unallocated: conservative
                }
            }
        }
        // Data processing -- SIMD and FP: only the transfers between general
        // and SIMD&FP registers name a general register.
        0b0111 | 0b1111 => simd_gpr_field(word),
        // MRS and MSR (register) keep Rt at bit 0.
        0b1010 | 0b1011 if word >> 22 == 0b11_0101_0100 && (word >> 20) & 1 == 1 => RD,
        _ => &[],
    }
}

/// The general-register field of a SIMD&FP instruction that has one: the
/// conversions between floating-point and integer or fixed-point (Rd for the
/// conversions to an integer and the moves out, Rn for the conversions from
/// an integer and the moves in), and DUP/INS (general) and SMOV/UMOV.
fn simd_gpr_field(word: u32) -> &'static [u32] {
    const RD: &[u32] = &[0];
    const RN: &[u32] = &[5];
    // Floating-point <-> integer / fixed-point: bits 30 = 0, 28:24 = 11110.
    if word & (1 << 30) == 0 && (word >> 24) & 0x1f == 0b11110 {
        let int_conv = word & (1 << 21) != 0;
        if int_conv && (word >> 10) & 0x3f != 0 {
            return &[]; // other FP data processing in this space
        }
        let rmode = (word >> 19) & 3;
        let opcode = (word >> 16) & 7;
        return match opcode {
            0b010 | 0b011 => RN,                             // SCVTF, UCVTF
            0b111 if int_conv => RN,                         // FMOV to FP
            0b110 if int_conv && rmode != 0b11 => RD,        // FMOV to general
            0b110 if int_conv => RD,                         // FJCVTZS
            0b000 | 0b001 | 0b100 | 0b101 if int_conv => RD, // FCVT*S/U
            0b000 | 0b001 => RD,                             // FCVTZS/U (fixed)
            _ => &[],
        };
    }
    // Advanced SIMD copy: 0 Q op 01110000 imm5 0 imm4 1 Rn Rd, op = 0.
    if word & (1 << 31) == 0
        && (word >> 21) & 0x1ff == 0b0_0111_0000
        && word & (1 << 15) == 0
        && word & (1 << 10) != 0
    {
        return match (word >> 11) & 0xf {
            0b0001 | 0b0011 => RN, // DUP (general), INS (general)
            0b0101 | 0b0111 => RD, // SMOV, UMOV
            _ => &[],
        };
    }
    &[]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_x18_operands() {
        let uses = |w: u32| gpr_field_positions(w).iter().any(|&p| (w >> p) & 31 == 18);
        // mov x4, x18 (orr x4, xzr, x18): x18 is Rm, not written.
        assert!(uses(0xaa1203e4));
        assert_eq!(gpr_field_positions(0xaa1203e4), &[0, 5, 16]);
        // add x18, x18, #1: x18 is Rd and Rn.
        assert!(uses(0x91000652));
        // movz x18, #0x1234: x18 is Rd only.
        assert!(uses(0xd2824692));
        assert_eq!(gpr_field_positions(0xd2824692), &[0]);
        // add x5, x6, x18 (shifted register): x18 is Rm.
        assert!(uses(0x8b120ca5));
        // madd x0, x1, x2, x18: x18 is Ra (3-source).
        assert!(uses(0x9b024820));
        assert_eq!(gpr_field_positions(0x9b024820), &[0, 5, 16, 10]);
        // add x0, x0, x1: no x18.
        assert!(!uses(0x8b010000));
        // A SIMD/FP word with no general register is never rewritten here.
        assert_eq!(gpr_field_positions(0x4e218400), &[] as &[u32]);
        // fmov x18, d3 ; fmov d3, x18 ; scvtf d0, x18 ; dup v1.2d, x18 ;
        // umov x18, v2.d[0] ; ins v0.d[1], x18
        assert_eq!(gpr_field_positions(0x9e660072), &[0]);
        assert_eq!(gpr_field_positions(0x9e670243), &[5]);
        assert_eq!(gpr_field_positions(0x9e620240), &[5]);
        assert_eq!(gpr_field_positions(0x4e080e41), &[5]);
        assert_eq!(gpr_field_positions(0x4e083c52), &[0]);
        assert_eq!(gpr_field_positions(0x4e181e40), &[5]);
        // fadd d18, d0, d1 names v18, not x18.
        assert_eq!(gpr_field_positions(0x1e612812), &[] as &[u32]);
        // mrs x18, nzcv ; msr fpcr, x18
        assert_eq!(gpr_field_positions(0xd53b4212), &[0]);
        assert_eq!(gpr_field_positions(0xd51b4412), &[0]);
    }

    fn block() -> Block {
        let ctx = Ctx {
            el: 1,
            fast: true,
            debug: false,
            stubs: Stubs::default(),
            mpidr: 0,
            guard_slots: None,
            fastmem: false,
            fastmem_el1: false,
        };
        Block::new(ctx, 0x4000_0000, Spare::default())
    }

    #[test]
    fn scratch_takes_x15_to_x17_then_what_the_block_overwrites() {
        let mut t = block();
        assert_eq!(t.scratch(0), [16, 17, 15]);
        assert_eq!(t.asm.here(), 0, "nothing to store");
        // X16 loaded and changed: stored before it is taken.
        t.need(16, false, true);
        assert_eq!(t.scratch(1 << 17), [16, 15, 14]);
        assert_eq!(t.cache.loaded, 0);
        // With X15..X17 operands: a register the rest of the block writes
        // before reading, then one it does not name, then any; stored in
        // pairs where they neighbour.
        let mut t = block();
        t.ahead = vec![(1 << 14 | 1 << 12, 1 << 12)];
        let start = t.asm.here();
        assert_eq!(t.scratch(HOME | 1 << 3), [12, 13, 11]);
        assert_eq!(t.cache.borrowed, 1 << 11 | 1 << 12 | 1 << 13);
        assert_eq!(t.asm.here() - start, 8, "stp x11, x12 and str x13");
        // Borrowed registers are reused, and reloaded when named.
        assert_eq!(t.scratch(HOME), [13, 12, 11]);
        t.need(12, true, false);
        t.need(11, false, true);
        assert_eq!(t.cache.borrowed, 1 << 13);
        t.sync();
        assert_eq!(
            t.cache,
            RegCache {
                loaded: 0,
                dirty: 0,
                borrowed: 0
            }
        );
    }

    #[test]
    fn a_prologue_and_struct_fields_take_one_check_each() {
        let pc = 0x4000_0000u64;
        let words = [
            0xa9bd7bfd, // stp x29, x30, [sp, #-48]!
            0x910003fd, // mov x29, sp
            0xa90153f3, // stp x19, x20, [sp, #16]
            0xf9400420, // ldr x0, [x1, #8]
            0xb9401022, // ldr w2, [x1, #16]
            0xf9400021, // ldr x1, [x1]: loads into its base, so it ends that group
            0xf9400423, // ldr x3, [x1, #8]: the new x1, alone
            0xa8c37bfd, // ldp x29, x30, [sp], #48
        ];
        let ops: Vec<_> = words
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let at = pc + 4 * i as u64;
                (decode::decode(w, at), w, at)
            })
            .collect();
        let (mut groups, mut member) = (Vec::new(), Vec::new());
        plan_groups(&ops, &mut groups, &mut member);
        assert_eq!(groups.len(), 1, "{groups:?}");
        let sp = groups[0];
        assert_eq!(
            (sp.base, sp.first, sp.last, sp.lo, sp.hi),
            (31, 0, 7, 0, 31)
        );
        assert!(sp.store);
        // Groups do not overlap: the accesses off x1 inside the stretch take
        // their own checks.
        assert_eq!(
            member,
            [Some(0), None, Some(0), None, None, None, None, Some(0)]
        );
        // The host base avoids what the stretch names.
        assert_eq!(sp.hb, 17);
        // Off x1 alone, the first three are a group (the third loads into
        // its base, and ends it).
        let (mut groups, mut member) = (Vec::new(), Vec::new());
        plan_groups(&ops[3..7], &mut groups, &mut member);
        assert_eq!(groups.len(), 1, "{groups:?}");
        let x1 = groups[0];
        assert_eq!((x1.base, x1.first, x1.last, x1.lo, x1.hi), (1, 0, 2, 0, 19));
        assert!(!x1.store);
        assert_eq!(member, [Some(0), Some(0), Some(0), None]);
    }

    #[test]
    fn an_el0_block_goes_on_past_a_tbz_whose_cold_copy_is_far() {
        let pc = 0x4000_0000u64;
        let words = [
            0xf940_0001, // ldr x1, [x0]
            0x3618_0082, // tbz x2, #3, +16
            0xf940_0403, // ldr x3, [x0, #8]
            0xf940_0805, // ldr x5, [x0, #16]
            0xd65f_03c0, // ret
        ];
        let ctx = Ctx {
            el: 0,
            ..block().ctx
        };
        let mut t = translate(ctx, pc, &words, 512, Spare::default());
        if superblock_branches() > 0 {
            assert_eq!(t.guest_len(), 5, "the block goes on past the TBZ");
        }
        // The group off x0 spans the TBZ, so its cold copy has one too, far
        // from the taken way's tail after the block: it must still reach.
        let base = 0x10_0000;
        t.asm.finish_split(base, base + 0x8_0000);
    }

    #[test]
    fn copies_read_and_write_what_they_name() {
        let x = |r: u32| 1u32 << r;
        // add x1, x2, x3 ; add x1, x1, #1 ; movk x5, #1 ; bfi x1, x2, #4, #8
        assert_eq!(copy_uses(0x8b030041), (x(2) | x(3), x(1)));
        assert_eq!(copy_uses(0x91000421), (x(1), x(1)));
        assert_eq!(copy_uses(0xf2800025), (x(5), x(5)));
        assert_eq!(copy_uses(0xb37c1c41), (x(1) | x(2), x(1)));
        // csel x0, x1, x2, eq ; ccmp x1, x2, #0, eq ; madd x0, x1, x2, x3
        assert_eq!(copy_uses(0x9a820020), (x(1) | x(2), x(0)));
        assert_eq!(copy_uses(0xfa420020), (x(1) | x(2), 0));
        assert_eq!(copy_uses(0x9b020c20), (x(1) | x(2) | x(3), x(0)));
        // rbit x0, x1 ; pacia x0, x1 (reads its destination)
        assert_eq!(copy_uses(0xdac00020), (x(1), x(0)));
        assert_eq!(copy_uses(0xdac10020), (x(0) | x(1), x(0)));
        // lslv x16, x24, x16
        assert_eq!(copy_uses(0x9ad02310), (x(16) | x(24), x(16)));
        // mrs x18, nzcv ; msr fpcr, x18 (a source, taken as written too) ;
        // fmov x18, d3 ; fmov d3, x18
        assert_eq!(copy_uses(0xd53b4212), (0, x(18)));
        assert_eq!(copy_uses(0xd51b4412), (x(18), x(18)));
        assert_eq!(copy_uses(0x9e660072), (0, x(18)));
        assert_eq!(copy_uses(0x9e670243), (x(18), 0));
        // cmp x1, x2 (subs xzr): no destination.
        assert_eq!(copy_uses(0xeb02003f), (x(1) | x(2), 0));
    }
}
