// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Stage-1 address translation (Arm ARM, VMSAv8-64): the guest's page-table
//! walk for the 4 KiB, 16 KiB and 64 KiB granules, with the access-permission
//! and access-flag checks. The translator calls this to fill its software TLB
//! and on every TLB miss; the guest's page size comes from its TCR, never from
//! configuration.
//!
//! It covers EL0 and EL1 stage-1 translation with one translation regime
//! (TTBR0/TTBR1 chosen by the top address bit). There is no stage 2 (no nested
//! guest) and no EL2/EL3 regime.

use crate_core::memory::GuestMemory;

use crate::state::MmuRegs;

/// What a translated access is for; it decides which permission bits matter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Access {
    Read,
    Write,
    Execute,
}

/// A translation fault, as its fault-status code and level go into ESR_EL1.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Fault {
    /// The 6-bit (I/D)FSC.
    pub fsc: u8,
    /// True for a write (the ESR's WnR bit for a data abort).
    pub write: bool,
}

impl Fault {
    const ADDRESS_SIZE: u8 = 0x00;
    const TRANSLATION: u8 = 0x04;
    const ACCESS_FLAG: u8 = 0x08;
    const PERMISSION: u8 = 0x0c;
    pub const ALIGNMENT: u8 = 0x21;

    fn at(base: u8, level: i32, write: bool) -> Fault {
        Fault {
            fsc: base | (level.clamp(0, 3) as u8),
            write,
        }
    }
}

/// A successful translation: the physical address and whether the page may be
/// written (so a store TLB entry is only filled for writable pages).
#[derive(Clone, Copy, Debug)]
pub struct Translation {
    pub pa: u64,
    pub writable: bool,
    pub page_shift: u32,
    /// log2 of the size of the mapping the walk ended at (a page, or a larger
    /// block), so a TLB invalidation of one address can drop every cached
    /// piece of the block.
    pub size_shift: u32,
    /// The mapping is global (nG clear): it does not belong to one ASID.
    pub global: bool,
}

const SCTLR_M: u64 = 1 << 0;

/// The granule chosen for a translation regime, with the per-level geometry.
#[derive(Clone, Copy)]
struct Granule {
    page_shift: u32,
    /// Bits resolved per level (page_shift - 3).
    bits: u32,
}

impl Granule {
    /// From TCR's two-bit TG field. TTBR0 and TTBR1 encode the granule
    /// differently, so the caller passes the decoded page shift.
    fn new(page_shift: u32) -> Self {
        Granule {
            page_shift,
            bits: page_shift - 3,
        }
    }

    /// The first (highest) level a walk of `ia` input bits starts at.
    fn start_level(&self, ia: u32) -> i32 {
        // Level L resolves bits [bottom .. bottom+bits), bottom = p + (3-L)*bits.
        // The start level is the highest level whose bottom is below `ia`.
        let mut level = 3i32;
        while level > 0 {
            let bottom = self.page_shift + ((3 - (level - 1)) as u32) * self.bits;
            if bottom >= ia {
                break;
            }
            level -= 1;
        }
        level
    }
}

/// TG0 (bits 15:14 of TCR): 0b00=4K, 0b01=64K, 0b10=16K.
fn tg0_page_shift(tcr: u64) -> Option<u32> {
    match (tcr >> 14) & 3 {
        0b00 => Some(12),
        0b01 => Some(16),
        0b10 => Some(14),
        _ => None,
    }
}

/// TG1 (bits 31:30 of TCR): 0b01=16K, 0b10=4K, 0b11=64K (a different map from TG0).
fn tg1_page_shift(tcr: u64) -> Option<u32> {
    match (tcr >> 30) & 3 {
        0b10 => Some(12),
        0b11 => Some(16),
        0b01 => Some(14),
        _ => None,
    }
}

/// The page shift the guest's TTBR0 regime uses, from TCR.TG0.
pub fn ttbr0_page_shift(regs: &MmuRegs) -> u32 {
    tg0_page_shift(regs.tcr_el1).unwrap_or(12)
}

/// The page shift of the half of the address space `va` is in (TTBR0's or
/// TTBR1's, by bit 55), from TCR: 12, 14 or 16 with the MMU on, 12 with it
/// off.
pub fn page_shift_of(regs: &MmuRegs, va: u64) -> u32 {
    if regs.sctlr_el1 & SCTLR_M == 0 {
        return 12;
    }
    let tg = if (va >> 55) & 1 == 0 {
        tg0_page_shift(regs.tcr_el1)
    } else {
        tg1_page_shift(regs.tcr_el1)
    };
    tg.unwrap_or(12)
}

/// The largest mapping that is one page of its granule (4, 16 or 64 KiB), as
/// log2 of its size; anything larger is a block, of 2 MiB or more.
pub const PAGE_MAX_SHIFT: u32 = 16;

/// The level of a walk whose descriptors `WalkCache` keeps: the one above
/// the pages, whose entries cover 2 MiB each with the 4 KiB granule.
const CACHED_LEVEL: i32 = 2;

/// Descriptors of recent walks at `CACHED_LEVEL`, by the region of address
/// space each covers, so a walk to another page of the same region reads one
/// descriptor instead of four. Only valid descriptors are kept; the guest
/// changes a valid one only by breaking it first and invalidating its TLB
/// entries (or, freeing an address space's tables, all of its entries), so
/// emptying this on those invalidations keeps it right; lower-half entries
/// are tagged with TTBR0's table, so a context switch keeps them.
///
/// A last-level TLBI (VALE1, VAALE1) leaves the tables' descriptors here, but
/// a block descriptor at this level *is* the last level: Linux unmaps a huge
/// page (2 MiB with 4 KiB pages, 32 MiB with 16 KiB ones) with one such TLBI.
/// So the lower half's blocks are not kept (a TLBI may be for an address
/// space whose table this CPU does not know, so it could not find them), and
/// the upper half's go by `forget_upper_block`.
/// It holds no permissions of its own: the walk checks them at the leaf.
pub struct WalkCache {
    tags: [u64; WALK_ENTRIES],
    /// For a lower-half region, the TTBR0 table base the descriptor was
    /// read under (0 for the upper half), so a context switch need not empty
    /// the cache: another address space's walks never match it, and its own
    /// find it again when it runs next.
    ctxs: [u64; WALK_ENTRIES],
    descs: [u64; WALK_ENTRIES],
}

const WALK_ENTRIES: usize = 128;

impl Default for WalkCache {
    fn default() -> Self {
        WalkCache {
            tags: [u64::MAX; WALK_ENTRIES],
            ctxs: [0; WALK_ENTRIES],
            descs: [0; WALK_ENTRIES],
        }
    }
}

impl WalkCache {
    /// Forgets every descriptor.
    pub fn clear(&mut self) {
        self.tags.fill(u64::MAX);
    }

    /// A last-level TLBI of the upper-half address `va`: the descriptor of its
    /// region goes if it is a block.
    pub fn forget_upper_block(&mut self, regs: &MmuRegs, va: u64) {
        let region = va >> (2 * page_shift_of(regs, va) - 3);
        let i = Self::index(region, 0);
        if self.tags[i] == region && self.ctxs[i] == 0 && self.descs[i] & 2 == 0 {
            self.tags[i] = u64::MAX;
        }
    }

    fn index(region: u64, ctx: u64) -> usize {
        (region ^ (ctx >> 12).wrapping_mul(0x9e37_79b9)) as usize % WALK_ENTRIES
    }

    fn get(&self, region: u64, ctx: u64) -> Option<u64> {
        let i = Self::index(region, ctx);
        (self.tags[i] == region && self.ctxs[i] == ctx).then(|| self.descs[i])
    }

    fn insert(&mut self, region: u64, ctx: u64, desc: u64) {
        let i = Self::index(region, ctx);
        self.tags[i] = region;
        self.ctxs[i] = ctx;
        self.descs[i] = desc;
    }
}

/// Translates guest virtual `va` for an access at `el` (0 or 1).
pub fn translate(
    mem: &GuestMemory,
    regs: &MmuRegs,
    el: u32,
    va: u64,
    access: Access,
) -> Result<Translation, Fault> {
    walk(mem, regs, el, va, access, None)
}

/// `translate`, starting from `cache` where it can and filling it.
pub fn translate_cached(
    mem: &GuestMemory,
    regs: &MmuRegs,
    el: u32,
    va: u64,
    access: Access,
    cache: &mut WalkCache,
) -> Result<Translation, Fault> {
    walk(mem, regs, el, va, access, Some(cache))
}

fn walk(
    mem: &GuestMemory,
    regs: &MmuRegs,
    el: u32,
    va: u64,
    access: Access,
    mut cache: Option<&mut WalkCache>,
) -> Result<Translation, Fault> {
    let write = access == Access::Write;
    if regs.sctlr_el1 & SCTLR_M == 0 {
        // The MMU is off: a flat map, and every access is permitted.
        return Ok(Translation {
            pa: va,
            writable: true,
            page_shift: ttbr0_page_shift(regs),
            size_shift: 64,
            global: true,
        });
    }

    let tcr = regs.tcr_el1;
    let t0sz = (tcr & 0x3f) as u32;
    let t1sz = ((tcr >> 16) & 0x3f) as u32;
    let epd0 = tcr & (1 << 7) != 0;
    let epd1 = tcr & (1 << 23) != 0;

    // The top bit picks the translation regime. VA bits above the input size
    // must be all zero (TTBR0) or all one (TTBR1), else a translation fault.
    let top = va >> 55 & 1;
    // Top Byte Ignore (TCR_EL1.TBI0/TBI1; TBID0/TBID1 keep it off for
    // instruction addresses): the top byte of a data address is a tag the
    // translation does not see. Linux sets TBI0, so a user pointer may carry
    // one.
    let (tbi, tbid) = if top == 0 { (37, 51) } else { (38, 52) };
    let va = if tcr >> tbi & 1 != 0 && !(access == Access::Execute && tcr >> tbid & 1 != 0) {
        untag(va)
    } else {
        va
    };
    let (ttbr, tnsz, page_shift, disabled) = if top == 0 {
        (regs.ttbr0_el1, t0sz, tg0_page_shift(tcr), epd0)
    } else {
        (regs.ttbr1_el1, t1sz, tg1_page_shift(tcr), epd1)
    };
    let Some(page_shift) = page_shift else {
        return Err(Fault::at(Fault::TRANSLATION, 0, write));
    };
    if disabled {
        return Err(Fault::at(Fault::TRANSLATION, 0, write));
    }
    let ia = 64 - tnsz;
    // Bits [63:ia] must match the regime's sign.
    let want = if top == 0 { 0 } else { (1u64 << (64 - ia)) - 1 };
    if (va >> ia) != want {
        return Err(Fault::at(Fault::TRANSLATION, 0, write));
    }

    let g = Granule::new(page_shift);
    let mut level = g.start_level(ia);
    let mut table = ttbr & 0xffff_ffff_fffe & !((1u64 << page_shift) - 1);
    // The output-address mask: bits [47:0] (PA size capped at 48 here).
    let oa_mask = ((1u64 << 48) - 1) & !((1u64 << page_shift) - 1);
    // The region one descriptor at the cached level covers (the address's
    // sign bits keep TTBR0's apart from TTBR1's).
    let region = va >> (page_shift + g.bits);
    // Lower-half descriptors belong to the address space of TTBR0's table.
    // (Its whole base: a start-level table may be smaller than a page.)
    let ctx = if top == 0 {
        ttbr & 0x0000_ffff_ffff_fffe | 1
    } else {
        0
    };
    let mut known = None;
    if level <= CACHED_LEVEL {
        if let Some(desc) = cache.as_ref().and_then(|c| c.get(region, ctx)) {
            level = CACHED_LEVEL;
            known = Some(desc);
        }
    }

    loop {
        let bottom = page_shift + ((3 - level) as u32) * g.bits;
        // The index may be narrower than `bits` at the start level.
        let index_bits = (ia - bottom).min(g.bits);
        let index = (va >> bottom) & ((1 << index_bits) - 1);
        let entry_addr = table + index * 8;
        let desc = match known.take() {
            Some(desc) => desc,
            None => {
                let desc = mem
                    .read_u64(entry_addr)
                    .map_err(|_| Fault::at(Fault::ADDRESS_SIZE, level, write))?;
                let is_table = desc & 3 == 3;
                let upper_block = desc & 3 == 1 && top == 1;
                if level == CACHED_LEVEL && (is_table || upper_block) {
                    if let Some(c) = cache.as_mut() {
                        c.insert(region, ctx, desc);
                    }
                }
                desc
            }
        };

        if desc & 1 == 0 {
            // Bit 0 clear: an invalid descriptor.
            return Err(Fault::at(Fault::TRANSLATION, level, write));
        }
        let is_table = desc & 2 != 0 && level < 3;
        let is_block = desc & 2 == 0 && level < 3;
        let is_page = desc & 3 == 3 && level == 3;
        if is_table {
            table = desc & oa_mask;
            level += 1;
            continue;
        }
        if !is_block && !is_page {
            // A block at level 3, or bits 0b01 at level 3: invalid.
            return Err(Fault::at(Fault::TRANSLATION, level, write));
        }

        // A leaf. Assemble the output address from the descriptor and the
        // low bits of the virtual address.
        let block_mask = (1u64 << bottom) - 1;
        let pa = (desc & oa_mask & !block_mask) | (va & block_mask);

        // Access flag (bit 10) and permissions (AP[2:1] in bits 7:6).
        if desc & (1 << 10) == 0 {
            return Err(Fault::at(Fault::ACCESS_FLAG, level, write));
        }
        let ap = ((desc >> 6) & 3) as u32;
        let pxn = desc & (1 << 53) != 0;
        let uxn = desc & (1 << 54) != 0;
        let el0_write = ap == 0b01;
        let (read_ok, write_ok, exec_ok) = permissions(el, ap, pxn, uxn, el0_write, regs.sctlr_el1);

        let ok = match access {
            Access::Read => read_ok,
            Access::Write => write_ok,
            Access::Execute => exec_ok,
        };
        if !ok {
            return Err(Fault::at(Fault::PERMISSION, level, write));
        }
        return Ok(Translation {
            pa,
            writable: write_ok,
            page_shift,
            size_shift: bottom,
            global: desc & (1 << 11) == 0,
        });
    }
}

/// `va` with its top byte replaced by copies of bit 55, the address a
/// translation sees with Top Byte Ignore.
pub fn untag(va: u64) -> u64 {
    (((va << 8) as i64) >> 8) as u64
}

/// Whether `va`'s top byte is a tag (not copies of bit 55): such an address
/// is never put in a software TLB, whose entries a TLBI (which names VA
/// bits 55..12) could not find.
pub fn tagged(va: u64) -> bool {
    untag(va) != va
}

/// Read/write/execute permission at the current EL from AP and the execute-
/// never bits. The architecture forces no execute on a region writable at EL0
/// when seen from EL1, and SCTLR.WXN turns any writable region execute-never.
fn permissions(
    el: u32,
    ap: u32,
    pxn: bool,
    uxn: bool,
    el0_write: bool,
    sctlr: u64,
) -> (bool, bool, bool) {
    // AP[2:1]: bit1 (value 0b01/0b11) grants EL0; bit2 (0b10/0b11) is read-only.
    let el0 = ap & 1 != 0;
    let read_only = ap & 2 != 0;
    let wxn = sctlr & (1 << 19) != 0;

    let (read, write) = if el == 0 {
        if el0 {
            (true, !read_only)
        } else {
            (false, false)
        }
    } else {
        // EL1 always reads; it writes unless read-only.
        (true, !read_only)
    };

    let xn = if el == 0 {
        uxn || !el0 // a page EL0 cannot read, it cannot execute
    } else {
        pxn || el0_write // EL0-writable is privileged-execute-never
    };
    let exec = !xn && read && !(wxn && write);
    (read, write, exec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate_core::memory::{HeapRam, RamBlock};

    const RAM: u64 = 0x4000_0000;

    fn memory() -> (Arc<GuestMemory>, u64) {
        let block: Arc<dyn RamBlock> = Arc::new(HeapRam::new(0x20_0000).unwrap());
        let mem = Arc::new(GuestMemory::new(vec![(RAM, block)]).unwrap());
        (mem, RAM)
    }

    /// Builds a flat identity map with one leaf for `va` at the given granule
    /// and returns TCR/TTBR0 for it.
    fn identity_map(mem: &GuestMemory, base: u64, page_shift: u32, va: u64, ap: u32) -> (u64, u64) {
        let bits = page_shift - 3;
        let ia = 48u32;
        let g = Granule::new(page_shift);
        let start = g.start_level(ia);
        // Each level gets its own table page.
        let mut tables = Vec::new();
        for i in 0..=(3 - start) {
            tables.push(base + (i as u64) * (1 << page_shift));
        }
        let leaf_table = *tables.last().unwrap();
        let mut level = start;
        let mut table_phys = tables[0];
        let mut ti = 0;
        while level < 3 {
            let bottom = page_shift + ((3 - level) as u32) * bits;
            let index_bits = (ia - bottom).min(bits);
            let index = (va >> bottom) & ((1 << index_bits) - 1);
            let next = tables[ti + 1];
            mem.write_u64(table_phys + index * 8, next | 3).unwrap();
            table_phys = next;
            ti += 1;
            level += 1;
        }
        // The level-3 page descriptor: AF set, SH, AttrIndx 0, AP.
        let index = (va >> page_shift) & ((1 << bits) - 1);
        let desc = (va & !((1u64 << page_shift) - 1)) | 3 | (1 << 10) | ((ap as u64) << 6);
        mem.write_u64(leaf_table + index * 8, desc).unwrap();

        let tg0 = match page_shift {
            12 => 0,
            14 => 2,
            16 => 1,
            _ => unreachable!(),
        };
        // TCR for the test map: T0SZ = 16 (a 48-bit input) and this granule's
        // TG0; the MMU is turned on through SCTLR in `regs`, not here.
        let tcr = 16 | (tg0 << 14);
        (tcr, tables[0])
    }

    fn regs(tcr: u64, ttbr0: u64) -> MmuRegs {
        MmuRegs {
            sctlr_el1: SCTLR_M,
            ttbr0_el1: ttbr0,
            tcr_el1: tcr,
            ..Default::default()
        }
    }

    #[test]
    fn top_byte_ignore_untags_data_addresses() {
        let (mem, base) = memory();
        let va = 0x4008_0000;
        let (tcr, ttbr0) = identity_map(&mem, base + 0x10_0000, 12, va, 0b01);
        let tagged = va | 0xa5 << 56;
        let r = regs(tcr, ttbr0);
        assert!(
            translate(&mem, &r, 0, tagged, Access::Read).is_err(),
            "TBI0 clear"
        );
        let r = regs(tcr | 1 << 37, ttbr0);
        for el in [0, 1] {
            let t = translate(&mem, &r, el, tagged + 8, Access::Read).unwrap();
            assert_eq!(t.pa, va + 8);
            assert!(translate(&mem, &r, el, tagged, Access::Write).is_ok());
        }
        // Bits 55..48 are not the tag: still a fault.
        assert!(translate(&mem, &r, 0, va | 1 << 50, Access::Read).is_err());
        // TBID0: instruction addresses keep their top byte (the page is
        // EL0-writable, so EL1 may not execute it anyway: a permission fault
        // if the walk got there, a translation fault at level 0 if not).
        let fetch = |r: &MmuRegs| {
            translate(&mem, r, 1, tagged, Access::Execute)
                .unwrap_err()
                .fsc
        };
        assert_eq!(fetch(&r) & 0x3c, Fault::PERMISSION);
        let r = regs(tcr | 1 << 37 | 1 << 51, ttbr0);
        assert_eq!(fetch(&r), Fault::TRANSLATION);
        assert!(translate(&mem, &r, 1, tagged, Access::Read).is_ok());
        assert_eq!(untag(0x5a00_0000_1234_5000), 0x1234_5000);
        assert_eq!(untag(0x5aff_ffff_1234_5000), 0xffff_ffff_1234_5000);
        assert!(super::tagged(0x0100_0000_0000_0000) && !super::tagged(0xffff_0000_0000_0000));
    }

    #[test]
    fn mmu_off_is_flat() {
        let (mem, _) = memory();
        let r = MmuRegs::default();
        let t = translate(&mem, &r, 1, 0x1234, Access::Write).unwrap();
        assert_eq!(t.pa, 0x1234);
    }

    #[test]
    fn walks_each_granule() {
        for &ps in &[12u32, 14, 16] {
            let (mem, base) = memory();
            let va = 0x4008_1240 & !((1u64 << ps) - 1);
            let (tcr, ttbr0) = identity_map(&mem, base + 0x10_0000, ps, va, 0b01);
            let r = regs(tcr, ttbr0);
            let t = translate(&mem, &r, 1, va + 0x30, Access::Read).unwrap();
            assert_eq!(t.pa, va + 0x30, "granule {ps}");
            assert_eq!(t.page_shift, ps);
            assert!(translate(&mem, &r, 0, va, Access::Read).is_ok());
        }
    }

    #[test]
    fn faults_on_an_unmapped_page() {
        let (mem, base) = memory();
        let va = 0x4008_0000;
        let (tcr, ttbr0) = identity_map(&mem, base + 0x10_0000, 12, va, 0b01);
        let r = regs(tcr, ttbr0);
        let f = translate(&mem, &r, 1, va + 0x1_0000, Access::Read).unwrap_err();
        assert_eq!(f.fsc & 0x3c, Fault::TRANSLATION, "a translation fault");
    }

    #[test]
    fn honours_permissions() {
        let (mem, base) = memory();
        let va = 0x4008_0000;
        // AP 0b10: EL1 read-only, EL0 no access.
        let (tcr, ttbr0) = identity_map(&mem, base + 0x10_0000, 12, va, 0b10);
        let r = regs(tcr, ttbr0);
        assert!(translate(&mem, &r, 1, va, Access::Read).is_ok());
        assert_eq!(
            translate(&mem, &r, 1, va, Access::Write).unwrap_err().fsc & 0x3c,
            Fault::PERMISSION
        );
        assert_eq!(
            translate(&mem, &r, 0, va, Access::Read).unwrap_err().fsc & 0x3c,
            Fault::PERMISSION
        );
    }

    #[test]
    fn a_cached_walk_reads_only_the_leaf() {
        for &ps in &[12u32, 14, 16] {
            let (mem, base) = memory();
            let va = 0x4008_1240 & !((1u64 << ps) - 1);
            let tables = base + 0x10_0000;
            let (tcr, ttbr0) = identity_map(&mem, tables, ps, va, 0b01);
            let r = regs(tcr, ttbr0);
            let mut cache = WalkCache::default();
            for _ in 0..2 {
                let t = translate_cached(&mem, &r, 1, va + 0x30, Access::Read, &mut cache);
                assert_eq!(t.unwrap().pa, va + 0x30, "granule {ps}");
            }
            // Take away every level above the leaf table: the cached walk
            // still finds the page; an uncached one, or one after the cache
            // is emptied, does not.
            let levels = 3 - Granule::new(ps).start_level(48) as u64;
            let leaf_table = tables + levels * (1 << ps);
            for t in (tables..leaf_table).step_by(8) {
                mem.write_u64(t, 0).unwrap();
            }
            let t = translate_cached(&mem, &r, 1, va + 0x30, Access::Read, &mut cache);
            assert_eq!(t.unwrap().pa, va + 0x30);
            assert!(translate(&mem, &r, 1, va, Access::Read).is_err());
            cache.clear();
            assert!(translate_cached(&mem, &r, 1, va, Access::Read, &mut cache).is_err());
        }
    }

    #[test]
    fn a_cached_walk_still_checks_the_leaf() {
        let (mem, base) = memory();
        let va = 0x4008_0000;
        let (tcr, ttbr0) = identity_map(&mem, base + 0x10_0000, 12, va, 0b01);
        let r = regs(tcr, ttbr0);
        let mut cache = WalkCache::default();
        assert!(translate_cached(&mem, &r, 1, va, Access::Read, &mut cache).is_ok());
        // Another page of the same 2 MiB, never mapped, and the page itself
        // once unmapped: the leaf is read on every walk.
        let other = translate_cached(&mem, &r, 1, va + 0x1000, Access::Read, &mut cache);
        assert_eq!(other.unwrap_err().fsc, Fault::TRANSLATION | 3);
        let leaf = base + 0x10_0000 + 3 * 0x1000;
        mem.write_u64(leaf + ((va >> 12) & 0x1ff) * 8, 0).unwrap();
        let gone = translate_cached(&mem, &r, 1, va, Access::Read, &mut cache);
        assert_eq!(gone.unwrap_err().fsc, Fault::TRANSLATION | 3);
    }

    #[test]
    fn access_flag_faults() {
        let (mem, base) = memory();
        let va = 0x4008_0000;
        let (tcr, ttbr0) = identity_map(&mem, base + 0x10_0000, 12, va, 0b01);
        // Clear AF on the leaf.
        let leaf = base + 0x10_0000 + 3 * 0x1000;
        let index = (va >> 12) & 0x1ff;
        let desc = mem.read_u64(leaf + index * 8).unwrap() & !(1 << 10);
        mem.write_u64(leaf + index * 8, desc).unwrap();
        let r = regs(tcr, ttbr0);
        assert_eq!(
            translate(&mem, &r, 1, va, Access::Read).unwrap_err().fsc & 0x3c,
            Fault::ACCESS_FLAG
        );
    }
}
