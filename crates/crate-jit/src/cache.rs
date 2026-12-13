// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Translated code: one region of executable memory per CPU, the shared stubs
//! at its start, and the blocks after them. The region is used in segments of
//! a MiB: the code that runs fills a segment upwards from its start, and each
//! block's cold code (its slow paths and the exits it takes until a chain is
//! patched) fills it downwards from its end, so the code that runs is packed
//! together for the CPU's instruction cache, yet a block's conditional
//! branches (which reach a MiB) go straight to its cold code.
//!
//! A block is found by the physical address its guest PC translated to and
//! the mode it was translated for (its exception level, and whether debug
//! made it a single instruction). Translated code computes every guest
//! virtual address it needs (PC-relative values, link values, branch
//! targets) from the run-time page of the block, so one translation serves
//! every virtual address its physical page is mapped at: the same library
//! code in every process, at whatever address each process's layout puts it.
//!
//! The cache also keeps, per 4 KiB physical page, the blocks translated from
//! it, so an instruction-cache invalidation of that page drops exactly those.
//! Blocks never cross a page, so an unguarded chain (a patched branch from one
//! block to another) never leaves its page, and dropping a page's blocks
//! drops every such chain into them. A chain to another page has a guard
//! whose key the invalidation changes (see `translate`).
//!
//! The CPUs of one machine each have their own cache -- chains, guards and
//! the stubs they branch to are each CPU's own, and only its thread writes
//! or drops them -- but they share the work of translating (`Templates`):
//! a block one CPU translated is kept, unassembled, for the others to place
//! in their own regions instead of decoding and translating the same guest
//! code again. A template is used only if the guest words it was translated
//! from are still the words at its physical address, so it needs no
//! invalidation of its own: a CPU that would translate rewritten code
//! finds the template stale and translates afresh.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate_host::jit::JitRegion;

use crate::asm::*;
use crate::emit::{self, Stubs};
use crate::translate::{self, Ctx};

/// Identifies a translation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BlockKey {
    pub pa: u64,
    /// The exception level in bits 1:0, and bit 2 for single-instruction
    /// (debug) blocks.
    pub mode: u32,
}

/// A small, fast hasher for the cache's integer keys.
#[derive(Default)]
pub struct FastHasher(u64);

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

/// How many guest instructions a block may hold before it is cut off.
const MAX_BLOCK: usize = 512;

/// The most of a region a cache uses. Blocks branch to the stubs at the
/// region's start with B and BL, which reach 128 MiB back.
pub const MAX_REGION: usize = 128 << 20;

/// The size of a segment: as far as CBNZ and B.cond reach.
const SEGMENT: usize = 1 << 20;

/// Translated host code for one CPU.
pub struct CodeCache {
    region: JitRegion,
    /// How much of the region is used: all of it up to `MAX_REGION`.
    capacity: usize,
    /// The size of a segment: `SEGMENT`, or the whole capacity if smaller.
    segment: usize,
    /// Next free byte in the region for the code that runs, which grows up
    /// from the stubs, then from the start of each segment.
    cursor: usize,
    /// Where the current segment's cold code (slow paths, exits taken once)
    /// starts: it grows down from the segment's end, so it stays out of the
    /// way of the code that runs and within reach of its branches.
    cold: usize,
    /// Every live block, by key, to the offset of its entry.
    blocks: FastMap<BlockKey, usize>,
    /// The keys of the live blocks translated from each physical page.
    pages: FastMap<u64, Vec<BlockKey>>,
    stubs: Stubs,
    /// The memory helper the slow path calls.
    helper: u64,
    /// Fast paths on in the code this cache makes.
    pub fast: bool,
    /// Bumped whenever the cache is emptied, so a chain site recorded before
    /// it is known to be gone.
    epoch: u64,
    /// The memory the last translation used, emptied, so the next one reuses
    /// it instead of allocating its own.
    spare: translate::Spare,
    /// The offsets of the literals of guarded chains patched since their keys
    /// were last forgotten.
    guarded: Vec<usize>,
    /// The physical page (`pa >> 12`) of the block at each entry offset, and
    /// the literals of the guarded chains patched into each page, so dropping
    /// a page's code makes exactly the guards of chains into it fail.
    entry_pages: FastMap<usize, u64>,
    into: FastMap<u64, Vec<usize>>,
    /// The ranges of code written since the instruction cache was last made
    /// to see them (`sync`), as (offset, length).
    dirty: Vec<(usize, usize)>,
    /// The templates this cache shares with the other CPUs' caches.
    shared: Option<Arc<Templates>>,
    /// Blocks placed from another CPU's template.
    pub shared_hits: u64,
}

/// Blocks translated by one CPU, kept for the others of the machine (see the
/// module's comment).
pub struct Templates {
    map: Mutex<FastMap<TemplateKey, (Arc<Template>, usize)>>,
    /// How many CPUs may take a template; it goes once the others all have.
    cpus: usize,
    /// Templates used, and translations made, while sharing.
    pub hits: AtomicU64,
    pub made: AtomicU64,
}

/// The most templates kept: beyond it they are all dropped.
const MAX_TEMPLATES: usize = 1 << 15;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TemplateKey {
    pa: u64,
    pc: u64,
    /// The block's mode, and bit 8 for the fast paths.
    mode: u32,
}

/// A translated block before its placement: its code (whose branches to
/// the stubs target the region at `base`), its further entries and the
/// guest words it was translated from.
struct Template {
    asm: Asm,
    entries: Vec<(u64, Label)>,
    start: u64,
    guest: Vec<u32>,
    base: u64,
    layout: [u64; 12],
}

impl Templates {
    pub fn new(cpus: usize) -> Arc<Self> {
        Arc::new(Templates {
            map: Mutex::new(FastMap::default()),
            cpus,
            hits: AtomicU64::new(0),
            made: AtomicU64::new(0),
        })
    }

    fn key(key: BlockKey, pc: u64, fast: bool) -> TemplateKey {
        TemplateKey {
            pa: key.pa,
            pc,
            mode: key.mode | (fast as u32) << 8,
        }
    }

    /// The template for `key` at `pc` if it was translated from `words` (a
    /// prefix of them) for the same stub layout, counting the use.
    fn take(&self, k: TemplateKey, words: &[u32], layout: &[u64; 12]) -> Option<Arc<Template>> {
        let mut map = self.map.lock().unwrap();
        let (t, uses) = map.get_mut(&k)?;
        let fits = t.guest.len() <= words.len()
            && t.guest[..] == words[..t.guest.len()]
            && t.layout == *layout;
        if !fits {
            // Stale (the guest rewrote the code): the next translation
            // replaces it.
            map.remove(&k);
            return None;
        }
        let t = t.clone();
        *uses += 1;
        if *uses + 1 >= self.cpus {
            map.remove(&k);
        }
        Some(t)
    }

    fn put(&self, k: TemplateKey, t: Template) {
        let mut map = self.map.lock().unwrap();
        if map.len() >= MAX_TEMPLATES {
            map.clear();
        }
        map.insert(k, (Arc::new(t), 0));
    }

    /// How many templates are kept.
    pub fn len(&self) -> usize {
        self.map.lock().unwrap().len()
    }
}

/// A fault while translating: the region filled up.
#[derive(Debug)]
pub enum TranslateError {
    OutOfSpace,
}

impl CodeCache {
    /// A cache in `region`, whose slow path calls `helper`.
    pub fn with_region(region: JitRegion, helper: u64, fast: bool) -> Self {
        let capacity = region.len().min(MAX_REGION);
        let mut cache = CodeCache {
            capacity,
            segment: SEGMENT.min(capacity),
            region,
            cursor: 0,
            cold: 0,
            blocks: FastMap::default(),
            pages: FastMap::default(),
            stubs: Stubs::default(),
            helper,
            fast,
            epoch: 0,
            spare: translate::Spare::default(),
            guarded: Vec::new(),
            entry_pages: FastMap::default(),
            into: FastMap::default(),
            dirty: Vec::new(),
            shared: None,
            shared_hits: 0,
        };
        cache.cold = cache.segment;
        cache.emit_stubs();
        cache
    }

    /// Shares translations with the other caches given the same templates.
    pub fn share(&mut self, templates: Arc<Templates>) {
        self.shared = Some(templates);
    }

    /// Where the stubs are from the start of the region: caches with the
    /// same layout can take each other's templates.
    fn layout(&self) -> [u64; 12] {
        let base = self.exec(0);
        let s = &self.stubs;
        let at = |v: u64| v.wrapping_sub(base);
        [
            at(s.save),
            at(s.mem),
            at(s.jc[0]),
            at(s.jc[1]),
            s.jc_stride[0],
            s.jc_stride[1],
            at(s.jc_ret[0]),
            at(s.jc_ret[1]),
            at(s.jc_miss[0]),
            at(s.jc_miss[1]),
            at(s.jc_chain[0]),
            at(s.jc_chain[1]),
        ]
    }

    pub fn stubs(&self) -> &Stubs {
        &self.stubs
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    fn exec(&self, off: usize) -> u64 {
        self.region.exec_base() as u64 + off as u64
    }

    fn emit_stubs(&mut self) {
        // The save stub first: the others branch to it.
        let mut asm = Asm::new();
        emit::save_stub(&mut asm);
        self.stubs.save = self.place(asm);
        let mut asm = Asm::new();
        emit::mem_stub(&mut asm, self.helper);
        self.stubs.mem = self.place(asm);
        let stats = std::env::var_os("CRATE_JIT_STATS").is_some();
        for el in 0..2 {
            let mut asm = Asm::new();
            let base = self.exec(self.cursor);
            let at = emit::jc_stubs(&mut asm, el, self.stubs.save, stats, emit::JC_COPIES);
            self.place(asm);
            let el = el as usize;
            self.stubs.jc[el] = base + at.first as u64;
            self.stubs.jc_stride[el] = at.stride as u64;
            self.stubs.jc_ret[el] = base + at.ret as u64;
            self.stubs.jc_miss[el] = base + at.miss as u64;
            self.stubs.jc_chain[el] = base + at.chain as u64;
        }
    }

    /// Writes finished code at the cursor and returns its executable address.
    fn place(&mut self, asm: Asm) -> u64 {
        let base = self.exec(self.cursor);
        let words = asm.finish(base);
        self.put(&words);
        base
    }

    fn put(&mut self, words: &[u32]) {
        let bytes = std::mem::size_of_val(words);
        assert!(self.cursor + bytes <= self.cold, "code region full");
        let mut w = self.region.writer();
        w.write_words(self.cursor, words);
        drop(w);
        self.dirty.push((self.cursor, bytes));
        self.cursor += bytes;
        // Keep blocks 16-byte aligned.
        self.cursor = self.cursor.next_multiple_of(16);
    }

    /// The entry of a cached block.
    pub fn lookup(&self, key: &BlockKey) -> Option<u64> {
        self.blocks.get(key).map(|&off| self.exec(off))
    }

    /// Translates the block for `key`, at guest `pc`, from `words` (the guest
    /// code from the PC to the end of its page) and returns its entry. On a
    /// full region the cache is emptied first (which the caller sees as a new
    /// epoch).
    pub fn translate(&mut self, key: BlockKey, pc: u64, words: &[u32], ctx: Ctx) -> u64 {
        let limit = if ctx.debug { 1 } else { MAX_BLOCK };
        let shared = if ctx.debug { None } else { self.shared.clone() };
        let tkey = Templates::key(key, pc, ctx.fast);
        let layout = self.layout();
        if let Some(templates) = &shared {
            if let Some(t) = templates.take(tkey, words, &layout) {
                templates.hits.fetch_add(1, Ordering::Relaxed);
                self.shared_hits += 1;
                let entry = self.install_template(key, &t).unwrap_or_else(|_| {
                    self.reset();
                    self.install_template(key, &t)
                        .expect("a block in an empty cache")
                });
                return entry;
            }
        }
        let spare = std::mem::take(&mut self.spare);
        let block = translate::translate(ctx, pc, words, limit, spare);
        if let Some(templates) = &shared {
            let base = self.exec(0);
            let end = base + self.capacity as u64;
            if !block.fetch_faulted && !block.per_cpu && block.asm.externals_within(base, end) {
                templates.made.fetch_add(1, Ordering::Relaxed);
                templates.put(
                    tkey,
                    Template {
                        asm: block.asm.clone(),
                        entries: block.entries.clone(),
                        start: block.start,
                        guest: words[..block.guest_len().min(words.len())].to_vec(),
                        base,
                        layout,
                    },
                );
            }
        }
        self.install(key, block, ctx.debug).unwrap_or_else(|_| {
            self.reset();
            let block = translate::translate(
                Ctx {
                    stubs: self.stubs,
                    ..ctx
                },
                pc,
                words,
                limit,
                translate::Spare::default(),
            );
            self.install(key, block, ctx.debug)
                .expect("a block in an empty cache")
        })
    }

    /// A block that only raises an instruction abort; run once, never cached.
    pub fn fetch_fault(&mut self, pc: u64, fsc: u8, ctx: Ctx) -> u64 {
        let block = translate::fetch_fault(ctx, pc, fsc, std::mem::take(&mut self.spare));
        let key = BlockKey {
            pa: u64::MAX,
            mode: 0,
        };
        self.install(key, block, false).unwrap_or_else(|_| {
            self.reset();
            let block = translate::fetch_fault(
                Ctx {
                    stubs: self.stubs,
                    ..ctx
                },
                pc,
                fsc,
                translate::Spare::default(),
            );
            self.install(key, block, false)
                .expect("a block in an empty cache")
        })
    }

    /// Places another CPU's translation here.
    fn install_template(&mut self, key: BlockKey, t: &Template) -> Result<u64, TranslateError> {
        let mut asm = t.asm.clone();
        asm.rebase_externals(t.base, self.exec(0));
        self.place_block(key, &mut asm, &t.entries, t.start, false)
    }

    fn install(
        &mut self,
        key: BlockKey,
        mut block: translate::Block,
        _debug: bool,
    ) -> Result<u64, TranslateError> {
        let entries = std::mem::take(&mut block.entries);
        let placed = self.place_block(
            key,
            &mut block.asm,
            &entries,
            block.start,
            block.fetch_faulted,
        );
        block.entries = entries;
        if placed.is_ok() {
            self.spare = block.into_spare();
        }
        placed
    }

    /// Lays out a block's code in the region and makes it the block for
    /// `key` (and its further `entries` the blocks for their PCs).
    fn place_block(
        &mut self,
        key: BlockKey,
        asm: &mut Asm,
        entries: &[(u64, Label)],
        start: u64,
        fetch_faulted: bool,
    ) -> Result<u64, TranslateError> {
        // Before resolving the block's branches: one to the stubs from past
        // the end of the capacity would not reach them.
        let hot = asm.size_bound() + 16;
        let mut cold = self.cold.saturating_sub(asm.cold_size()) & !15;
        if self.cursor + hot > cold {
            // The next segment, if there is one.
            let next = (self.cursor / self.segment + 1) * self.segment;
            if next + self.segment > self.capacity {
                return Err(TranslateError::OutOfSpace);
            }
            self.cursor = next;
            self.cold = next + self.segment;
            cold = self.cold.saturating_sub(asm.cold_size()) & !15;
            if self.cursor + hot > cold {
                return Err(TranslateError::OutOfSpace);
            }
        }
        let base = self.exec(self.cursor);
        asm.finish_split(base, self.exec(cold));
        let cold_words = asm.cold_words();
        if !cold_words.is_empty() {
            let mut w = self.region.writer();
            w.write_words(cold, cold_words);
            drop(w);
            self.dirty.push((cold, cold_words.len() * 4));
            self.cold = cold;
        }
        let off = self.cursor;
        self.put(&asm.words);
        if !fetch_faulted {
            // The block's further entries (where its calls return to) are
            // each the block for their own guest PC from now on.
            let entries = entries.iter().map(|&(pc, label)| {
                let k = BlockKey {
                    pa: key.pa.wrapping_add(pc.wrapping_sub(start)),
                    mode: key.mode,
                };
                (k, asm.offset_of(label) as usize)
            });
            let keys = self.pages.entry(key.pa >> 12).or_default();
            for (k, at) in std::iter::once((key, 0)).chain(entries) {
                if self.blocks.insert(k, off + at).is_none() {
                    keys.push(k);
                }
                self.entry_pages.insert(off + at, key.pa >> 12);
            }
        }
        Ok(self.exec(off))
    }

    /// Patches the branch at `site` (a host address in this region, recorded
    /// by a block's exit in `epoch`) to jump to the block entered at `entry`.
    pub fn chain(&mut self, site: u64, epoch: u64, entry: u64) {
        if epoch != self.epoch {
            return;
        }
        let base = self.region.exec_base() as u64;
        let end = base + self.cursor as u64;
        if site < base || site >= end {
            return;
        }
        let delta = entry.wrapping_sub(site) as i64;
        if !(-(1 << 27)..(1 << 27)).contains(&delta) {
            return;
        }
        let off = (site - base) as usize;
        let mut w = self.region.writer();
        w.patch_word(off, b(delta));
        drop(w);
        self.dirty.push((off, 4));
    }

    /// Patches the guarded chain to another page whose literal is at
    /// `literal` (recorded by its jump-cache lookup in `epoch`) to jump to the
    /// block entered at `entry`, and its guard to let the branch through for
    /// `key`.
    pub fn chain_guarded(&mut self, literal: u64, epoch: u64, entry: u64, key: u64) {
        if epoch != self.epoch {
            return;
        }
        let base = self.region.exec_base() as u64;
        if literal < base || literal + 16 > base + self.capacity as u64 || literal & 7 != 0 {
            return;
        }
        let off = (literal - base) as usize;
        // SAFETY: inside the region, and a literal of this epoch's code: the
        // key, then the address of the branch.
        let [old, site] = unsafe { self.region.exec_base().add(off).cast::<[u64; 2]>().read() };
        let delta = entry.wrapping_sub(site) as i64;
        if site < base
            || site >= base + self.cursor as u64
            || !(-(1 << 27)..(1 << 27)).contains(&delta)
        {
            return;
        }
        let Some(&page) = self.entry_pages.get(&((entry - base) as usize)) else {
            return;
        };
        let at = (site - base) as usize;
        let word = b(delta);
        // SAFETY: the branch, inside the region.
        let same = unsafe { self.region.exec_base().add(at).cast::<u32>().read() } == word;
        let mut w = self.region.writer();
        if !same {
            w.patch_word(at, word);
        }
        w.write_words(off, &[key as u32, (key >> 32) as u32]);
        drop(w);
        if !same {
            self.dirty.push((at, 4));
        }
        if old == translate::NEVER_KEY {
            self.guarded.push(off);
        }
        if old == translate::NEVER_KEY || !same {
            self.into.entry(page).or_default().push(off);
        }
    }

    /// Makes every guarded chain's guard fail until it is patched again: the
    /// numbers in the keys are about to be reused.
    pub fn forget_chains(&mut self) {
        let guarded = std::mem::take(&mut self.guarded);
        self.forget(&guarded);
    }

    /// Makes the guards of the chains with these literals fail.
    fn forget(&mut self, literals: &[usize]) {
        let never = translate::NEVER_KEY;
        let mut w = self.region.writer();
        for &off in literals {
            w.write_words(off, &[never as u32, (never >> 32) as u32]);
        }
    }

    /// Makes the code written since the last call visible to this thread's
    /// instruction fetch: before translated code runs again.
    pub fn sync(&mut self) {
        if !self.dirty.is_empty() {
            self.region.flush_ranges(&self.dirty);
            self.dirty.clear();
        }
    }

    /// Drops every block translated from the 4 KiB physical page at `pa`.
    /// Returns whether there were any.
    pub fn invalidate_page(&mut self, pa: u64) -> bool {
        if let Some(literals) = self.into.remove(&(pa >> 12)) {
            self.forget(&literals);
        }
        match self.pages.remove(&(pa >> 12)) {
            Some(keys) => {
                for k in keys {
                    if let Some(off) = self.blocks.remove(&k) {
                        self.entry_pages.remove(&off);
                    }
                }
                true
            }
            None => false,
        }
    }

    /// Whether any block was translated from the 4 KiB physical page at `pa`.
    pub fn has_code(&self, pa: u64) -> bool {
        self.pages.contains_key(&(pa >> 12))
    }

    /// Empties the cache. Safe only between block runs.
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.cold = self.segment;
        self.blocks.clear();
        self.pages.clear();
        self.guarded.clear();
        self.entry_pages.clear();
        self.into.clear();
        // What was written before is gone; the stubs written next are dirty.
        self.dirty.clear();
        self.epoch += 1;
        self.emit_stubs();
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Bytes of the region taken: all of it below the cursor, and the
    /// current segment's cold code.
    pub fn used(&self) -> usize {
        let end = (self.cursor / self.segment + 1) * self.segment;
        self.cursor + (end - self.cold)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_past_the_reach_of_the_stubs_starts_a_new_epoch() {
        let region = JitRegion::new_dual(MAX_REGION).unwrap();
        // The helper is never called: nothing here runs.
        let mut cache = CodeCache::with_region(region, 0x1000, true);
        // Just short of the end, where the block's branches back to the
        // stubs would be out of reach.
        cache.cursor = MAX_REGION - 16;
        cache.cold = MAX_REGION;
        let ctx = Ctx {
            el: 1,
            fast: true,
            debug: false,
            stubs: *cache.stubs(),
            mpidr: 0,
        };
        // add x0, x0, #1 (500 times); br x1: a long block, whose exit branch
        // to the stubs lies well past the cursor.
        let mut words = vec![0x9100_0400u32; 500];
        words.push(0xd61f_0020);
        let key = BlockKey {
            pa: 0x4000_0000,
            mode: 1,
        };
        let entry = cache.translate(key, 0x4000_0000, &words, ctx);
        assert_eq!(cache.epoch(), 1, "the cache was emptied");
        assert_eq!(cache.lookup(&key), Some(entry));
        assert!(cache.used() < 1 << 20);
    }

    #[test]
    fn a_call_returns_to_an_entry_of_its_block() {
        let region = JitRegion::new_dual(1 << 20).unwrap();
        let mut cache = CodeCache::with_region(region, 0x1000, true);
        let ctx = Ctx {
            el: 1,
            fast: true,
            debug: false,
            stubs: *cache.stubs(),
            mpidr: 0,
        };
        // add x0, x0, #1 ; bl +8 ; add x0, x0, #2 ; ret ; add x0, x0, #3
        let words = [
            0x9100_0400,
            0x9400_0002,
            0x9100_0800,
            0xd65f_03c0,
            0x9100_0c00,
        ];
        let key = BlockKey {
            pa: 0x4000_0000,
            mode: 1,
        };
        let entry = cache.translate(key, 0x4000_0000, &words, ctx);
        // The instruction after the call is an entry, after the call's BL.
        let after = BlockKey {
            pa: 0x4000_0008,
            mode: 1,
        };
        let ret = cache.lookup(&after).expect("an entry for the return point");
        assert!(ret > entry && ret < entry + 0x100);
        assert_eq!(cache.block_count(), 2);
        // Dropping the page drops both.
        assert!(cache.invalidate_page(0x4000_0000));
        assert_eq!(cache.lookup(&after), None);
        assert_eq!(cache.block_count(), 0);
    }

    fn el1_ctx(cache: &CodeCache, mpidr: u64) -> Ctx {
        Ctx {
            el: 1,
            fast: true,
            debug: false,
            stubs: *cache.stubs(),
            mpidr,
        }
    }

    fn tr(c: &mut CodeCache, key: BlockKey, pc: u64, words: &[u32], mpidr: u64) -> u64 {
        let ctx = el1_ctx(c, mpidr);
        c.translate(key, pc, words, ctx)
    }

    /// The code section of the block at `entry`, `n` words of it.
    fn code(_cache: &CodeCache, entry: u64, n: usize) -> Vec<u32> {
        // SAFETY: inside the region, below the cursor.
        unsafe { std::slice::from_raw_parts(entry as *const u32, n).to_vec() }
    }

    fn sharing(n: usize) -> (Arc<Templates>, Vec<CodeCache>) {
        let templates = Templates::new(n);
        let caches = (0..n)
            .map(|_| {
                let mut c =
                    CodeCache::with_region(JitRegion::new_dual(1 << 20).unwrap(), 0x1000, true);
                c.share(templates.clone());
                c
            })
            .collect();
        (templates, caches)
    }

    // add x0, x0, #1 ; ldr x1, [x2] ; bl +8 ; add x0, x0, #2 ; ret ; b.eq -16
    const CODE: [u32; 6] = [
        0x9100_0400,
        0xf940_0041,
        0x9400_0002,
        0x9100_0800,
        0xd65f_03c0,
        0x54ff_ff00,
    ];

    #[test]
    fn another_cpu_places_the_same_code_without_translating() {
        let (templates, mut caches) = sharing(3);
        // A cache of its own, translating everything itself.
        let mut alone = CodeCache::with_region(JitRegion::new_dual(1 << 20).unwrap(), 0x1000, true);
        let key = BlockKey {
            pa: 0x4000_1000,
            mode: 1,
        };
        let pc = 0xffff_8000_0000_1000;
        let first = tr(&mut caches[0], key, pc, &CODE, 0);
        assert_eq!(caches[0].shared_hits, 0);
        assert_eq!(templates.len(), 1);
        let second = tr(&mut caches[1], key, pc, &CODE, 1);
        assert_eq!(caches[1].shared_hits, 1, "placed from the template");
        let own = alone.translate(key, pc, &CODE, el1_ctx(&alone, 1));
        // Each in a fresh region, so at the same offset: the code is the
        // same, word for word, branches to the stubs included.
        let base = |c: &CodeCache| c.region.exec_base() as u64;
        assert_eq!(second - base(&caches[1]), own - base(&alone));
        assert_eq!(first - base(&caches[0]), own - base(&alone));
        let n = (alone.cursor - (own - base(&alone)) as usize) / 4;
        assert_eq!(code(&caches[1], second, n), code(&alone, own, n));
        assert_eq!(code(&caches[0], first, n), code(&alone, own, n));
        // The call's return point is an entry in the placed copy too.
        let after = BlockKey {
            pa: 0x4000_100c,
            mode: 1,
        };
        assert_eq!(
            caches[1].lookup(&after).map(|e| e - base(&caches[1])),
            alone.lookup(&after).map(|e| e - base(&alone))
        );
        // Once every other CPU has taken it, it is gone.
        assert_eq!(templates.len(), 1);
        tr(&mut caches[2], key, pc, &CODE, 2);
        assert_eq!(caches[2].shared_hits, 1);
        assert_eq!(templates.len(), 0);
    }

    #[test]
    fn rewritten_guest_code_is_translated_afresh() {
        let (templates, mut caches) = sharing(2);
        let key = BlockKey {
            pa: 0x4000_2000,
            mode: 1,
        };
        let pc = 0xffff_8000_0000_2000;
        tr(&mut caches[0], key, pc, &CODE, 0);
        // The guest rewrote the first instruction (and invalidated): the
        // other CPU must not place what was translated from the old words.
        let mut new = CODE;
        new[0] = 0x9100_0c00; // add x0, x0, #3
        let mut alone = CodeCache::with_region(JitRegion::new_dual(1 << 20).unwrap(), 0x1000, true);
        let e = tr(&mut caches[1], key, pc, &new, 1);
        assert_eq!(caches[1].shared_hits, 0, "the template was stale");
        let own = alone.translate(key, pc, &new, el1_ctx(&alone, 1));
        let n = (alone.cursor - (own - alone.region.exec_base() as u64) as usize) / 4;
        assert_eq!(code(&caches[1], e, n), code(&alone, own, n));
        // The stale one was replaced by the new translation, which CPU 0
        // takes after dropping its own copy of the page.
        assert_eq!(templates.len(), 1);
        assert!(caches[0].invalidate_page(key.pa));
        tr(&mut caches[0], key, pc, &new, 0);
        assert_eq!(caches[0].shared_hits, 1);
        // A change past the block's end does not matter.
        let mut longer = new.to_vec();
        longer.extend([0xd503_201f; 4]);
        caches[1].invalidate_page(key.pa);
        caches[0].invalidate_page(key.pa);
        tr(&mut caches[0], key, pc, &longer, 0);
        longer[8] = 0;
        tr(&mut caches[1], key, pc, &longer, 1);
        assert_eq!(caches[1].shared_hits, 1);
    }

    #[test]
    fn code_reading_the_cpus_own_mpidr_is_not_shared() {
        let (templates, mut caches) = sharing(2);
        // mrs x0, mpidr_el1 ; ret
        let words = [0xd538_00a0, 0xd65f_03c0];
        let key = BlockKey {
            pa: 0x4000_3000,
            mode: 1,
        };
        tr(&mut caches[0], key, 0x1000, &words, 0);
        assert_eq!(templates.len(), 0);
        tr(&mut caches[1], key, 0x1000, &words, 1);
        assert_eq!(caches[1].shared_hits, 0);
        // Nor debug (single-instruction) blocks, nor another PC or mode.
        let debug = BlockKey {
            pa: 0x4000_1000,
            mode: 1 | 4,
        };
        let ctx = Ctx {
            debug: true,
            ..el1_ctx(&caches[0], 0)
        };
        caches[0].translate(debug, 0x1000, &CODE, ctx);
        assert_eq!(templates.len(), 0);
        let k1 = BlockKey {
            pa: 0x4000_1000,
            mode: 1,
        };
        tr(&mut caches[0], k1, 0x1000, &CODE, 0);
        tr(&mut caches[1], k1, 0x5000, &CODE, 1);
        assert_eq!(caches[1].shared_hits, 0, "another virtual address");
        let ctx0 = Ctx {
            el: 0,
            ..el1_ctx(&caches[1], 1)
        };
        let k0 = BlockKey {
            pa: 0x4000_1000,
            mode: 0,
        };
        caches[1].translate(k0, 0x1000, &CODE, ctx0);
        assert_eq!(caches[1].shared_hits, 0, "another exception level");
    }

    #[test]
    fn a_template_fills_a_full_cache_after_emptying_it() {
        let (_templates, mut caches) = sharing(2);
        let key = BlockKey {
            pa: 0x4000_1000,
            mode: 1,
        };
        tr(&mut caches[0], key, 0x1000, &CODE, 0);
        // CPU 1's region is full.
        caches[1].cursor = caches[1].capacity - 16;
        caches[1].cold = caches[1].capacity;
        let e = tr(&mut caches[1], key, 0x1000, &CODE, 1);
        assert_eq!(caches[1].shared_hits, 1);
        assert_eq!(caches[1].epoch(), 1, "the cache was emptied");
        assert_eq!(caches[1].lookup(&key), Some(e));
    }
}
