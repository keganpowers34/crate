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
//! The CPUs of one machine run one copy of the kernel's (EL1) code
//! (`SharedCode`, which says how that is safe). Besides, each has its own
//! cache -- chains, guards and the stubs they branch to are each CPU's own,
//! and only its thread writes or drops them -- but they share the work of
//! translating what goes there (`Templates`):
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
use crate::pcache::{self, PCache};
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

pub(crate) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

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
    /// Whether the jump-cache helper patches this region's guarded chains
    /// on a lookup's hit (not for the shared code's region).
    own_chains: bool,
    /// Fastmem accesses (see `fastmem`): the host address of each word that
    /// may fault in a window, to the slow path such a fault goes to.
    /// The value: (the slow path, the guest physical address of the block's
    /// code, for demotion: `Cpu::fm_demote`).
    fm_sites: FastMap<u64, (u64, u64)>,
    /// The code of fastmem blocks (offsets, start to end, of their code
    /// and of their cold code), so a chain from a block of one kind is
    /// never patched into a block of the other (see `is_fm_code`).
    fm_code: std::collections::BTreeMap<usize, usize>,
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
    /// Memory for copying a template's code and cold code (kept).
    scratch: Vec<u32>,
    scratch_cold: Vec<u32>,
    /// The code all the machine's CPUs run (`SharedCode`), if any.
    scode: Option<Arc<SharedCode>>,
    /// The shared blocks this CPU looked up, by key, to their entries, and
    /// their keys by physical page, so dropping a page forgets them.
    views: FastMap<BlockKey, u64>,
    view_pages: FastMap<u64, Vec<BlockKey>>,
    /// This CPU's guard keys for the guarded chains of shared code, by slot
    /// (`CpuState::guard_table` points here), the slots given a key, and
    /// those slots by the physical page their chain goes to.
    guard_table: Vec<u64>,
    guard_set: Vec<u32>,
    guard_into: FastMap<u64, Vec<u32>>,
    /// `SharedCode::published` when this CPU last synchronized its
    /// instruction fetch with it.
    seen: u64,
    /// The shared code's generation for the page whose words are about to
    /// be translated (`reading_code`).
    read_gen: Option<(u64, u64)>,
    /// The shared code's epoch this CPU's code last ran in.
    sepoch: u64,
    /// Shared blocks this CPU looked up (statistics).
    pub shared_views: u64,
    /// Translations kept from earlier runs, and for later ones (`pcache`).
    pcache: Option<Arc<PCache>>,
    /// The physical pages whose code the guest changes as it runs (a JIT's):
    /// those an invalidation dropped code of, with what is needed to drop
    /// only the blocks whose words changed the next time (`revalidate_page`).
    rewritten: FastMap<u64, Rewritten>,
    /// The entries of the block placed last (`add_entries`), for `rewritten`.
    placed: Vec<(BlockKey, usize)>,
    /// What guest writes to code cost (statistics).
    pub churn: Churn,
    /// With `CRATE_JIT_STATS`: every block made so far, to its length in
    /// guest words and their hash, to tell translations made again.
    made_before: Option<FastMap<BlockKey, (u32, u64)>>,
}

/// The live code of a page the guest rewrites (the blocks of this CPU's own
/// region: kernel code all CPUs share goes by the page).
#[derive(Default)]
struct Rewritten {
    blocks: Vec<Live>,
    /// The branches patched from one of the page's blocks to another: by
    /// offset, the word before the patch and the entry it now goes to.
    chains: FastMap<usize, (u32, usize)>,
}

/// One block of such a page.
struct Live {
    /// Where its guest words start in the page, and those words.
    at: usize,
    words: Box<[u32]>,
    /// Its code (offsets, start to end).
    code: (usize, usize),
    /// The keys it was placed for, with the offsets of their entries.
    entries: Vec<(BlockKey, usize)>,
}

/// What an invalidation of a page dropped (`CodeCache::revalidate_page`).
#[derive(Debug, PartialEq, Eq)]
pub enum Dropped {
    /// Nothing: no code, or all of it still what the guest's words say.
    Nothing,
    /// The code at these host addresses (start to end, in order).
    Some(Vec<(u64, u64)>),
    /// All the page's code.
    All,
}

/// The most pages `CodeCache::rewritten` lists.
const MAX_REWRITTEN: usize = 1 << 14;

/// An IC IVAU keeps the blocks whose guest words did not change.
/// `CRATE_JIT_KEEP_CODE=0`: it drops all of the page's.
fn keep_code() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CRATE_JIT_KEEP_CODE").map_or(true, |v| v != "0"))
}

/// What dropping code, and translating it again, cost one CPU's cache.
#[derive(Default, Debug, Clone, Copy)]
pub struct Churn {
    /// Invalidations of a page, and those that dropped any block.
    pub drops: u64,
    pub hits: u64,
    /// Block entries dropped.
    pub entries: u64,
    /// Blocks kept by invalidations of their page, their words unchanged.
    pub kept: u64,
    /// Blocks made again for a key that had one, and of those the ones whose
    /// guest words were still the same (`CRATE_JIT_STATS` only).
    pub again: u64,
    pub again_same: u64,
    /// Bytes of code written into the region.
    pub bytes: u64,
    /// Times the region was emptied.
    pub resets: u64,
}

/// A hash of guest words (statistics only).
fn words_hash(words: &[u32]) -> u64 {
    let mut h = FastHasher::default();
    words.iter().for_each(|&w| h.write_u32(w));
    h.finish()
}

/// The code all of a machine's CPUs run: kernel (EL1) blocks, translated
/// once into one region and executed by every CPU, instead of each CPU
/// translating (or copying a template of) the same block into its own cache.
///
/// What would tie a block to one CPU is kept out of it or out of here:
/// - its branches to the stubs go to the shared region's own stubs, which
///   reach everything per-CPU through the state register;
/// - a guarded chain's key, which holds the CPU's jump-cache generation, is
///   not in the code: the guard reads it from the running CPU's own table
///   (`CpuState::guard_table`) at the slot the block's literal names. Only
///   that CPU's dispatcher writes its table;
/// - a block that reads MPIDR_EL1 (inlined), a debug (single-step) block and
///   a fetch-fault block stay in each CPU's own cache, as does all EL0 code.
///
/// Concurrency (docs/DESIGN.md, "Shared kernel code"): blocks are
/// written once, under the lock, at fresh addresses, by the translating CPU,
/// which then cleans and invalidates them to the point of unification (DC
/// CVAU / IC IVAU, broadcast to the inner-shareable domain) and waits for
/// that with DSB ISH before publishing them. Another CPU reaches a new block
/// only (1) through its own dispatcher, which runs an ISB before guest code
/// whenever anything was published since its last one, or (2) through a
/// chain patched into shared code, which is patched only once every CPU that
/// was running guest code at publication has left it since (so its next
/// entry runs that ISB). Patches are single aligned 32-bit stores replacing
/// one B with another B, which the architecture lets other CPUs execute
/// concurrently, seeing either branch. A guarded chain's branch is patched at
/// most once, so a CPU's key for it always describes where it goes. Nothing
/// is ever written over code another CPU may run: dropped blocks' space is
/// reused only when the whole region is, after every CPU has forgotten it
/// (`retire`, `reuse`); meanwhile new blocks go to each CPU's own cache.
pub struct SharedCode {
    inner: Mutex<SharedInner>,
    /// The region's executable range.
    base: u64,
    end: u64,
    /// Bumped once new code is visible to every CPU's instruction cache.
    published: AtomicU64,
    /// Guard slots handed out (stored before `published` moves).
    slots: std::sync::atomic::AtomicU32,
    /// No more blocks fit: new ones go to each CPU's cache until the space
    /// is reclaimed.
    full: std::sync::atomic::AtomicBool,
    /// Bumped when the region is to be emptied for reuse: a CPU that sees it
    /// move forgets every shared block before it runs guest code again
    /// (`CodeCache::entering`), and chains recorded before are not patched.
    epoch: AtomicU64,
    /// Times the region was emptied and reused (statistics).
    pub reclaimed: AtomicU64,
    smp: Option<Arc<crate::smp::Smp>>,
    /// Per hash of a physical page, and for all pages, how many times their
    /// shared code was dropped: a block translated from words read before a
    /// drop is not shared (`get`).
    gens: Box<[AtomicU64]>,
    all_gen: AtomicU64,
    /// Blocks translated here, and translations kept by one CPU instead.
    pub made: AtomicU64,
    pub refused: AtomicU64,
    /// Translations not shared because their page's code was dropped since
    /// their words were read.
    pub stale: AtomicU64,
    /// Chains patched into shared code: direct ones, and guarded ones'
    /// branches. (Statistics, as `made` to `stale_hits`.)
    pub chains: AtomicU64,
    /// With `CRATE_JIT_SHARE_VERIFY=1`: blocks taken while the guest words
    /// at their address differed from those they were made from.
    pub stale_hits: AtomicU64,
}

/// Buckets of `SharedCode::gens`.
const PAGE_GENS: usize = 4096;

struct SharedInner {
    cache: CodeCache,
    /// Publications not yet known to be seen by every CPU: the sequence
    /// number, and the CPUs then running guest code with their generations.
    unsettled: std::collections::VecDeque<(u64, Vec<(usize, u64)>)>,
    /// Every publication up to this one is seen by every CPU.
    settled: u64,
    /// The publication each entry came with, by offset, while unsettled.
    entry_seq: FastMap<usize, u64>,
    /// Guarded chains' branches patched, to the entry each now goes to.
    sites: FastMap<u64, u64>,
    next_slot: u32,
    seq: u64,
    /// With `CRATE_JIT_SHARE_VERIFY=1`, the guest words each block was
    /// translated from, to compare with what a CPU reads when it takes it.
    guest: FastMap<BlockKey, Vec<u32>>,
    /// Where blocks start, after the stubs.
    stubs_end: usize,
    /// The emptying asked for: the CPUs then running guest code, with their
    /// generations. Once each has left it, none runs the old code again
    /// before it has forgotten it, and the space is reused.
    reclaim: Option<Vec<(usize, u64)>>,
    /// When the space was last reused; once it fills again that soon, the
    /// kernel's code does not fit, and emptying it would only make every
    /// CPU translate everything again and again: the blocks then stay, and
    /// new ones go to each CPU's own cache for good.
    reused_at: Option<std::time::Instant>,
    given_up: bool,
}

/// How soon after its reuse a region that fills again is given up on.
const REFILL: std::time::Duration = std::time::Duration::from_secs(20);

/// The most guard slots: a CPU's table is at most 8 MiB.
const MAX_GUARD_SLOTS: u32 = 1 << 20;

impl SharedInner {
    /// Whether every CPU has synchronized its instruction fetch since the
    /// block entered at `off` was published.
    fn settled(&mut self, off: usize, smp: Option<&crate::smp::Smp>) -> bool {
        let Some(&seq) = self.entry_seq.get(&off) else {
            return true;
        };
        while let Some((s, running)) = self.unsettled.front() {
            if !smp.is_none_or(|smp| smp.passed(running)) {
                break;
            }
            self.settled = *s;
            self.unsettled.pop_front();
        }
        if seq <= self.settled {
            self.entry_seq.remove(&off);
            true
        } else {
            false
        }
    }
}

impl SharedCode {
    /// Shared code in `region`, whose slow path calls `helper`, for the CPUs
    /// of `smp` (None: one thread only, as in tests).
    pub fn new(
        region: JitRegion,
        helper: u64,
        fast: bool,
        smp: Option<Arc<crate::smp::Smp>>,
    ) -> Arc<Self> {
        let cache = CodeCache::with_region_for(region, helper, fast, false);
        let stubs_end = cache.cursor;
        let base = cache.exec(0);
        let end = cache.exec(cache.capacity);
        Arc::new(SharedCode {
            inner: Mutex::new(SharedInner {
                cache,
                unsettled: Default::default(),
                settled: 0,
                entry_seq: FastMap::default(),
                sites: FastMap::default(),
                next_slot: 0,
                seq: 0,
                guest: FastMap::default(),
                stubs_end,
                reclaim: None,
                reused_at: None,
                given_up: false,
            }),
            base,
            end,
            published: AtomicU64::new(0),
            slots: Default::default(),
            full: Default::default(),
            epoch: AtomicU64::new(0),
            reclaimed: AtomicU64::new(0),
            smp,
            gens: (0..PAGE_GENS).map(|_| AtomicU64::new(0)).collect(),
            all_gen: AtomicU64::new(0),
            made: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            stale: AtomicU64::new(0),
            chains: AtomicU64::new(0),
            stale_hits: AtomicU64::new(0),
        })
    }

    fn gen_slot(&self, pa: u64) -> &AtomicU64 {
        let h = ((pa >> 12).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as usize % PAGE_GENS;
        &self.gens[h]
    }

    /// The generation of the shared code of the page at `pa`: read before
    /// the guest words a block is translated from.
    pub fn page_gen(&self, pa: u64) -> u64 {
        self.gen_slot(pa).load(Ordering::Acquire) + self.all_gen.load(Ordering::Acquire)
    }

    fn contains(&self, a: u64) -> bool {
        a >= self.base && a < self.end
    }

    /// Bytes of the region used, and the live blocks (entries) in it.
    pub fn usage(&self) -> (usize, usize) {
        let inner = self.inner.lock().unwrap();
        (inner.cache.used(), inner.cache.block_count())
    }

    /// The shared block for `key`, translating it here if there is none.
    /// None if the block may not be shared (it is the CPU's own) or the
    /// region is full: the CPU translates it into its own cache.
    fn get(&self, key: BlockKey, pc: u64, words: &[u32], ctx: Ctx, seen_gen: u64) -> Option<u64> {
        let mut inner = self.inner.lock().unwrap();
        if let Some(e) = inner.cache.lookup(&key) {
            if verify_templates() {
                // A CPU takes a block made from other words only while the
                // guest is rewriting them (before its IC IVAU).
                if let Some(g) = inner.guest.get(&key) {
                    if g.len() > words.len() || !same_words(g, &words[..g.len()]) {
                        self.stale_hits.fetch_add(1, Ordering::Relaxed);
                    }
                    VERIFIED.fetch_add(1, Ordering::Relaxed);
                }
            }
            return Some(e);
        }
        // The words were read before another CPU dropped the page's code
        // (under this lock): they may be the old code, which this CPU may
        // still run until it applies the drop, but which must not become
        // every CPU's. A drop after this point removes what is added here.
        if self.page_gen(key.pa) != seen_gen {
            self.stale.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        if self.full.load(Ordering::Relaxed) && !self.reuse(&mut inner) {
            return None;
        }
        if inner.next_slot + MAX_BLOCK as u32 > MAX_GUARD_SLOTS {
            self.retire(&mut inner);
            return None;
        }
        let inner = &mut *inner;
        let ctx = Ctx {
            stubs: inner.cache.stubs,
            guard_slots: Some(inner.next_slot),
            mpidr: 0,
            ..ctx
        };
        let page = key.pa >> 12;
        let before = inner.cache.cursor;
        // Kept from an earlier run (or another page), given this block's
        // slots.
        let kept = inner.cache.pcache.clone();
        let pmode = key.mode | (ctx.fast as u32) << 8 | pcache::SHARED;
        let mut placed = None;
        if let Some(store) = &kept {
            if let Some(blob) = store.lookup(pmode, pc, words, MAX_BLOCK, &inner.cache.layout()) {
                match pcache::Entry::parse(blob.words()) {
                    Some(e) => match inner.cache.install_persisted(key, &e, ctx.guard_slots) {
                        Ok(entry) => {
                            if store.verify {
                                inner
                                    .cache
                                    .verify_persisted(entry, &e, ctx, words, e.guest.len());
                            }
                            if verify_templates() {
                                inner.guest.insert(key, e.guest.to_vec());
                            }
                            placed = Some((entry, e.guard_count()));
                        }
                        Err(Placing::Full) => {
                            self.retire(inner);
                            return None;
                        }
                        Err(Placing::Bad) => store.refuse(),
                    },
                    None => store.refuse(),
                }
            }
        }
        let (entry, slots) = match placed {
            Some(p) => p,
            None => {
                let spare = std::mem::take(&mut inner.cache.spare);
                let block = translate::translate(ctx, pc, words, MAX_BLOCK, spare);
                if block.per_cpu || block.fetch_faulted {
                    self.refused.fetch_add(1, Ordering::Relaxed);
                    inner.cache.spare = block.into_spare();
                    return None;
                }
                let slots = block.guard_count;
                if verify_templates() {
                    let n = block.guest_len().min(words.len());
                    inner.guest.insert(key, words[..n].to_vec());
                }
                let persist = kept.as_deref().map(|store| Persist {
                    store,
                    mode: pmode,
                    pc,
                    words,
                });
                let Ok(entry) = inner.cache.install_kept(key, block, None, persist) else {
                    self.retire(inner);
                    return None;
                };
                (entry, slots)
            }
        };
        self.made.fetch_add(1, Ordering::Relaxed);
        inner.next_slot += slots;
        self.slots.store(inner.next_slot, Ordering::SeqCst);
        // Visible to every CPU's instruction fetch (DC CVAU, IC IVAU to the
        // inner-shareable domain, DSB ISH), then published.
        inner.cache.sync();
        inner.seq += 1;
        let seq = inner.seq;
        self.published.store(seq, Ordering::SeqCst);
        let running = self.smp.as_ref().map(|s| s.running()).unwrap_or_default();
        if running.is_empty() {
            if inner.unsettled.is_empty() {
                inner.settled = seq;
            } else {
                inner.unsettled.push_back((seq, running));
            }
        } else {
            inner.unsettled.push_back((seq, running));
        }
        if inner.settled != seq {
            // The block's entries (its start and its calls' return points),
            // all at or after where its code went.
            let start = (entry - self.base) as usize;
            debug_assert!(start >= before);
            let offs: Vec<usize> = inner
                .cache
                .pages
                .get(&page)
                .into_iter()
                .flatten()
                .filter_map(|k| inner.cache.blocks.get(k).copied())
                .filter(|&o| o >= start && o < inner.cache.cursor)
                .collect();
            for o in offs {
                inner.entry_seq.insert(o, seq);
            }
        }
        Some(entry)
    }

    /// The region is full: forgets every block, so nothing new leads into
    /// it, and asks every CPU to forget them too (`epoch`). The space is
    /// reused once none can run the old code (`reuse`).
    fn retire(&self, inner: &mut SharedInner) {
        self.full.store(true, Ordering::Relaxed);
        if inner.reclaim.is_some() || inner.given_up {
            return;
        }
        if inner.reused_at.is_some_and(|t| t.elapsed() < REFILL) {
            inner.given_up = true;
            return;
        }
        let c = &mut inner.cache;
        c.blocks.clear();
        c.pages.clear();
        c.entry_pages.clear();
        inner.sites.clear();
        inner.entry_seq.clear();
        inner.unsettled.clear();
        inner.guest.clear();
        self.epoch.fetch_add(1, Ordering::SeqCst);
        inner.reclaim = Some(self.smp.as_ref().map(|s| s.running()).unwrap_or_default());
    }

    /// Empties the region for new blocks if every CPU has left guest code
    /// since it was retired: a CPU then enters only after seeing the new
    /// epoch (the sequentially consistent order of its `Smp::enter` and the
    /// epoch's increment), and forgets the old blocks before it runs any
    /// code. Returns whether there is room again.
    fn reuse(&self, inner: &mut SharedInner) -> bool {
        let Some(running) = &inner.reclaim else {
            return false;
        };
        if !self.smp.as_ref().is_none_or(|s| s.passed(running)) {
            return false;
        }
        inner.reclaim = None;
        inner.reused_at = Some(std::time::Instant::now());
        let c = &mut inner.cache;
        // The stubs stay where they are, unchanged.
        c.cursor = inner.stubs_end;
        c.cold = c.segment;
        c.dirty.clear();
        c.epoch += 1;
        inner.next_slot = 0;
        self.slots.store(0, Ordering::SeqCst);
        inner.settled = inner.seq;
        self.full.store(false, Ordering::Relaxed);
        self.reclaimed.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// The epoch translated code runs in (`CodeCache::entering`).
    fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Patches the direct chain at `site` (a branch in shared code that ran
    /// in `epoch`) to the shared block entered at `entry`, if every CPU may
    /// already run it.
    fn chain(&self, site: u64, entry: u64, epoch: u64) {
        if !self.contains(entry) {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        if self.epoch.load(Ordering::Relaxed) != epoch {
            // The site may lie in reused space by now.
            return;
        }
        let off = (entry - self.base) as usize;
        if !inner.cache.entry_pages.contains_key(&off) || !inner.settled(off, self.smp.as_deref()) {
            return;
        }
        let epoch = inner.cache.epoch;
        inner.cache.chain(site, epoch, entry);
        if !inner.cache.dirty.is_empty() {
            self.chains.fetch_add(1, Ordering::Relaxed);
        }
        inner.cache.sync();
    }

    /// Points the guarded chain whose literal is at `literal` at the shared
    /// block entered at `entry`, unless it already goes elsewhere or not
    /// every CPU may run the block yet. Returns the chain's slot and the
    /// physical page of the block when the branch goes there.
    fn chain_guarded(&self, literal: u64, entry: u64, epoch: u64) -> Option<(u32, u64)> {
        if !self.contains(entry)
            || !self.contains(literal)
            || literal + 16 > self.end
            || literal & 7 != 0
        {
            return None;
        }
        let mut inner = self.inner.lock().unwrap();
        if self.epoch.load(Ordering::Relaxed) != epoch {
            return None;
        }
        let base = self.base;
        let cursor = inner.cache.cursor as u64;
        // SAFETY: inside the region, a literal written before it was
        // published and never changed: the slot, then the branch's address.
        let [slot, site] = unsafe { (literal as *const [u64; 2]).read() };
        let off = (entry - base) as usize;
        let page = *inner.cache.entry_pages.get(&off)?;
        let delta = entry.wrapping_sub(site) as i64;
        if site < base
            || site >= base + cursor
            || !(-(1 << 27)..(1 << 27)).contains(&delta)
            || slot >= MAX_GUARD_SLOTS as u64
        {
            return None;
        }
        match inner.sites.get(&site) {
            Some(&to) if to == entry => {}
            Some(_) => return None,
            None => {
                if !inner.settled(off, self.smp.as_deref()) {
                    return None;
                }
                let at = (site - base) as usize;
                let mut w = inner.cache.region.writer();
                w.patch_word(at, b(delta));
                drop(w);
                inner.cache.dirty.push((at, 4));
                inner.cache.sync();
                inner.sites.insert(site, entry);
                self.chains.fetch_add(1, Ordering::Relaxed);
            }
        }
        Some((slot as u32, page))
    }

    /// Drops the shared blocks translated from the 4 KiB physical page at
    /// `pa`: CPUs translate it afresh. (Their space is not reused.)
    pub fn invalidate_page(&self, pa: u64) {
        let mut inner = self.inner.lock().unwrap();
        self.gen_slot(pa).fetch_add(1, Ordering::Release);
        inner.cache.invalidate_page(pa);
    }

    /// Takes kept translations from `store` and leaves new ones there.
    pub fn persist(&self, store: Arc<PCache>) {
        self.inner.lock().unwrap().cache.persist(store);
    }

    /// Drops every shared block.
    pub fn invalidate_all(&self) {
        let mut inner = self.inner.lock().unwrap();
        self.all_gen.fetch_add(1, Ordering::Release);
        let c = &mut inner.cache;
        c.blocks.clear();
        c.pages.clear();
        c.entry_pages.clear();
    }
}

/// Blocks translated by one CPU, kept for the others of the machine (see the
/// module's comment).
pub struct Templates {
    store: Mutex<Store>,
    /// How many CPUs may take a template; it goes once the others all have.
    cpus: usize,
    /// The most memory the templates take (`MAX_TEMPLATE_BYTES`).
    budget: usize,
    /// Templates used, and translations made, while sharing.
    pub hits: AtomicU64,
    pub made: AtomicU64,
    /// Templates found stale, replaced by a second translation, and times
    /// the store was emptied for its size.
    pub stale: AtomicU64,
    pub replaced: AtomicU64,
    pub cleared: AtomicU64,
}

/// The templates in two generations: new ones go into the young map, and
/// when it fills half the budget the old map is dropped and the young one
/// becomes old. So the templates made most recently, which the other CPUs
/// are likeliest still to want, survive the cap.
#[derive(Default)]
struct Store {
    maps: [FastMap<TemplateKey, (Arc<Template>, usize)>; 2],
    /// The memory each generation's templates take, about, and the most
    /// both took.
    bytes: [usize; 2],
    peak: usize,
}

impl Store {
    fn remove(&mut self, k: &TemplateKey) -> bool {
        for g in 0..2 {
            if let Some((t, _)) = self.maps[g].remove(k) {
                self.bytes[g] -= t.bytes();
                return true;
            }
        }
        false
    }

    fn get_mut(&mut self, k: &TemplateKey) -> Option<&mut (Arc<Template>, usize)> {
        let [young, old] = &mut self.maps;
        young.get_mut(k).or_else(|| old.get_mut(k))
    }

    fn len(&self) -> usize {
        self.maps[0].len() + self.maps[1].len()
    }
}

/// The most memory templates take. Code that one CPU alone runs leaves its
/// templates here until their generation goes.
const MAX_TEMPLATE_BYTES: usize = 16 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TemplateKey {
    pa: u64,
    pc: u64,
    /// The block's mode, and bit 8 for the fast paths.
    mode: u32,
}

/// A translated block as one CPU placed it, for another to copy: its code
/// and cold sections as they were laid out at `code_at` and `cold_at` in
/// the region at `base`, the words that depend on that (`relocs`), its
/// further entries (guest PC, offset in the code) and the guest words it
/// was translated from.
struct Template {
    /// The code, the cold code and the guest words, one after the other
    /// (one allocation): `code_len` and `cold_len` words of the first two.
    words: Vec<u32>,
    code_len: usize,
    cold_len: usize,
    relocs: Vec<Reloc>,
    entries: Vec<(u64, usize)>,
    code_at: u64,
    cold_at: u64,
    base: u64,
    /// The room the block took: its code's size bound and cold code's size,
    /// so a copy is laid out exactly as a translation of its own would be.
    room: (usize, usize),
    layout: [u64; 22],
    /// Fastmem fault sites: (word in the cold section, its address, slow
    /// path in the cold section, its address), as placed.
    fm: Vec<(bool, u64, bool, u64)>,
}

/// What a translation is to leave for the other CPUs: where, and from what.
struct Keep<'a> {
    templates: &'a Templates,
    key: TemplateKey,
    guest: &'a [u32],
    layout: [u64; 22],
}

/// What a translation is to leave in the persistent store.
struct Persist<'a> {
    store: &'a PCache,
    mode: u32,
    pc: u64,
    words: &'a [u32],
}

/// Why a kept block was not placed.
enum Placing {
    /// No room: after emptying the cache it may be.
    Full,
    /// A branch would not reach where it goes: translate it instead.
    Bad,
}

impl Template {
    fn code(&self) -> &[u32] {
        &self.words[..self.code_len]
    }

    fn cold(&self) -> &[u32] {
        &self.words[self.code_len..self.code_len + self.cold_len]
    }

    fn guest(&self) -> &[u32] {
        &self.words[self.code_len + self.cold_len..]
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.words.len() * 4
            + self.relocs.len() * std::mem::size_of::<Reloc>()
            + self.entries.len() * 16
            + 64
    }
}

/// Whether `a` and `b` hold the same words: a loop the compiler vectorises
/// (the C library's `memcmp` may go a byte at a time).
fn same_words(a: &[u32], b: &[u32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |acc, (x, y)| acc | (x ^ y)) == 0
}

impl Templates {
    pub fn new(cpus: usize) -> Arc<Self> {
        Self::with_budget(cpus, MAX_TEMPLATE_BYTES)
    }

    pub fn with_budget(cpus: usize, budget: usize) -> Arc<Self> {
        Arc::new(Templates {
            store: Mutex::new(Store::default()),
            cpus,
            budget,
            hits: AtomicU64::new(0),
            made: AtomicU64::new(0),
            stale: AtomicU64::new(0),
            replaced: AtomicU64::new(0),
            cleared: AtomicU64::new(0),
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
    /// The template for `k` if it still fits, of at most `limit` guest
    /// words (one longer stays, for the CPUs that can use it).
    fn take(
        &self,
        k: TemplateKey,
        words: &[u32],
        limit: usize,
        layout: &[u64; 22],
    ) -> Option<Arc<Template>> {
        let mut store = self.store.lock().unwrap();
        let (t, uses) = store.get_mut(&k)?;
        let guest = t.guest();
        if guest.len() > limit {
            return None;
        }
        let fits = guest.len() <= words.len()
            && same_words(guest, &words[..guest.len()])
            && t.layout == *layout;
        if !fits {
            // Stale (the guest rewrote the code): the next translation
            // replaces it.
            self.stale.fetch_add(1, Ordering::Relaxed);
            store.remove(&k);
            return None;
        }
        let t = t.clone();
        *uses += 1;
        if *uses + 1 >= self.cpus {
            store.remove(&k);
        }
        Some(t)
    }

    fn put(&self, k: TemplateKey, t: Template) {
        let bytes = t.bytes();
        let mut store = self.store.lock().unwrap();
        if store.remove(&k) {
            self.replaced.fetch_add(1, Ordering::Relaxed);
        }
        if store.bytes[0] + bytes > self.budget / 2 {
            self.cleared.fetch_add(1, Ordering::Relaxed);
            store.maps[1] = std::mem::take(&mut store.maps[0]);
            store.bytes[1] = std::mem::take(&mut store.bytes[0]);
        }
        store.bytes[0] += bytes;
        store.peak = store.peak.max(store.bytes[0] + store.bytes[1]);
        store.maps[0].insert(k, (Arc::new(t), 0));
    }

    /// How many templates are kept.
    pub fn len(&self) -> usize {
        self.store.lock().unwrap().len()
    }

    /// The memory the templates take now, and the most they took.
    pub fn bytes(&self) -> (usize, usize) {
        let store = self.store.lock().unwrap();
        (store.bytes[0] + store.bytes[1], store.peak)
    }
}

/// The shared code was emptied for reuse since a CPU last ran guest code
/// (`CodeCache::entering`).
#[derive(Debug, PartialEq, Eq)]
pub struct Emptied;

/// A context synchronization event: this thread's instruction fetch sees
/// the code made visible (to the point of unification, by any CPU) before.
#[inline]
fn isb() {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: a barrier.
    unsafe {
        std::arch::asm!("isb", options(nostack, preserves_flags))
    };
}

/// Whether every template placed is checked against a translation of its
/// own (`CRATE_JIT_SHARE_VERIFY=1`; slow, for testing).
fn verify_templates() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CRATE_JIT_SHARE_VERIFY").is_some_and(|v| v != "0"))
}

/// Templates checked by `verify_templates`.
pub static VERIFIED: AtomicU64 = AtomicU64::new(0);

/// A fault while translating: the region filled up.
#[derive(Debug)]
pub enum TranslateError {
    OutOfSpace,
}

impl CodeCache {
    /// A cache in `region`, whose slow path calls `helper`.
    pub fn with_region(region: JitRegion, helper: u64, fast: bool) -> Self {
        Self::with_region_for(region, helper, fast, true)
    }

    /// `with_region`; `own_chains` false for the shared code's region, whose
    /// guarded chains the jump-cache helper does not patch from a hit (they
    /// often cannot be patched yet, and would call it at every pass).
    fn with_region_for(region: JitRegion, helper: u64, fast: bool, own_chains: bool) -> Self {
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
            scratch: Vec::new(),
            scratch_cold: Vec::new(),
            scode: None,
            views: FastMap::default(),
            view_pages: FastMap::default(),
            guard_table: Vec::new(),
            guard_set: Vec::new(),
            guard_into: FastMap::default(),
            seen: 0,
            read_gen: None,
            sepoch: 0,
            shared_views: 0,
            own_chains,
            pcache: None,
            rewritten: FastMap::default(),
            placed: Vec::new(),
            churn: Churn::default(),
            made_before: std::env::var_os("CRATE_JIT_STATS").map(|_| FastMap::default()),
            fm_sites: FastMap::default(),
            fm_code: Default::default(),
        };
        cache.cold = cache.segment;
        cache.emit_stubs();
        cache
    }

    /// Shares translations with the other caches given the same templates.
    pub fn share(&mut self, templates: Arc<Templates>) {
        self.shared = Some(templates);
    }

    /// Takes translations from `store` instead of translating where it has
    /// them, and leaves its own there.
    pub fn persist(&mut self, store: Arc<PCache>) {
        self.pcache = Some(store);
    }

    /// Runs the kernel (EL1) code from `code`, which the other CPUs given it
    /// run too, wherever it can be shared.
    pub fn share_code(&mut self, code: Arc<SharedCode>) {
        self.scode = Some(code);
    }

    /// The shared code, if this cache runs any.
    pub fn shared_code(&self) -> Option<&Arc<SharedCode>> {
        self.scode.as_ref()
    }

    /// Called before reading the guest words of the 4 KiB page at `pa` to
    /// translate them: notes the generation of the page's shared code.
    #[inline]
    pub fn reading_code(&mut self, pa: u64) {
        if let Some(code) = &self.scode {
            self.read_gen = Some((pa >> 12, code.page_gen(pa)));
        }
    }

    /// Before translated code runs, once this CPU counts as running guest
    /// code (`Smp::enter`): if shared code was published since the last
    /// time, synchronizes this CPU's instruction fetch with it (ISB) and
    /// makes the guard table cover its slots. Returns the table's address.
    ///
    /// `Err` if the shared region was emptied for reuse since this CPU last
    /// ran: it has now forgotten every shared block (its lookups and guard
    /// keys), and must leave guest code, drop its jump caches' entries and
    /// find its block again.
    #[inline]
    pub fn entering(&mut self) -> Result<Option<u64>, Emptied> {
        let Some(code) = self.scode.as_ref() else {
            return Ok(None);
        };
        let epoch = code.epoch();
        if epoch != self.sepoch {
            self.sepoch = epoch;
            self.views.clear();
            self.view_pages.clear();
            self.forget_shared_guards();
            return Err(Emptied);
        }
        let published = code.published.load(Ordering::SeqCst);
        if published != self.seen {
            self.seen = published;
            isb();
            let slots = code.slots.load(Ordering::SeqCst) as usize;
            if slots > self.guard_table.len() {
                let n = slots.next_power_of_two().max(4096);
                self.guard_table.resize(n, translate::NEVER_KEY);
            }
        }
        Ok(Some(self.guard_table.as_ptr() as u64))
    }

    /// Where the stubs are from the start of the region: caches with the
    /// same layout can take each other's templates.
    fn layout(&self) -> [u64; 22] {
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
            at(s.jc_kicked[0]),
            at(s.jc_kicked[1]),
            at(s.jc_kicked_ret[0]),
            at(s.jc_kicked_ret[1]),
            at(s.jc_miss_ret[0]),
            at(s.jc_miss_ret[1]),
            at(s.jc_miss_pc[0]),
            at(s.jc_miss_pc[1]),
            at(s.jc_miss_saved[0]),
            at(s.jc_miss_saved[1]),
        ]
    }

    /// The sharing counters: made, used, stale, replaced, store emptied.
    pub fn template_counts(&self) -> [u64; 5] {
        self.shared.as_ref().map_or([0; 5], |t| {
            [&t.made, &t.hits, &t.stale, &t.replaced, &t.cleared].map(|c| c.load(Ordering::Relaxed))
        })
    }

    /// What the templates this cache shares take: now, at most (bytes).
    pub fn template_bytes(&self) -> (usize, usize) {
        self.shared.as_ref().map_or((0, 0), |t| t.bytes())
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
        let stats = std::env::var_os("CRATE_JIT_STATS").is_some();
        for el in 0..2 {
            let mut asm = Asm::new();
            let base = self.exec(self.cursor);
            let lookups = crate::translate::fast_exceptions() && self.fast;
            // A chain's lookup that hits calls the helper to patch the chain
            // only when its target is within 2^n bytes of these stubs, at
            // the region's start (a block's own region; a chain into shared
            // code is never patched).
            let own = (lookups && self.own_chains)
                .then(|| usize::BITS - 1 - self.capacity.leading_zeros());
            let at = emit::jc_stubs(
                &mut asm,
                el,
                self.stubs.save,
                stats,
                emit::JC_COPIES,
                lookups.then_some(self.helper),
                own,
            );
            self.place(asm);
            let el = el as usize;
            self.stubs.jc[el] = base + at.first as u64;
            self.stubs.jc_stride[el] = at.stride as u64;
            self.stubs.jc_ret[el] = base + at.ret as u64;
            self.stubs.jc_miss[el] = base + at.miss as u64;
            self.stubs.jc_chain[el] = base + at.chain as u64;
            self.stubs.jc_kicked[el] = base + at.kicked as u64;
            self.stubs.jc_kicked_ret[el] = base + at.kicked_ret as u64;
            self.stubs.jc_miss_ret[el] = base + at.miss_ret as u64;
            self.stubs.jc_miss_pc[el] = base + at.miss_pc as u64;
            self.stubs.jc_miss_saved[el] = base + at.miss_saved as u64;
        }
        // After the lookups: a fault the helper takes goes to EL1's.
        let mut asm = Asm::new();
        emit::mem_stub(&mut asm, self.helper, self.stubs.jc[1]);
        self.stubs.mem = self.place(asm);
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
        self.churn.bytes += bytes as u64;
        self.cursor += bytes;
        // Keep blocks 16-byte aligned.
        self.cursor = self.cursor.next_multiple_of(16);
    }

    /// The entry of a cached block.
    pub fn lookup(&self, key: &BlockKey) -> Option<u64> {
        match self.blocks.get(key) {
            Some(&off) => Some(self.exec(off)),
            None if self.scode.is_some() => self.views.get(key).copied(),
            None => None,
        }
    }

    /// Translates the block for `key`, at guest `pc`, from `words` (the guest
    /// code from the PC to the end of its page) and returns its entry. On a
    /// full region the cache is emptied first (which the caller sees as a new
    /// epoch).
    pub fn translate(&mut self, key: BlockKey, pc: u64, words: &[u32], ctx: Ctx) -> u64 {
        let limit = if ctx.debug {
            1
        } else {
            self.call_limit(key, words)
        };
        if let Some(&(n, hash)) = self.made_before.as_ref().and_then(|m| m.get(&key)) {
            self.churn.again += 1;
            if words.len() >= n as usize && words_hash(&words[..n as usize]) == hash {
                self.churn.again_same += 1;
            }
        }
        // Kernel code: the block every CPU runs, if it may be shared.
        if let Some(code) = &self.scode {
            let seen_gen = match self.read_gen.take() {
                Some((page, g)) if page == key.pa >> 12 => g,
                // Words read without noting it (tests): as of now.
                _ => code.page_gen(key.pa),
            };
            if key.mode == 1 && !ctx.debug && ctx.fast {
                if let Some(entry) = code.get(key, pc, words, ctx, seen_gen) {
                    self.shared_views += 1;
                    if self.views.insert(key, entry).is_none() {
                        self.view_pages.entry(key.pa >> 12).or_default().push(key);
                    }
                    return entry;
                }
            }
        }
        let shared = if ctx.debug { None } else { self.shared.clone() };
        let tkey = Templates::key(key, pc, ctx.fast);
        if let Some(templates) = &shared {
            if let Some(t) = templates.take(tkey, words, limit, &self.layout()) {
                templates.hits.fetch_add(1, Ordering::Relaxed);
                self.shared_hits += 1;
                self.note_made(key, t.guest());
                let entry = self.install_template(key, &t).unwrap_or_else(|_| {
                    self.reset();
                    self.install_template(key, &t)
                        .expect("a block in an empty cache")
                });
                self.note_live(key, entry, t.guest());
                if verify_templates() {
                    // Its own length: another CPU may have stopped it at a
                    // call this one has not translated (`call_limit`).
                    self.verify(entry, &t, ctx, pc, words, t.guest().len());
                }
                return entry;
            }
        }
        // Kept from an earlier run, or from another page in this one.
        let store = self
            .pcache
            .clone()
            .filter(|_| !ctx.debug && ctx.guard_slots.is_none());
        let pmode = key.mode | (ctx.fast as u32) << 8;
        if let Some(store) = &store {
            if let Some(entry) = self.from_store(store, key, pmode, pc, words, ctx, limit) {
                return entry;
            }
        }
        let keep = |s: &Self| {
            shared.as_deref().map(|templates| Keep {
                templates,
                key: tkey,
                guest: words,
                layout: s.layout(),
            })
        };
        let spare = std::mem::take(&mut self.spare);
        let block = translate::translate(ctx, pc, words, limit, spare);
        self.note_made(key, &words[..block.guest_len().min(words.len())]);
        let mut guest_len = block.guest_len().min(words.len());
        let k = keep(self);
        // (Not a JIT's code: no later run has the same.)
        let store = store.filter(|_| !self.rewritten.contains_key(&(key.pa >> 12)));
        let p = store.as_deref().map(|store| Persist {
            store,
            mode: pmode,
            pc,
            words,
        });
        let entry = self.install_kept(key, block, k, p).unwrap_or_else(|_| {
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
            guest_len = block.guest_len().min(words.len());
            let k = keep(self);
            let p = store.as_deref().map(|store| Persist {
                store,
                mode: pmode,
                pc,
                words,
            });
            self.install_kept(key, block, k, p)
                .expect("a block in an empty cache")
        });
        self.note_live(key, entry, &words[..guest_len]);
        entry
    }

    /// Notes what `revalidate_page` needs about the block for `key` just
    /// placed at `entry`, made from the guest words `guest`, if the guest
    /// rewrites its page.
    fn note_live(&mut self, key: BlockKey, entry: u64, guest: &[u32]) {
        let off = (entry - self.exec(0)) as usize;
        if let Some(r) = self.rewritten.get_mut(&(key.pa >> 12)) {
            r.blocks.push(Live {
                at: (key.pa & 0xfff) as usize / 4,
                words: guest.into(),
                code: (off, self.cursor),
                entries: self.placed.clone(),
            });
        }
    }

    /// Notes, with `CRATE_JIT_STATS`, the words `key`'s block was made from.
    fn note_made(&mut self, key: BlockKey, guest: &[u32]) {
        if let Some(m) = &mut self.made_before {
            m.insert(key, (guest.len() as u32, words_hash(guest)));
        }
    }

    /// How many of `words` the EL0 block for `key` may cover: up to a call
    /// (BL, BLR) that is translated already, in a live block of the same
    /// kind. The new block goes on to that one (an unguarded chain in the
    /// page) instead of having a copy of the call.
    ///
    /// The jump cache has one entry for the address a call returns to, but
    /// each copy of the call is a host BL that pushes the address after
    /// itself on the CPU's return stack: every return to any copy but the
    /// one the entry names was mispredicted (measured: 16% of python's
    /// returns). Which copy of a block runs is never more than a matter of
    /// speed: each is correct on its own.
    ///
    /// Not at a call right after a call: the first one's return point would
    /// be no entry (see `Block::emit_call`), and so mispredicted too.
    fn call_limit(&self, key: BlockKey, words: &[u32]) -> usize {
        if key.mode & 7 != 0 || !self.fast || !translate::call_once() {
            return MAX_BLOCK;
        }
        let mut after_call = true;
        for (i, &w) in words.iter().enumerate().take(MAX_BLOCK) {
            let call = w >> 26 == 0b100101 || w & 0xffff_fc1f == 0xd63f_0000;
            if call && !after_call {
                let k = BlockKey {
                    pa: key.pa + 4 * i as u64,
                    mode: key.mode,
                };
                if self.blocks.contains_key(&k) {
                    return i;
                }
            }
            // B, BR and RET, which end every block.
            if w >> 26 == 0b000101 || w & 0xff9f_fc1f == 0xd61f_0000 && !call {
                break;
            }
            // The first word is the block's own start, never a stop.
            after_call = call;
        }
        MAX_BLOCK
    }

    /// Places the block for `key` from `store` if it has it, for the words
    /// at `pc`; None to translate it.
    #[allow(clippy::too_many_arguments)]
    fn from_store(
        &mut self,
        store: &PCache,
        key: BlockKey,
        mode: u32,
        pc: u64,
        words: &[u32],
        ctx: Ctx,
        limit: usize,
    ) -> Option<u64> {
        let blob = store.lookup(mode, pc, words, limit, &self.layout())?;
        let Some(e) = pcache::Entry::parse(blob.words()) else {
            store.refuse();
            return None;
        };
        let entry = match self.install_persisted(key, &e, None) {
            Ok(entry) => entry,
            Err(Placing::Full) => {
                self.reset();
                match self.install_persisted(key, &e, None) {
                    Ok(entry) => entry,
                    Err(_) => {
                        store.refuse();
                        return None;
                    }
                }
            }
            Err(Placing::Bad) => {
                store.refuse();
                return None;
            }
        };
        self.note_made(key, e.guest);
        self.note_live(key, entry, e.guest);
        if store.verify {
            // Its own length: it may have been stopped at a call.
            self.verify_persisted(entry, &e, ctx, words, e.guest.len());
        }
        Some(entry)
    }

    /// Checks that the kept block placed at `entry` is word for word what
    /// translating it here would have made at the PC it was made for
    /// (`CRATE_JIT_PCACHE_VERIFY`).
    fn verify_persisted(
        &mut self,
        entry: u64,
        e: &pcache::Entry,
        ctx: Ctx,
        words: &[u32],
        limit: usize,
    ) {
        let mut block = translate::translate(
            Ctx {
                stubs: self.stubs,
                ..ctx
            },
            e.pc,
            words,
            limit,
            translate::Spare::default(),
        );
        let off = (entry - self.exec(0)) as usize;
        let cold = self.cold;
        let room = (block.asm.size_bound() + 16, block.asm.cold_size());
        block.asm.finish_split(entry, self.exec(cold));
        let read = |at: usize, n: usize| -> Vec<u32> {
            // SAFETY: inside the region, just written.
            unsafe {
                std::slice::from_raw_parts(self.region.exec_base().add(at).cast::<u32>(), n)
                    .to_vec()
            }
        };
        let cold_words = block.asm.cold_words();
        let ok = room == e.room
            && block.guest_len() == e.guest.len()
            && read(off, block.asm.words.len()) == block.asm.words
            && e.code.len() == block.asm.words.len()
            && e.cold.len() == cold_words.len()
            && (cold_words.is_empty() || read(cold, cold_words.len()) == cold_words);
        if !ok {
            panic!(
                "a kept block placed at {entry:#x} for guest pc {:#x} differs from its translation",
                e.pc
            );
        }
        VERIFIED.fetch_add(1, Ordering::Relaxed);
    }

    /// Places a kept block here: its words, with those that depend on where
    /// the code is moved along with it. Refuses (`Placing::Bad`) one whose
    /// relocated branches would not reach, before writing anything.
    fn install_persisted(
        &mut self,
        key: BlockKey,
        e: &pcache::Entry,
        first_slot: Option<u32>,
    ) -> Result<u64, Placing> {
        let (off, cold) = self
            .reserve(e.room.0, e.room.1)
            .map_err(|_| Placing::Full)?;
        let (code_at, cold_at, base) = (self.exec(off), self.exec(cold), self.exec(0));
        let moved = |to: RelocTo| match to {
            RelocTo::Code => code_at.wrapping_sub(e.code_at),
            RelocTo::Cold => cold_at.wrapping_sub(e.cold_at),
            RelocTo::Region => base.wrapping_sub(e.base),
        };
        let mut code = std::mem::take(&mut self.scratch);
        code.clear();
        code.extend_from_slice(e.code);
        let mut cold_words = std::mem::take(&mut self.scratch_cold);
        cold_words.clear();
        cold_words.extend_from_slice(e.cold);
        let mut ok = true;
        for r in e.relocs() {
            let (words, site_moved) = if r.cold {
                (&mut cold_words, cold_at.wrapping_sub(e.cold_at))
            } else {
                (&mut code, code_at.wrapping_sub(e.code_at))
            };
            let i = r.at as usize / 4;
            if r.address {
                let v = (words[i] as u64 | (words[i + 1] as u64) << 32).wrapping_add(moved(r.to));
                words[i] = v as u32;
                words[i + 1] = (v >> 32) as u32;
            } else {
                let delta = r
                    .kind
                    .delta(words[i])
                    .wrapping_add(moved(r.to).wrapping_sub(site_moved) as i64);
                if !r.kind.fits(delta) {
                    ok = false;
                    break;
                }
                words[i] = r.kind.redo(words[i], delta);
            }
        }
        if e.guard_count() > 0 {
            match first_slot {
                Some(first) => e.give_slots(first, &mut code, &mut cold_words),
                None => ok = false,
            }
        }
        if ok {
            if !cold_words.is_empty() {
                let mut w = self.region.writer();
                w.write_words(cold, &cold_words);
                drop(w);
                self.dirty.push((cold, cold_words.len() * 4));
                self.cold = cold;
            }
            self.put(&code);
            self.note_fm(key, off, cold, cold_words.len() * 4);
        }
        self.scratch = code;
        self.scratch_cold = cold_words;
        if !ok {
            return Err(Placing::Bad);
        }
        let at = |cold: bool, o: u32| if cold { cold_at } else { code_at } + o as u64;
        for (c, o, to_cold, to) in e.fm_sites() {
            self.fm_sites.insert(at(c, o), (at(to_cold, to), key.pa));
        }
        self.add_entries(key, off, e.entries());
        Ok(self.exec(off))
    }

    /// A block that only raises an instruction abort; run once, never cached.
    pub fn fetch_fault(&mut self, pc: u64, fsc: u8, ctx: Ctx) -> u64 {
        let block = translate::fetch_fault(ctx, pc, fsc, std::mem::take(&mut self.spare));
        let key = BlockKey {
            pa: u64::MAX,
            mode: 0,
        };
        self.install(key, block, None).unwrap_or_else(|_| {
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
            self.install(key, block, None)
                .expect("a block in an empty cache")
        })
    }

    /// Checks that the copy of `t` placed at `entry` is word for word what
    /// translating the block here would have made (`CRATE_JIT_SHARE_VERIFY`).
    fn verify(&mut self, entry: u64, t: &Template, ctx: Ctx, pc: u64, words: &[u32], limit: usize) {
        let mut block = translate::translate(
            Ctx {
                stubs: self.stubs,
                ..ctx
            },
            pc,
            words,
            limit,
            translate::Spare::default(),
        );
        let off = (entry - self.exec(0)) as usize;
        let cold = self.cold;
        let room = (block.asm.size_bound() + 16, block.asm.cold_size());
        block.asm.finish_split(entry, self.exec(cold));
        let read = |at: usize, n: usize| -> Vec<u32> {
            // SAFETY: inside the region, just written.
            unsafe {
                std::slice::from_raw_parts(self.region.exec_base().add(at).cast::<u32>(), n)
                    .to_vec()
            }
        };
        let cold_words = block.asm.cold_words();
        let ok = room == t.room
            && read(off, block.asm.words.len()) == block.asm.words
            && (cold_words.is_empty() || read(cold, cold_words.len()) == cold_words);
        if !ok {
            panic!(
                "a template placed at {entry:#x} for guest pc {pc:#x} differs from its translation"
            );
        }
        VERIFIED.fetch_add(1, Ordering::Relaxed);
    }

    /// Places another CPU's translation here: its words, with those that
    /// depend on where the code is moved along with it.
    fn install_template(&mut self, key: BlockKey, t: &Template) -> Result<u64, TranslateError> {
        let (off, cold) = self.reserve(t.room.0, t.room.1)?;
        let (code_at, cold_at, base) = (self.exec(off), self.exec(cold), self.exec(0));
        let moved = |to: RelocTo| match to {
            RelocTo::Code => code_at.wrapping_sub(t.code_at),
            RelocTo::Cold => cold_at.wrapping_sub(t.cold_at),
            RelocTo::Region => base.wrapping_sub(t.base),
        };
        let mut code = std::mem::take(&mut self.scratch);
        code.clear();
        code.extend_from_slice(t.code());
        let mut cold_words = std::mem::take(&mut self.scratch_cold);
        cold_words.clear();
        cold_words.extend_from_slice(t.cold());
        for r in &t.relocs {
            let (words, site_moved) = if r.cold {
                (&mut cold_words, cold_at.wrapping_sub(t.cold_at))
            } else {
                (&mut code, code_at.wrapping_sub(t.code_at))
            };
            let i = r.at as usize / 4;
            if r.address {
                let v = (words[i] as u64 | (words[i + 1] as u64) << 32).wrapping_add(moved(r.to));
                words[i] = v as u32;
                words[i + 1] = (v >> 32) as u32;
            } else {
                // The target moved by its section's distance, the branch by
                // its own.
                let delta = r.kind.delta(words[i]) + moved(r.to).wrapping_sub(site_moved) as i64;
                words[i] = r.kind.redo(words[i], delta);
            }
        }
        if !cold_words.is_empty() {
            let mut w = self.region.writer();
            w.write_words(cold, &cold_words);
            drop(w);
            self.dirty.push((cold, cold_words.len() * 4));
            self.cold = cold;
        }
        let cold_len = cold_words.len() * 4;
        self.put(&code);
        self.note_fm(key, off, cold, cold_len);
        self.scratch = code;
        self.scratch_cold = cold_words;
        for &(at_cold, at, to_cold, to) in &t.fm {
            let moved_in = |cold: bool| {
                if cold {
                    cold_at.wrapping_sub(t.cold_at)
                } else {
                    code_at.wrapping_sub(t.code_at)
                }
            };
            self.fm_sites.insert(
                at.wrapping_add(moved_in(at_cold)),
                (to.wrapping_add(moved_in(to_cold)), key.pa),
            );
        }
        self.add_entries(key, off, t.entries.iter().copied());
        Ok(self.exec(off))
    }

    fn install(
        &mut self,
        key: BlockKey,
        block: translate::Block,
        keep: Option<Keep>,
    ) -> Result<u64, TranslateError> {
        self.install_kept(key, block, keep, None)
    }

    /// `install`, leaving a template for the other CPUs (`keep`) and an entry
    /// in the persistent store (`persist`) where the block may be copied.
    fn install_kept(
        &mut self,
        key: BlockKey,
        mut block: translate::Block,
        keep: Option<Keep>,
        persist: Option<Persist>,
    ) -> Result<u64, TranslateError> {
        // Before resolving the block's branches: one to the stubs from past
        // the end of the capacity would not reach them.
        let guest_len = block.guest_len();
        let asm = &mut block.asm;
        // A template needs to know which words depend on where the code is.
        asm.keep_relocs = keep.is_some() || persist.is_some();
        let room = (asm.size_bound() + 16, asm.cold_size());
        let (off, cold) = self.reserve(room.0, room.1)?;
        let (code_at, cold_at) = (self.exec(off), self.exec(cold));
        asm.finish_split(code_at, cold_at);
        let at = |cold: bool, off: u32| if cold { cold_at } else { code_at } + off as u64;
        let mut fm = Vec::new();
        let mut fm_off = Vec::new();
        for s in &block.fm_sites {
            let (to_cold, to) = asm.label_pos(s.slow);
            for w in (s.start..s.end).step_by(4) {
                self.fm_sites
                    .insert(at(s.cold, w), (at(to_cold, to), key.pa));
                if keep.is_some() {
                    fm.push((s.cold, at(s.cold, w), to_cold, at(to_cold, to)));
                }
                if persist.is_some() {
                    fm_off.push((s.cold, w, to_cold, to));
                }
            }
        }
        let cold_words = asm.cold_words();
        if !cold_words.is_empty() {
            let mut w = self.region.writer();
            w.write_words(cold, cold_words);
            drop(w);
            self.dirty.push((cold, cold_words.len() * 4));
            self.cold = cold;
        }
        self.put(&asm.words);
        self.note_fm(key, off, cold, cold_words.len() * 4);
        if !block.fetch_faulted {
            // The block's further entries (where its calls return to) are
            // each the block for their own guest PC from now on.
            let start = block.start;
            let entries = block
                .entries
                .iter()
                .map(|&(pc, label)| (pc.wrapping_sub(start), asm.offset_of(label) as usize));
            let (base, end) = (self.exec(0), self.exec(self.capacity));
            let copyable = !block.per_cpu && asm.externals_within(base, end);
            if let Some(p) = persist.filter(|_| copyable) {
                let entries: Vec<(u64, usize)> = entries.clone().collect();
                let slots = translate::slot_places(&block.slot_sites, asm);
                p.store.record(&pcache::Made {
                    mode: p.mode,
                    pc: p.pc,
                    words: p.words,
                    guest_len,
                    code: &asm.words,
                    cold: cold_words,
                    relocs: asm.relocs(),
                    entries: &entries,
                    slots: &slots,
                    fm: &fm_off,
                    code_at,
                    cold_at,
                    base,
                    room,
                    layout: self.layout(),
                });
            }
            if let Some(k) = keep.filter(|_| copyable) {
                let n = guest_len.min(k.guest.len());
                k.templates.made.fetch_add(1, Ordering::Relaxed);
                k.templates.put(
                    k.key,
                    Template {
                        words: [&asm.words[..], cold_words, &k.guest[..n]].concat(),
                        code_len: asm.words.len(),
                        cold_len: cold_words.len(),
                        relocs: asm.relocs().to_vec(),
                        entries: entries.clone().collect(),
                        code_at,
                        cold_at,
                        base,
                        room,
                        layout: k.layout,
                        fm,
                    },
                );
            }
            self.add_entries(key, off, entries);
        }
        self.spare = block.into_spare();
        Ok(self.exec(off))
    }

    /// Makes the block whose code starts at `off` the block for `key`, and
    /// its further entries (each its distance in guest bytes from the start,
    /// and its offset in the code) the blocks for their own PCs.
    #[inline]
    fn add_entries(
        &mut self,
        key: BlockKey,
        off: usize,
        entries: impl Iterator<Item = (u64, usize)>,
    ) {
        let entries = entries.map(|(dist, at)| {
            let k = BlockKey {
                pa: key.pa.wrapping_add(dist),
                mode: key.mode,
            };
            (k, at)
        });
        let keys = self.pages.entry(key.pa >> 12).or_default();
        let rewritten = self.rewritten.contains_key(&(key.pa >> 12));
        self.placed.clear();
        for (k, at) in std::iter::once((key, 0)).chain(entries) {
            if self.blocks.insert(k, off + at).is_none() {
                keys.push(k);
            }
            self.entry_pages.insert(off + at, key.pa >> 12);
            if rewritten {
                self.placed.push((k, off + at));
            }
        }
    }

    /// Finds room for a block of at most `hot` bytes of code that runs and
    /// `cold` bytes of cold code: returns their offsets, moving to the next
    /// segment if this one is full.
    #[inline]
    fn reserve(&mut self, hot: usize, cold_size: usize) -> Result<(usize, usize), TranslateError> {
        let mut cold = self.cold.saturating_sub(cold_size) & !15;
        if self.cursor + hot > cold {
            // The next segment, if there is one.
            let next = (self.cursor / self.segment + 1) * self.segment;
            if next + self.segment > self.capacity {
                return Err(TranslateError::OutOfSpace);
            }
            self.cursor = next;
            self.cold = next + self.segment;
            cold = self.cold.saturating_sub(cold_size) & !15;
            if self.cursor + hot > cold {
                return Err(TranslateError::OutOfSpace);
            }
        }
        Ok((self.cursor, cold))
    }

    /// Patches the branch at `site` (a host address in this region, recorded
    /// by a block's exit in `epoch`) to jump to the block entered at `entry`.
    pub fn chain(&mut self, site: u64, epoch: u64, entry: u64) {
        if let Some(code) = &self.scode {
            if code.contains(site) {
                code.chain(site, entry, self.sepoch);
                return;
            }
            if code.contains(entry) {
                // Not from this CPU's own code into shared code: a chain
                // into it must not outlive its space (see `entering`).
                return;
            }
        }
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
        self.note_chain(off, (entry - base) as usize);
        let mut w = self.region.writer();
        w.patch_word(off, b(delta));
        drop(w);
        self.dirty.push((off, 4));
        self.chain_cond(off, entry - base);
    }

    /// The word at `off` of the used part of the region.
    fn word(&self, off: usize) -> u32 {
        // SAFETY: inside the region, which is mapped readable; this CPU
        // alone writes it.
        unsafe { (self.region.exec_base().add(off) as *const u32).read() }
    }

    /// The branch at `off` is about to be patched to go to the block entered
    /// at `to` in its own page: noted, with the word it holds, if the guest
    /// rewrites the page, so the chain can be undone when only that block
    /// goes (`revalidate_page`).
    fn note_chain(&mut self, off: usize, to: usize) {
        if self.rewritten.is_empty() {
            return;
        }
        let word = self.word(off);
        if let Some(r) = self
            .entry_pages
            .get(&to)
            .and_then(|page| self.rewritten.get_mut(page))
        {
            // Patched before and still so: the word before the first patch.
            r.chains.entry(off).or_insert((word, to)).1 = to;
        }
    }

    /// A chain that is the taken way of a conditional branch, marked by a
    /// UDF after it (see `Block::emit_cond_tails`): points the conditional
    /// branch itself at `entry` too, if it reaches, so the way costs one
    /// branch. Checks that the word the marker names is a conditional branch
    /// to the chain.
    fn chain_cond(&mut self, off: usize, entry: u64) {
        if off + 8 > self.cursor {
            return;
        }
        let marker = self.word(off + 4);
        let back = (marker & 0xffff) as usize * 4;
        if marker >> 16 != 0 || back == 0 || back > off {
            return;
        }
        let at = off - back;
        let w = self.word(at);
        // B.cond, CBZ/CBNZ (imm19 at bit 5) or TBZ/TBNZ (imm14 at bit 5).
        let (shift, bits) = if w & 0xff00_0010 == 0x5400_0000 || w & 0x7e00_0000 == 0x3400_0000 {
            (5, 19)
        } else if w & 0x7e00_0000 == 0x3600_0000 {
            (5, 14)
        } else {
            return;
        };
        let mask = (1u32 << bits) - 1;
        let imm = ((w >> shift) & mask) as i64;
        let imm = (imm << (64 - bits)) >> (64 - bits);
        if at as i64 + imm * 4 != off as i64 {
            return;
        }
        let delta = (entry as i64 - at as i64) / 4;
        if delta < -(1 << (bits - 1)) || delta >= 1 << (bits - 1) {
            return;
        }
        let patched = (w & !(mask << shift)) | ((delta as u32 & mask) << shift);
        self.note_chain(at, entry as usize);
        let mut wr = self.region.writer();
        wr.patch_word(at, patched);
        drop(wr);
        self.dirty.push((at, 4));
    }

    /// Patches the guarded chain to another page whose literal is at
    /// `literal` (recorded by its jump-cache lookup in `epoch`) to jump to the
    /// block entered at `entry`, and its guard to let the branch through for
    /// `key`.
    pub fn chain_guarded(&mut self, literal: u64, epoch: u64, entry: u64, key: u64) {
        if let Some(code) = &self.scode {
            if code.contains(literal) {
                // Shared code: the branch is everyone's, the key this CPU's.
                if let Some((slot, page)) = code.chain_guarded(literal, entry, self.sepoch) {
                    let Some(k) = self.guard_table.get_mut(slot as usize) else {
                        return;
                    };
                    if *k == translate::NEVER_KEY {
                        self.guard_set.push(slot);
                        self.guard_into.entry(page).or_default().push(slot);
                    }
                    *k = key;
                }
                return;
            }
        }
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
        self.forget_shared_guards();
    }

    /// Makes every guard of shared code this CPU gave a key fail for it.
    fn forget_shared_guards(&mut self) {
        for slot in self.guard_set.drain(..) {
            self.guard_table[slot as usize] = translate::NEVER_KEY;
        }
        self.guard_into.clear();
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
        self.churn.drops += 1;
        if let Some(literals) = self.into.remove(&(pa >> 12)) {
            self.forget(&literals);
        }
        let mut viewed = false;
        if self.scode.is_some() {
            if let Some(slots) = self.guard_into.remove(&(pa >> 12)) {
                for slot in slots {
                    // Stays in guard_set: forgetting it again is harmless.
                    self.guard_table[slot as usize] = translate::NEVER_KEY;
                }
            }
            if let Some(keys) = self.view_pages.remove(&(pa >> 12)) {
                for k in keys {
                    self.views.remove(&k);
                }
                viewed = true;
            }
        }
        viewed
            | match self.pages.remove(&(pa >> 12)) {
                Some(keys) => {
                    self.churn.hits += 1;
                    self.churn.entries += keys.len() as u64;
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

    /// The guest invalidated the code of the 4 KiB physical page at `pa`
    /// (whose words `now` reads): drops the blocks whose words are no longer
    /// the ones they were translated from, with the chains into them.
    ///
    /// A page's code goes whole the first time; from then on the page counts
    /// as rewritten, and its blocks and the chains between them are noted.
    ///
    /// The blocks kept are the translations of what the guest's memory holds
    /// now, as read by this CPU after the invalidation reached it, so they
    /// are the ones it would make again (docs/DESIGN.md, "Rewritten code").
    pub fn revalidate_page(
        &mut self,
        pa: u64,
        now: impl FnOnce() -> Option<Box<[u32; 1024]>>,
    ) -> Dropped {
        let page = pa >> 12;
        let mut noted = match self.rewritten.remove(&page) {
            // Shared (kernel) blocks are dropped by the page.
            Some(r) if keep_code() && !self.view_pages.contains_key(&page) => r,
            _ => return self.drop_page(page),
        };
        if noted.blocks.is_empty() {
            // Dropped, and none run since: a flush that comes line by line.
            self.churn.drops += 1;
            self.rewritten.insert(page, noted);
            return Dropped::Nothing;
        }
        let Some(now) = now() else {
            return self.drop_page(page);
        };
        let (kept, gone): (Vec<Live>, Vec<Live>) = noted
            .blocks
            .into_iter()
            .partition(|l| now.get(l.at..l.at + l.words.len()).is_some_and(|w| same_words(w, &l.words)));
        if kept.is_empty() {
            // All of it is new: perhaps no JIT's page any more. It counts as
            // rewritten again if this goes on.
            return self.drop_page_only(page);
        }
        self.churn.drops += 1;
        self.churn.kept += kept.len() as u64;
        noted.blocks = kept;
        if gone.is_empty() {
            self.rewritten.insert(page, noted);
            return Dropped::Nothing;
        }
        self.churn.hits += 1;
        let mut ranges: Vec<(usize, usize)> = gone.iter().map(|l| l.code).collect();
        ranges.sort_unstable();
        let in_gone = |off: usize| {
            let i = ranges.partition_point(|&(start, _)| start <= off);
            i > 0 && off < ranges[i - 1].1
        };
        // The blocks' keys, unless a later block has them since.
        for &(k, off) in gone.iter().flat_map(|l| &l.entries) {
            self.entry_pages.remove(&off);
            if self.blocks.get(&k) == Some(&off) {
                self.blocks.remove(&k);
                self.churn.entries += 1;
            }
        }
        if let Some(keys) = self.pages.get_mut(&page) {
            keys.retain(|k| self.blocks.contains_key(k));
        }
        // The chains into them from the page's other blocks: undone.
        let mut undo = Vec::new();
        noted.chains.retain(|&site, &mut (word, to)| {
            if in_gone(to) && !in_gone(site) {
                undo.push((site, word));
            }
            !in_gone(to) && !in_gone(site)
        });
        let mut w = self.region.writer();
        for (site, word) in undo {
            w.patch_word(site, word);
            self.dirty.push((site, 4));
        }
        drop(w);
        // And those from other pages: their guards fail.
        if let Some(literals) = self.into.remove(&page) {
            let (gone, kept): (Vec<usize>, Vec<usize>) = literals
                .into_iter()
                .partition(|&literal| self.guarded_target(literal).is_none_or(in_gone));
            self.forget(&gone);
            if !kept.is_empty() {
                self.into.insert(page, kept);
            }
        }
        self.rewritten.insert(page, noted);
        let base = self.exec(0);
        Dropped::Some(
            ranges
                .iter()
                .map(|&(s, e)| (base + s as u64, base + e as u64))
                .collect(),
        )
    }

    /// Where the branch of the guarded chain with this literal goes, as an
    /// offset in the region.
    fn guarded_target(&self, literal: usize) -> Option<usize> {
        let base = self.exec(0);
        // SAFETY: a literal of this epoch's code: the key, then the address
        // of the branch.
        let site = unsafe { self.region.exec_base().add(literal + 8).cast::<u64>().read() };
        let site = site.checked_sub(base)? as usize;
        if site + 4 > self.cursor {
            return None;
        }
        let word = self.word(site);
        if word >> 26 != 0b000101 {
            return None;
        }
        let delta = ((word << 6) as i32 >> 4) as isize;
        site.checked_add_signed(delta)
    }

    /// Drops all of a page's code, after which the page counts as rewritten
    /// if there was any of this CPU's own.
    fn drop_page(&mut self, page: u64) -> Dropped {
        let own = self.pages.contains_key(&page);
        let dropped = self.drop_page_only(page);
        if own && keep_code() {
            if self.rewritten.len() >= MAX_REWRITTEN {
                // (Their blocks then go whole at the next invalidation.)
                self.rewritten.clear();
            }
            self.rewritten.insert(page, Rewritten::default());
        }
        dropped
    }

    /// Drops every block translated from the 4 KiB physical page numbered
    /// `page`, with the chains into them.
    pub fn drop_page_only(&mut self, page: u64) -> Dropped {
        self.rewritten.remove(&page);
        if self.invalidate_page(page << 12) {
            Dropped::All
        } else {
            Dropped::Nothing
        }
    }

    /// Whether any block was translated from the 4 KiB physical page at `pa`.
    pub fn has_code(&self, pa: u64) -> bool {
        self.pages.contains_key(&(pa >> 12)) || self.view_pages.contains_key(&(pa >> 12))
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
        self.rewritten.clear();
        self.views.clear();
        self.view_pages.clear();
        self.fm_sites.clear();
        self.fm_code.clear();
        if !self.guard_set.is_empty() {
            self.forget_shared_guards();
        }
        self.churn.resets += 1;
        crate::timeline::ev(crate::timeline::K::Reset, 0, self.blocks.len() as u64);
        // What was written before is gone; the stubs written next are dirty.
        self.dirty.clear();
        self.epoch += 1;
        self.emit_stubs();
    }

    /// Records the code of a block just placed (from `off` to the cursor, and
    /// `cold_len` bytes of cold code at `cold`) if it is a fastmem block,
    /// dropping the records of any code it was written over.
    fn note_fm(&mut self, key: BlockKey, off: usize, cold: usize, cold_len: usize) {
        let end = self.cursor;
        let forget = |m: &mut std::collections::BTreeMap<usize, usize>, s: usize, e: usize| {
            // Records that start inside [s, e), and one that reaches into it.
            let stale: Vec<usize> = m.range(s..e).map(|(&k, _)| k).collect();
            for k in stale {
                m.remove(&k);
            }
            if let Some((&k, &v)) = m.range(..s).next_back() {
                if v > s {
                    m.remove(&k);
                }
            }
        };
        if !self.fm_code.is_empty() {
            forget(&mut self.fm_code, off, end);
            if cold_len > 0 {
                forget(&mut self.fm_code, cold, cold + cold_len);
            }
        }
        if key.mode & 8 == 0 {
            return;
        }
        self.fm_code.insert(off, end);
        if cold_len > 0 {
            self.fm_code.insert(cold, cold + cold_len);
        }
    }

    /// Whether host `addr` (a chain's site) is in a fastmem block's code.
    pub fn is_fm_code(&self, addr: u64) -> bool {
        let base = self.region.exec_base() as u64;
        let Some(off) = addr.checked_sub(base).map(|o| o as usize) else {
            return false;
        };
        self.fm_code
            .range(..=off)
            .next_back()
            .is_some_and(|(_, &end)| off < end)
    }

    /// Makes the guarded chains into the blocks of the physical page `pa`
    /// fail, so the next way in looks the block up again (its fastmem
    /// translation, now that the page is hot).
    pub fn unchain_into(&mut self, pa: u64) {
        if let Some(literals) = self.into.remove(&(pa >> 12)) {
            self.forget(&literals);
        }
    }

    /// Makes the guarded chains into the blocks of the physical page
    /// numbered `page` fail whose keys `gone` picks (a TLBI of one of the
    /// virtual pages they lead to); the others stay.
    pub fn unchain_keys(&mut self, page: u64, gone: impl Fn(u64) -> bool) {
        let Some(literals) = self.into.get_mut(&page) else {
            return;
        };
        let base = self.region.exec_base();
        // SAFETY: literals of this epoch's code, inside the region, which
        // this thread alone writes.
        let key = |off: usize| unsafe { base.add(off).cast::<u64>().read() };
        let mut picked = Vec::new();
        literals.retain(|&off| {
            let go = gone(key(off));
            if go {
                picked.push(off);
            }
            !go
        });
        self.forget(&picked);
    }

    /// The slow path of the fastmem access whose word is at host `pc`.
    /// And the guest physical address of the block the access was
    /// translated in.
    pub fn fm_slow_site(&self, pc: u64) -> Option<(u64, u64)> {
        self.fm_sites.get(&pc).copied()
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Profiling aid (`CRATE_JIT_DUMP=path`): writes the used part of the
    /// region to `path.cpuN`, after a header line with its executable address,
    /// and the live blocks to `path.cpuN.blocks`.
    pub fn dump_to(&self, path: &str) {
        let len = self.capacity;
        // SAFETY: the region is mapped readable for its whole length.
        let bytes = unsafe { std::slice::from_raw_parts(self.region.exec_base(), len) };
        let mut out = format!("{:#x} {}\n", self.region.exec_base() as u64, len).into_bytes();
        out.extend_from_slice(bytes);
        let _ = std::fs::write(path, out);
        // And the live blocks: entry offset, guest physical address, mode.
        let mut map: Vec<_> = self
            .blocks
            .iter()
            .map(|(k, &o)| (o, k.pa, k.mode))
            .collect();
        map.sort_unstable();
        let map: String = map
            .iter()
            .map(|(o, pa, m)| format!("{o:#x} {pa:#x} {m}\n"))
            .collect();
        let _ = std::fs::write(format!("{path}.blocks"), map);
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
            guard_slots: None,
            fastmem: false,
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
    fn fastmem_blocks_are_told_apart_from_software_tlb_blocks_by_their_code() {
        let region = JitRegion::new_dual(1 << 20).unwrap();
        let mut cache = CodeCache::with_region(region, 0x1000, true);
        let ctx = |fastmem| Ctx {
            el: 0,
            fast: true,
            debug: false,
            stubs: *cache.stubs(),
            mpidr: 0,
            guard_slots: None,
            fastmem,
        };
        // ldr x0, [x1] ; ldr x2, [x3, #8] ; b +8 (a chain within the page) ;
        // (skipped) ; br x4
        let words = [
            0xf940_0020,
            0xf940_0462,
            0x1400_0002,
            0xd503_201f,
            0xd61f_0080,
        ];
        let (c0, c1) = (ctx(false), ctx(true));
        let tlb = cache.translate(
            BlockKey {
                pa: 0x4000_0000,
                mode: 0,
            },
            0x1000,
            &words,
            c0,
        );
        let fm = cache.translate(
            BlockKey {
                pa: 0x4000_0000,
                mode: 8,
            },
            0x1000,
            &words,
            c1,
        );
        let tlb2 = cache.translate(
            BlockKey {
                pa: 0x4000_0010,
                mode: 0,
            },
            0x1010,
            &words[4..],
            c0,
        );
        assert!(!cache.is_fm_code(tlb) && !cache.is_fm_code(tlb + 8));
        assert!(cache.is_fm_code(fm) && cache.is_fm_code(fm + 8));
        assert!(!cache.is_fm_code(tlb2));
        // Its slow paths (cold code) too.
        let slow = cache
            .fm_slow_site(cache.fm_sites.keys().copied().min().unwrap())
            .unwrap()
            .0;
        assert!(cache.is_fm_code(slow));
        cache.reset();
        assert!(!cache.is_fm_code(fm));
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
            guard_slots: None,
            fastmem: false,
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

    #[test]
    fn an_el0_block_goes_on_to_a_call_another_has() {
        if !translate::call_once() {
            return;
        }
        let region = JitRegion::new_dual(1 << 20).unwrap();
        let mut cache = CodeCache::with_region(region, 0x1000, true);
        let ctx = Ctx {
            el: 0,
            ..el1_ctx(&cache, 0)
        };
        // 0: add ; 4: add ; 8: bl +0x100 ; c: bl +0x100 ; 10: add ; 14: ret
        let words = [
            0x9100_0400,
            0x9100_0400,
            0x9400_0040,
            0x9400_0040,
            0x9100_0800,
            0xd65f_03c0,
        ];
        let base = 0x4000_0000u64;
        let k = |off: u64, mode| BlockKey {
            pa: base + off,
            mode,
        };
        let go = |c: &mut CodeCache, off: u64, mode| {
            c.translate(k(off, mode), base + off, &words[off as usize / 4..], ctx)
        };
        go(&mut cache, 4, 0);
        // Its start, both calls and the return points (the first call's is
        // the second call).
        let at = |c: &CodeCache, off| c.lookup(&k(off, 0));
        let (call, ret1, ret2) = (at(&cache, 8), at(&cache, 0xc), at(&cache, 0x10));
        assert!(call.is_some() && ret1.is_some() && ret2.is_some());
        assert_eq!(cache.block_count(), 4);
        // A block from further up stops at the call; what it has of the
        // others' stays as it was.
        let n = cache.call_limit(k(0, 0), &words);
        assert_eq!(n, 2);
        go(&mut cache, 0, 0);
        assert_eq!(
            (at(&cache, 8), at(&cache, 0xc), at(&cache, 0x10)),
            (call, ret1, ret2)
        );
        assert_eq!(cache.block_count(), 5);
        // Another kind of block shares nothing with it, nor does EL1's.
        assert_eq!(cache.call_limit(k(0, 8), &words), MAX_BLOCK);
        assert_eq!(cache.call_limit(k(0, 1), &words), MAX_BLOCK);
        // Only the second call translated: the first is not cut off from its
        // return point, which moves to the new block.
        cache.reset();
        go(&mut cache, 0xc, 0);
        let old = at(&cache, 0xc);
        assert_eq!(cache.call_limit(k(4, 0), &words[1..]), MAX_BLOCK);
        go(&mut cache, 4, 0);
        assert_ne!(at(&cache, 0xc), old);
    }

    #[test]
    fn a_template_longer_than_asked_for_stays_for_others() {
        let templates = Templates::new(3);
        let mut caches: Vec<CodeCache> = (0..2)
            .map(|_| {
                let region = JitRegion::new_dual(1 << 20).unwrap();
                let mut c = CodeCache::with_region(region, 0x1000, true);
                c.share(templates.clone());
                c
            })
            .collect();
        let words = [0x9100_0400, 0x9400_0040, 0x9100_0800, 0xd65f_03c0];
        let key = BlockKey {
            pa: 0x4000_0000,
            mode: 0,
        };
        let ctx = Ctx {
            el: 0,
            ..el1_ctx(&caches[0], 0)
        };
        caches[0].translate(key, key.pa, &words, ctx);
        let (tkey, layout) = (Templates::key(key, key.pa, true), caches[1].layout());
        assert!(templates.take(tkey, &words, 1, &layout).is_none());
        assert!(templates.take(tkey, &words, 4, &layout).is_some());
    }

    fn el1_ctx(cache: &CodeCache, mpidr: u64) -> Ctx {
        Ctx {
            el: 1,
            fast: true,
            debug: false,
            stubs: *cache.stubs(),
            mpidr,
            guard_slots: None,
            fastmem: false,
        }
    }

    fn tr(c: &mut CodeCache, key: BlockKey, pc: u64, words: &[u32], mpidr: u64) -> u64 {
        let ctx = el1_ctx(c, mpidr);
        c.translate(key, pc, words, ctx)
    }

    /// The code section of the block at `entry`, `n` words of it.
    /// Addresses in the region (64-bit literals, 8-byte aligned) are made
    /// offsets from its start, so code in two regions compares.
    fn code(cache: &CodeCache, entry: u64, n: usize) -> Vec<u32> {
        // SAFETY: inside the region, below the cursor.
        let mut words = unsafe { std::slice::from_raw_parts(entry as *const u32, n).to_vec() };
        let base = cache.region.exec_base() as u64;
        let first = ((entry & 7) / 4) as usize;
        for i in (first..n.saturating_sub(1)).step_by(2) {
            let v = words[i] as u64 | (words[i + 1] as u64) << 32;
            if (base..base + cache.capacity as u64).contains(&v) {
                let off = v - base;
                words[i] = off as u32;
                words[i + 1] = (off >> 32) as u32 | 0xadd0_0000;
            }
        }
        words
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
    fn a_kept_block_is_placed_in_a_later_run_as_its_translation_would_be() {
        let path = std::env::temp_dir().join(format!("crate-pcache-cache-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let key = [5u8; 32];
        let new_cache =
            || CodeCache::with_region(JitRegion::new_dual(1 << 20).unwrap(), 0x1000, true);
        let k = |pa| BlockKey { pa, mode: 1 };
        let pc = 0xffff_8000_0000_1040;
        // An unrelated block first, so the next is placed elsewhere.
        let other = [0x9100_0400u32, 0x9100_0400, 0xd65f_03c0];
        {
            let store = PCache::open(&path, Some(&key)).unwrap();
            let mut first = new_cache();
            first.persist(store.clone());
            tr(&mut first, k(0x4000_1040), pc, &CODE, 0);
            assert_eq!(store.made.load(Ordering::Relaxed), 1);
            store.save().unwrap();
        }
        let store = PCache::open(&path, Some(&key)).unwrap();
        assert_eq!(
            store.loaded.load(Ordering::Relaxed),
            1,
            "{:?}",
            store.refused.lock().unwrap()
        );
        let mut later = new_cache();
        later.persist(store.clone());
        let mut alone = new_cache();
        for c in [&mut later, &mut alone] {
            tr(c, k(0x5000_0000), 0x1_0000, &other, 0);
        }
        // Another physical page, another virtual address, the same offset.
        let at = tr(&mut later, k(0x7000_2040), 0x40_0000_3040, &CODE, 0);
        assert_eq!(store.hits.load(Ordering::Relaxed), 1);
        let mine = tr(&mut alone, k(0x7000_2040), pc, &CODE, 0);
        assert_eq!(
            at - later.exec(0),
            mine - alone.exec(0),
            "laid out the same"
        );
        assert_eq!(later.cursor, alone.cursor);
        assert_eq!(later.cold, alone.cold);
        assert_eq!(code(&later, at, 64), code(&alone, mine, 64));
        // Its further entry (the call's return point) came with it.
        assert!(later.lookup(&k(0x7000_204c)).is_some());
        // Other words: translated.
        let mut changed = CODE;
        changed[3] = 0x9100_0c00;
        tr(&mut later, k(0x7000_3040), pc, &changed, 0);
        assert_eq!(store.hits.load(Ordering::Relaxed), 1);
        assert_eq!(store.made.load(Ordering::Relaxed), 2);
        // Single-step blocks are neither taken nor kept.
        let ctx = Ctx {
            debug: true,
            ..el1_ctx(&later, 0)
        };
        later.translate(
            BlockKey {
                pa: 0x7000_4040,
                mode: 5,
            },
            pc,
            &CODE,
            ctx,
        );
        assert_eq!(store.made.load(Ordering::Relaxed), 2);
        let _ = std::fs::remove_file(&path);
    }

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
    fn a_copy_placed_elsewhere_is_the_code_translated_there() {
        let (_templates, mut caches) = sharing(2);
        let mut alone = CodeCache::with_region(JitRegion::new_dual(1 << 20).unwrap(), 0x1000, true);
        // CPU 1 (and the lone cache) first translate other code, with slow
        // paths of its own, so the block lands at other offsets in both its
        // code and its cold code than on CPU 0.
        // ldr x3, [x4] ; str x3, [x5, #8] ; ldp x6, x7, [x8] ; add x0, x0, #9 ; br x1
        let filler = [
            0xf940_0083,
            0xf900_04a3,
            0xa940_1d06,
            0x9100_2400,
            0xd61f_0020,
        ];
        let other = BlockKey {
            pa: 0x4000_8000,
            mode: 1,
        };
        tr(&mut caches[1], other, 0x8000, &filler, 1);
        tr(&mut alone, other, 0x8000, &filler, 1);
        let key = BlockKey {
            pa: 0x4000_1000,
            mode: 1,
        };
        let pc = 0xffff_8000_0000_1000;
        let first = tr(&mut caches[0], key, pc, &CODE, 0);
        let second = tr(&mut caches[1], key, pc, &CODE, 1);
        assert_eq!(caches[1].shared_hits, 1);
        let own = tr(&mut alone, key, pc, &CODE, 1);
        let base = |c: &CodeCache| c.region.exec_base() as u64;
        assert_ne!(first - base(&caches[0]), second - base(&caches[1]));
        assert_ne!(caches[0].cold, caches[1].cold);
        assert_eq!(second - base(&caches[1]), own - base(&alone));
        assert_eq!(caches[1].cold, alone.cold);
        // The code, and the cold code, word for word.
        let n = (alone.cursor - (own - base(&alone)) as usize) / 4;
        assert_eq!(code(&caches[1], second, n), code(&alone, own, n));
        let cold_n = (alone.segment - alone.cold) / 4;
        assert_eq!(
            code(&caches[1], base(&caches[1]) + caches[1].cold as u64, cold_n),
            code(&alone, base(&alone) + alone.cold as u64, cold_n)
        );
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

    #[test]
    fn the_newest_templates_outlive_the_budget() {
        // Room for about four of these templates in each generation.
        let templates = Templates::with_budget(2, 8 * 1024);
        let mut make = CodeCache::with_region(JitRegion::new_dual(1 << 20).unwrap(), 0x1000, true);
        make.share(templates.clone());
        let key = |i: u64| BlockKey {
            pa: 0x4000_0000 + (i << 12),
            mode: 1,
        };
        for i in 0..40 {
            tr(&mut make, key(i), i << 12, &CODE, 0);
        }
        let (now, peak) = templates.bytes();
        assert!(now <= 8 * 1024 && peak <= 8 * 1024, "{now} {peak}");
        assert!(templates.cleared.load(Ordering::Relaxed) > 0);
        let mut take = CodeCache::with_region(JitRegion::new_dual(1 << 20).unwrap(), 0x1000, true);
        take.share(templates.clone());
        // The oldest went, the newest are there.
        tr(&mut take, key(0), 0, &CODE, 1);
        assert_eq!(take.shared_hits, 0);
        tr(&mut take, key(39), 39 << 12, &CODE, 1);
        tr(&mut take, key(38), 38 << 12, &CODE, 1);
        assert_eq!(take.shared_hits, 2);
    }

    fn shared_pair(bytes: usize) -> (Arc<SharedCode>, Vec<CodeCache>) {
        let code = SharedCode::new(JitRegion::new_dual(bytes).unwrap(), 0x1000, true, None);
        let caches = (0..2)
            .map(|_| {
                let mut c =
                    CodeCache::with_region(JitRegion::new_dual(1 << 20).unwrap(), 0x1000, true);
                c.share_code(code.clone());
                c
            })
            .collect();
        (code, caches)
    }

    fn in_region(c: &CodeCache, e: u64) -> bool {
        let base = c.region.exec_base() as u64;
        (base..base + c.capacity as u64).contains(&e)
    }

    #[test]
    fn kept_kernel_code_is_given_its_own_guard_slots() {
        let path = std::env::temp_dir().join(format!("crate-pcache-slots-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let secret = [6u8; 32];
        let k = |pa| BlockKey { pa, mode: 1 };
        let pc = 0xffff_8000_0000_1000;
        // b +0x1000 (a guarded chain to the next page), and add; b +0x1000.
        let far = [0x1400_0400u32];
        let two = [0x9100_0400u32, 0x1400_0400];
        {
            let store = PCache::open(&path, Some(&secret)).unwrap();
            let (code, mut caches) = shared_pair(1 << 20);
            code.persist(store.clone());
            tr(&mut caches[0], k(0x4000_1000), pc, &far, 0);
            assert_eq!(code.slots.load(Ordering::Relaxed), 1);
            assert_eq!(store.made.load(Ordering::Relaxed), 1);
            // A CPU's own (EL0) block is kept beside the shared ones,
            // though its stubs are laid out otherwise.
            caches[0].persist(store.clone());
            let el0 = Ctx {
                el: 0,
                ..el1_ctx(&caches[0], 0)
            };
            caches[0].translate(
                BlockKey {
                    pa: 0x4400_0000,
                    mode: 0,
                },
                0x40_0000,
                &CODE,
                el0,
            );
            assert_eq!(store.made.load(Ordering::Relaxed), 2);
            store.save().unwrap();
        }
        let store = PCache::open(&path, Some(&secret)).unwrap();
        assert_eq!(
            store.loaded.load(Ordering::Relaxed),
            2,
            "{:?}",
            store.refused.lock().unwrap()
        );
        let (code, mut caches) = shared_pair(1 << 20);
        code.persist(store.clone());
        let (fresh, mut fcaches) = shared_pair(1 << 20);
        // Slot 0 taken first, so the kept block's chain goes to slot 1.
        for c in [&mut caches[0], &mut fcaches[0]] {
            tr(c, k(0x5000_2000), 0x3000, &two, 0);
        }
        let a = tr(&mut caches[0], k(0x6000_3000), pc + 0x2000, &far, 0);
        let b = tr(&mut fcaches[0], k(0x6000_3000), pc, &far, 0);
        assert_eq!(store.hits.load(Ordering::Relaxed), 1);
        assert!(code.contains(a) && fresh.contains(b));
        assert_eq!(code.slots.load(Ordering::Relaxed), 2);
        let (x, y) = (code.inner.lock().unwrap(), fresh.inner.lock().unwrap());
        let (cx, cy) = (&x.cache, &y.cache);
        assert_eq!((cx.cursor, cx.cold), (cy.cursor, cy.cold));
        let words = |c: &CodeCache, at: usize, n: usize| super::tests::code(c, c.exec(at), n / 4);
        assert_eq!(words(cx, 0, cx.cursor), words(cy, 0, cy.cursor));
        let end = cx.segment;
        assert_eq!(
            words(cx, cx.cold, end - cx.cold),
            words(cy, cy.cold, end - cy.cold)
        );
        drop((x, y));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn kernel_code_is_translated_once_for_every_cpu() {
        let (code, mut caches) = shared_pair(1 << 20);
        let key = BlockKey {
            pa: 0x4000_1000,
            mode: 1,
        };
        let pc = 0xffff_8000_0000_1000;
        let a = tr(&mut caches[0], key, pc, &CODE, 0);
        let b = tr(&mut caches[1], key, pc, &CODE, 1);
        assert_eq!(a, b, "the same block");
        assert!(code.contains(a) && !in_region(&caches[0], a));
        assert_eq!(code.made.load(Ordering::Relaxed), 1);
        assert_eq!(caches[1].lookup(&key), Some(a));
        // The call's return point is a shared entry too.
        let after = BlockKey {
            pa: 0x4000_100c,
            mode: 1,
        };
        assert_eq!(code.usage().1, 2);
        let r = tr(&mut caches[1], after, pc + 12, &CODE[3..], 1);
        assert!(r > a && code.contains(r));
        assert_eq!(
            code.made.load(Ordering::Relaxed),
            1,
            "found, not translated"
        );
        // EL0 code and debug blocks are each CPU's own.
        let user = BlockKey {
            pa: 0x4000_1000,
            mode: 0,
        };
        let ctx0 = Ctx {
            el: 0,
            ..el1_ctx(&caches[0], 0)
        };
        let u = caches[0].translate(user, 0x1000, &CODE, ctx0);
        assert!(in_region(&caches[0], u));
        let debug = BlockKey {
            pa: 0x4000_1000,
            mode: 1 | 4,
        };
        let ctxd = Ctx {
            debug: true,
            ..el1_ctx(&caches[0], 0)
        };
        let d = caches[0].translate(debug, pc, &CODE, ctxd);
        assert!(in_region(&caches[0], d));
    }

    #[test]
    fn code_reading_mpidr_stays_with_its_cpu() {
        let (code, mut caches) = shared_pair(1 << 20);
        // mrs x0, mpidr_el1 ; ret
        let words = [0xd538_00a0, 0xd65f_03c0];
        let key = BlockKey {
            pa: 0x4000_3000,
            mode: 1,
        };
        let a = tr(&mut caches[0], key, 0x1000, &words, 0);
        let b = tr(&mut caches[1], key, 0x1000, &words, 1);
        assert!(in_region(&caches[0], a) && in_region(&caches[1], b));
        assert_eq!(code.made.load(Ordering::Relaxed), 0);
        assert_eq!(code.refused.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn a_dropped_page_is_translated_afresh_into_new_space() {
        let (code, mut caches) = shared_pair(1 << 20);
        let key = BlockKey {
            pa: 0x4000_2000,
            mode: 1,
        };
        let a = tr(&mut caches[0], key, 0x2000, &CODE, 0);
        assert_eq!(tr(&mut caches[1], key, 0x2000, &CODE, 1), a);
        assert!(caches[1].has_code(key.pa));
        // CPU 0 issues the invalidation: the shared block goes, and so do
        // both CPUs' views of it as each applies it.
        code.invalidate_page(key.pa);
        assert!(caches[0].invalidate_page(key.pa));
        let mut new = CODE;
        new[0] = 0x9100_0c00;
        let b = tr(&mut caches[0], key, 0x2000, &new, 0);
        assert!(b > a, "never over the old block, which CPU 1 may still run");
        assert_eq!(caches[1].lookup(&key), Some(a), "until CPU 1 applies it");
        assert!(caches[1].invalidate_page(key.pa));
        assert_eq!(caches[1].lookup(&key), None);
        assert_eq!(tr(&mut caches[1], key, 0x2000, &new, 1), b);
    }

    #[test]
    fn words_read_before_a_drop_are_not_shared() {
        let (code, mut caches) = shared_pair(1 << 20);
        let key = BlockKey {
            pa: 0x4000_7000,
            mode: 1,
        };
        // CPU 1 reads the old words; CPU 0 rewrites them and drops the
        // page's code before CPU 1 translates what it read.
        caches[1].reading_code(key.pa);
        code.invalidate_page(key.pa);
        let old = tr(&mut caches[1], key, 0x7000, &CODE, 1);
        assert!(
            in_region(&caches[1], old),
            "CPU 1's own, dropped when it applies the drop"
        );
        assert_eq!(code.stale.load(Ordering::Relaxed), 1);
        let mut new = CODE;
        new[0] = 0x9100_0c00;
        caches[0].reading_code(key.pa);
        let e = tr(&mut caches[0], key, 0x7000, &new, 0);
        assert!(code.contains(e));
    }

    #[test]
    fn a_full_shared_region_is_reused_once_every_cpu_forgot_it() {
        let (code, mut caches) = shared_pair(64 << 10);
        for c in caches.iter_mut() {
            assert_eq!(c.entering(), Ok(Some(c.guard_table.as_ptr() as u64)));
        }
        let key = |i: u64| BlockKey {
            pa: 0x4000_0000 + (i << 12),
            mode: 1,
        };
        let mut private = None;
        let mut first = None;
        for i in 0..400u64 {
            let e = tr(&mut caches[0], key(i), i << 12, &CODE, 0);
            if first.is_none() {
                first = Some(e);
                assert_eq!(tr(&mut caches[1], key(0), 0, &CODE, 1), e);
            }
            if in_region(&caches[0], e) {
                // The one that did not fit: CPU 0's own.
                private = Some(i);
                break;
            }
        }
        let full_at = private.expect("the region filled");
        assert_eq!(code.epoch(), 1, "every CPU is asked to forget it");
        assert_eq!(code.usage().1, 0, "nothing new leads into it");
        assert_eq!(
            caches[1].lookup(&key(0)),
            Some(first.unwrap()),
            "until CPU 1 enters"
        );
        // A chain recorded while the old code ran is not patched.
        let before = code.chains.load(Ordering::Relaxed);
        caches[1].chain(first.unwrap() + 4, 0, first.unwrap());
        assert_eq!(code.chains.load(Ordering::Relaxed), before);
        // No CPU is in guest code (no machine): the next block reuses the
        // space from its start.
        let e = tr(
            &mut caches[1],
            key(full_at + 1),
            (full_at + 1) << 12,
            &CODE,
            1,
        );
        assert_eq!(code.reclaimed.load(Ordering::Relaxed), 1);
        assert_eq!(e, first.unwrap(), "the space is reused");
        assert_eq!(
            caches[1].entering(),
            Err(Emptied),
            "CPU 1 must find its blocks again"
        );
        assert_eq!(caches[1].lookup(&key(0)), None);
        assert!(caches[1].entering().is_ok());
        assert_eq!(caches[0].entering(), Err(Emptied));
        assert_eq!(
            tr(
                &mut caches[0],
                key(full_at + 1),
                (full_at + 1) << 12,
                &CODE,
                0
            ),
            e
        );
        // Filled again at once: the kernel's code does not fit, so the
        // blocks stay (no new epoch) and new ones are each CPU's own.
        let mut i = full_at + 2;
        while code.contains(tr(&mut caches[0], key(i), i << 12, &CODE, 0)) {
            i += 1;
        }
        assert_eq!(code.epoch(), 1);
        let again = tr(
            &mut caches[1],
            key(full_at + 1),
            (full_at + 1) << 12,
            &CODE,
            1,
        );
        assert_eq!(again, e, "still shared");
        let own = tr(&mut caches[1], key(i + 1), (i + 1) << 12, &CODE, 1);
        assert!(in_region(&caches[1], own));
        assert_eq!(code.reclaimed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_guarded_chain_in_shared_code_keeps_each_cpus_key_apart() {
        let (code, mut caches) = shared_pair(1 << 20);
        // b +0x1000 (to the next page) ; and there, add x0, x0, #1 ; br x1
        let from = BlockKey {
            pa: 0x4000_4000,
            mode: 1,
        };
        let to = BlockKey {
            pa: 0x4000_5000,
            mode: 1,
        };
        let a = tr(&mut caches[0], from, 0x4000, &[0x1400_0400], 0);
        let t = tr(&mut caches[0], to, 0x5000, &[0x9100_0400, 0xd61f_0020], 0);
        // The block's literal: its slot (the first, 0), then its branch.
        // In the cold code, at the end of the segment.
        let cold = {
            let inner = code.inner.lock().unwrap();
            inner.cache.exec(inner.cache.cold)
        };
        let n = ((code.base + SEGMENT as u64 - cold) / 8) as usize;
        // SAFETY: inside the region, written.
        let words = unsafe { std::slice::from_raw_parts(cold as *const u64, n) };
        let i = (0..n - 1)
            .find(|&i| words[i] == 0 && (a..a + 512).contains(&words[i + 1]))
            .expect("the guard's literal");
        let literal = cold + 8 * i as u64;
        let site = words[i + 1];
        for c in caches.iter_mut() {
            let _ = c.entering();
            assert!(c.guard_table.len() >= 1);
        }
        let k0 = 0x5000 ^ (3 << 48);
        caches[0].chain_guarded(literal, 0, t, k0);
        assert_eq!(caches[0].guard_table[0], k0);
        assert_eq!(
            caches[1].guard_table[0],
            translate::NEVER_KEY,
            "CPU 1's key is its own"
        );
        let word = unsafe { (site as *const u32).read() };
        assert_eq!(
            word,
            b(t as i64 - site as i64),
            "the branch goes to the target"
        );
        // Another target is refused: the branch is patched once.
        let other = tr(
            &mut caches[1],
            BlockKey {
                pa: 0x4000_6000,
                mode: 1,
            },
            0x6000,
            &CODE,
            1,
        );
        caches[1].chain_guarded(literal, 0, other, 0x6000);
        assert_eq!(caches[1].guard_table[0], translate::NEVER_KEY);
        assert_eq!(unsafe { (site as *const u32).read() }, word);
        // CPU 1 takes the same target with its own key.
        caches[1].chain_guarded(literal, 0, t, 0x5000);
        assert_eq!(caches[1].guard_table[0], 0x5000);
        // Dropping the target's page fails each CPU's guard as it applies it.
        code.invalidate_page(to.pa);
        caches[0].invalidate_page(to.pa);
        assert_eq!(caches[0].guard_table[0], translate::NEVER_KEY);
        assert_eq!(caches[1].guard_table[0], 0x5000);
        caches[1].invalidate_page(to.pa);
        assert_eq!(caches[1].guard_table[0], translate::NEVER_KEY);
        // And the jump-cache generation wrapping forgets every key.
        caches[1].chain_guarded(literal, 0, t, 0x5000);
        caches[1].forget_chains();
        assert_eq!(caches[1].guard_table[0], translate::NEVER_KEY);
    }
}
