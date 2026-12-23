// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Translations kept from one run of a machine to the next, and found again
//! by what they were translated from.
//!
//! A block's translation depends on nothing but its context (exception
//! level, fast paths), the offset of its PC in its page, the guest words it
//! was decoded from and the translator itself (`translate::translate` takes
//! no physical address, and the code computes every guest virtual address
//! from the run-time page: the code cache already runs one translation at
//! every address its physical page is mapped at). Where a copy is placed
//! changes only the words `Asm::relocs` lists, as for `cache::Templates`.
//!
//! So a block is kept here, with its relocations, under a hash of (mode, PC
//! offset, the words from the PC to the end of its page that the hash
//! covers), and taken in place of a translation only if
//! - the file was made by this translator (a hash of its sources), with the
//!   same `CRATE_JIT_*` settings and the same stub layout, and
//! - the guest words now at the PC are, word for word, those it was
//!   translated from.
//!
//! Translating means "decode the current guest words"; a kept block is used
//! only when those words are unchanged, so using it gives what translating
//! would. Nothing here needs invalidating: stale entries fail the compare.
//!
//! The file is untrusted input. It is authenticated with HMAC-SHA-256 under
//! a key the app holds (or one kept in a file beside it); then every length,
//! offset and relocation of an entry is checked before it is used, and a
//! relocation that would not fit is refused (the block is translated
//! instead). On any doubt the whole file, or the entry, is ignored.
//!
//! Blocks translated during the run are kept in memory in the same form, so
//! the same code met again in another physical page (a library read in
//! again, a copied binary) is placed instead of translated within the run
//! too. The file is checkpointed in the background and saved at stop: entries used or made in
//! this run, and older ones until they have gone unused for `MAX_AGE` runs,
//! up to a budget (`CRATE_JIT_PCACHE_MB`, 64 MiB by default).
//!
//! Switches: `CRATE_JIT_PCACHE=0` turns it off whatever the configuration
//! says; `CRATE_JIT_PCACHE_PATH` gives a file when the embedder gives none;
//! `CRATE_JIT_PCACHE_VERIFY=1` translates every block taken from here again
//! and panics if the words differ (testing). `CRATE_JIT_PCACHE_CHECKPOINT`
//! sets seconds to the first checkpoint after loading (15; 0 disables).
//! Later checks run at six times the interval after at least 4 MiB growth.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use crate::asm::{Fixup, Reloc, RelocTo, add_imm, ldr_imm};

/// The mode bit of blocks for the code every CPU runs (`cache::SharedCode`),
/// whose guarded chains name guard slots.
pub const SHARED: u32 = 1 << 9;
use crate::cache::FastHasher;
use crate::sha256;

const MAGIC: [u32; 2] = [u32::from_le_bytes(*b"CRAT"), u32::from_le_bytes(*b"EPC1")];
const VERSION: u32 = 5;
/// Words before the index: magic, version, count, fingerprint (8), the
/// layouts of private and shared code (2 x 2 x LAYOUT_LEN), data words, reserved.
const HEADER: usize = 12 + 4 * LAYOUT_LEN + 2;
/// Words of an entry before its code.
const ENTRY_HEADER: usize = 20;
/// Runs an entry may go unused before it is dropped.
const MAX_AGE: u32 = 8;
/// The default budget for the file.
const DEFAULT_BUDGET: usize = 64 << 20;
/// The most room a block takes (code + cold, bytes): a segment's half.
const MAX_ROOM: usize = 512 << 10;
/// Guest words of the block the hash covers, at most.
const HASHED: usize = 8;

/// The stub layout a cache has (`CodeCache::layout`).
pub const LAYOUT_LEN: usize = 22;
pub type Layout = [u64; LAYOUT_LEN];

/// The store: entries from the file, and those made in this run.
pub struct PCache {
    path: PathBuf,
    key: Vec<u8>,
    budget: usize,
    fingerprint: [u8; 32],
    /// Set once the file is read and checked (`open_in_background`).
    file: std::sync::OnceLock<Option<FileStore>>,
    worker: Mutex<Option<(mpsc::Sender<()>, std::thread::JoinHandle<()>)>>,
    new: Mutex<NewStore>,
    /// The layout of the caches recording (the first one's).
    layout: Mutex<[Option<Layout>; 2]>,
    pub verify: bool,
    pub loaded: AtomicU64,
    /// Blocks placed from the file, and from this run's entries.
    pub hits: AtomicU64,
    pub new_hits: AtomicU64,
    /// Lookups that found nothing, found entries for other words (stale),
    /// or found a malformed entry or one that did not fit where it went.
    pub misses: AtomicU64,
    pub stale: AtomicU64,
    pub bad: AtomicU64,
    /// Entries made.
    pub made: AtomicU64,
    /// Why the file was not used, if it was not.
    pub refused: Mutex<Option<String>>,
}

struct FileStore {
    /// The whole file; the entries are `data`.
    words: Vec<u32>,
    data: std::ops::Range<usize>,
    /// (hash, offset in `data`, words), sorted by hash.
    index: Vec<(u64, u32, u32)>,
    /// Where the hashes with each value of their top `bits` bits start in
    /// `index` (one more at the end).
    starts: Vec<u32>,
    bits: u32,
    used: Vec<AtomicU8>,
    /// Of private and shared code (`kind`); zero: none kept.
    layout: [Layout; 2],
}

#[derive(Default)]
struct NewStore {
    /// The entries' words, in chunks of `CHUNK` (one allocation per chunk,
    /// not per block), and each entry's (hash, chunk, offset, length).
    chunks: Vec<Arc<Vec<u32>>>,
    entries: Vec<(u64, u32, u32, u32)>,
    by_hash: crate::cache::FastMap<u64, Vec<u32>>,
    bytes: usize,
}

/// An entry's words: in the file, or made in this run.
pub enum Blob<'a> {
    File(&'a [u32]),
    New(Vec<u32>),
}

impl Blob<'_> {
    pub fn words(&self) -> &[u32] {
        match self {
            Blob::File(w) => w,
            Blob::New(w) => w,
        }
    }
}

/// A kept block, checked (`Entry::parse`).
pub struct Entry<'a> {
    pub mode: u32,
    /// The guest PC it was translated at.
    pub pc: u64,
    pub code: &'a [u32],
    pub cold: &'a [u32],
    pub guest: &'a [u32],
    relocs: &'a [u32],
    entries: &'a [u32],
    /// Per guard slot: where its ADD, LDR and literal are (`slot_place`).
    slots: &'a [u32],
    /// Fastmem accesses (`fastmem`): per word that may fault in a window,
    /// where it is and where its slow path is (cold bit 31, byte offset).
    fm: &'a [u32],
    pub code_at: u64,
    pub cold_at: u64,
    pub base: u64,
    pub room: (usize, usize),
    avail: u32,
}

/// What a translation leaves here.
pub struct Made<'a> {
    pub mode: u32,
    pub pc: u64,
    /// The guest words from the PC to the end of the page (or the block
    /// limit), of which the block was translated from the first `guest_len`.
    pub words: &'a [u32],
    pub guest_len: usize,
    pub code: &'a [u32],
    pub cold: &'a [u32],
    pub relocs: &'a [Reloc],
    pub entries: &'a [(u64, usize)],
    /// For each guard slot, where its ADD, LDR and literal value are
    /// (`translate::Block::slot_places`).
    pub slots: &'a [[(bool, u32); 3]],
    /// Fastmem fault sites: (word in cold, its offset, slow path in cold,
    /// its offset), offsets in their sections.
    pub fm: &'a [(bool, u32, bool, u32)],
    pub code_at: u64,
    pub cold_at: u64,
    pub base: u64,
    pub room: (usize, usize),
    pub layout: Layout,
}

/// Words in a chunk of new entries.
const CHUNK: usize = 1 << 18;

impl NewStore {
    fn entry(&self, i: usize) -> &[u32] {
        let (_, c, off, len) = self.entries[i];
        &self.chunks[c as usize][off as usize..(off + len) as usize]
    }
}

fn u64_at(w: &[u32], i: usize) -> u64 {
    w[i] as u64 | (w[i + 1] as u64) << 32
}

fn push_u64(v: &mut Vec<u32>, x: u64) {
    v.push(x as u32);
    v.push((x >> 32) as u32);
}

/// The hash an entry is kept under: its mode, PC offset, how many words
/// there are to the end of its page, and the first of them.
pub fn key_hash(mode: u32, pc: u64, words: &[u32]) -> u64 {
    use std::hash::Hasher;
    let mut h = FastHasher::default();
    h.write_u64(mode as u64);
    h.write_u64(pc & 0xfff);
    h.write_u64(words.len() as u64);
    for &w in &words[..words.len().min(HASHED)] {
        h.write_u32(w);
    }
    h.finish()
}

impl<'a> Entry<'a> {
    /// The entry in `w`, if it is well formed: every part within it, every
    /// relocation and further entry inside its section, every target where
    /// its kind says.
    pub fn parse(w: &'a [u32]) -> Option<Entry<'a>> {
        Self::parse_parts(w).filter(|e| e.check())
    }

    /// `parse` but for the relocations and further entries, which are
    /// only checked to lie within the entry: enough to compare its words.
    fn parse_parts(w: &'a [u32]) -> Option<Entry<'a>> {
        if w.len() < ENTRY_HEADER {
            return None;
        }
        let n = |i: usize| w[i] as usize;
        let (code_len, cold_len, guest_len, nrelocs, nentries) = (n(3), n(4), n(5), n(6), n(7));
        let nslots = n(18);
        let nfm = n(19);
        let room = (n(8), n(9));
        let avail = w[16];
        let total = ENTRY_HEADER
            .checked_add(code_len)?
            .checked_add(cold_len)?
            .checked_add(guest_len)?
            .checked_add(nrelocs.checked_mul(2)?)?
            .checked_add(nentries.checked_mul(2)?)?
            .checked_add(nslots.checked_mul(3)?)?
            .checked_add(nfm.checked_mul(2)?)?;
        if total != w.len()
            || (nslots != 0 && w[0] & SHARED == 0)
            || nslots > 1024
            || nfm > 1 << 16
            || code_len == 0
            || guest_len == 0
            || guest_len > avail as usize
            || avail > 1024
            || room.0 < code_len * 4
            || room.1 < cold_len * 4
            || room.0 + room.1 > MAX_ROOM
            || room.0 % 4 != 0
            || room.1 % 4 != 0
        {
            return None;
        }
        let mut at = ENTRY_HEADER;
        let mut take = |len: usize| {
            let s = &w[at..at + len];
            at += len;
            s
        };
        let e = Entry {
            mode: w[0],
            pc: u64_at(w, 1),
            code: take(code_len),
            cold: take(cold_len),
            guest: take(guest_len),
            relocs: take(nrelocs * 2),
            entries: take(nentries * 2),
            slots: take(nslots * 3),
            fm: take(nfm * 2),
            code_at: u64_at(w, 10),
            cold_at: u64_at(w, 12),
            base: u64_at(w, 14),
            room,
            avail,
        };
        Some(e)
    }

    fn check(&self) -> bool {
        let code_end = self.code_at.wrapping_add(self.room.0 as u64);
        let cold_end = self.cold_at.wrapping_add(self.room.1 as u64);
        let within = |to: RelocTo, a: u64| match to {
            RelocTo::Code => a >= self.code_at && a < code_end,
            RelocTo::Cold => a >= self.cold_at && a <= cold_end,
            RelocTo::Region => {
                a >= self.base && a < self.base.wrapping_add(crate::cache::MAX_REGION as u64)
            }
        };
        if code_end < self.code_at
            || cold_end < self.cold_at
            || self.code_at % 4 != 0
            || self.cold_at % 4 != 0
        {
            return false;
        }
        for r in self.relocs.chunks_exact(2) {
            let Some(r) = decode_reloc(r) else {
                return false;
            };
            let (words, site_at) = if r.cold {
                (self.cold, self.cold_at)
            } else {
                (self.code, self.code_at)
            };
            let i = r.at as usize / 4;
            let need = if r.address { 2 } else { 1 };
            if r.at % 4 != 0 || i + need > words.len() {
                return false;
            }
            if r.address {
                if !within(r.to, u64_at(words, i)) {
                    return false;
                }
            } else {
                let site = site_at.wrapping_add(r.at as u64);
                if !within(r.to, site.wrapping_add(r.kind.delta(words[i]) as u64)) {
                    return false;
                }
            }
        }
        let (add0, ldr0) = (add_imm(true, 15, 15, 0, true), ldr_imm(3, 15, 15, 0));
        for s in self.slots.chunks_exact(3) {
            let word = |p: u32, n: usize| -> Option<&[u32]> {
                let (cold, at) = (p >> 31 != 0, (p & !(1 << 31)) as usize);
                let words = if cold { self.cold } else { self.code };
                (at % 4 == 0 && at / 4 + n <= words.len()).then(|| &words[at / 4..at / 4 + n])
            };
            let (Some(add), Some(ldr), Some(_)) = (word(s[0], 1), word(s[1], 1), word(s[2], 2))
            else {
                return false;
            };
            if add[0] & !(0xfff << 10) != add0 || ldr[0] & !(0xfff << 10) != ldr0 {
                return false;
            }
        }
        // A fastmem site's word and slow path lie in the block's sections.
        let inside = |p: u32| {
            let (cold, at) = (p >> 31 != 0, (p & !(1 << 31)) as usize);
            let words = if cold { self.cold } else { self.code };
            at % 4 == 0 && at / 4 < words.len()
        };
        if !self.fm.iter().all(|&p| inside(p)) {
            return false;
        }
        for e in self.entries.chunks_exact(2) {
            if e[0] % 4 != 0
                || e[0] >= 0x1000
                || e[1] % 4 != 0
                || e[1] as usize / 4 >= self.code.len()
            {
                return false;
            }
        }
        true
    }

    /// The relocations (checked by `parse`).
    pub fn relocs(&self) -> impl Iterator<Item = Reloc> + '_ {
        self.relocs.chunks_exact(2).filter_map(decode_reloc)
    }

    /// The further entries: distance in guest bytes, offset in the code.
    pub fn entries(&self) -> impl Iterator<Item = (u64, usize)> + '_ {
        self.entries
            .chunks_exact(2)
            .map(|e| (e[0] as u64, e[1] as usize))
    }

    /// The fastmem fault sites (checked by `parse`): (word in cold, its
    /// offset, slow path in cold, its offset).
    pub fn fm_sites(&self) -> impl Iterator<Item = (bool, u32, bool, u32)> + '_ {
        let split = |p: u32| (p >> 31 != 0, p & !(1 << 31));
        self.fm.chunks_exact(2).map(move |f| {
            let ((a, b), (c, d)) = (split(f[0]), split(f[1]));
            (a, b, c, d)
        })
    }

    /// How many guard slots the block takes (code every CPU runs).
    pub fn guard_count(&self) -> u32 {
        (self.slots.len() / 3) as u32
    }

    /// The words of `code` and `cold` (copies of this entry's sections)
    /// that name its guard slots, given the slots from `first` on.
    pub fn give_slots(&self, first: u32, code: &mut [u32], cold: &mut [u32]) {
        for (i, s) in self.slots.chunks_exact(3).enumerate() {
            let slot = first + i as u32;
            let at = slot * 8;
            let mut set = |p: u32, f: &mut dyn FnMut(&mut [u32])| {
                let (c, off) = (p >> 31 != 0, (p & !(1 << 31)) as usize / 4);
                f(if c {
                    &mut cold[off..]
                } else {
                    &mut code[off..]
                });
            };
            set(s[0], &mut |w| w[0] = add_imm(true, 15, 15, at >> 12, true));
            set(s[1], &mut |w| w[0] = ldr_imm(3, 15, 15, at & 0xfff));
            set(s[2], &mut |w| {
                w[0] = slot;
                w[1] = 0;
            });
        }
    }

    /// Whether this is the block for `mode` at `pc` over `words` (from the
    /// PC to the end of its page).
    pub fn fits(&self, mode: u32, pc: u64, words: &[u32]) -> bool {
        self.mode == mode
            && self.pc & 0xfff == pc & 0xfff
            && self.avail as usize == words.len()
            && same_words(self.guest, &words[..self.guest.len()])
    }
}

/// Which layout an entry of `mode` was made for: 0 private, 1 shared code.
fn kind(mode: u32) -> usize {
    (mode & SHARED != 0) as usize
}

/// Whether two stub layouts are the same (a loop: the C library's `memcmp`
/// may go a byte at a time).
fn same_layout(a: &Layout, b: &Layout) -> bool {
    a.iter().zip(b).fold(0, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn same_words(a: &[u32], b: &[u32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn encode_reloc(r: &Reloc) -> [u32; 2] {
    [
        r.at,
        r.cold as u32 | (r.address as u32) << 1 | r.kind.number() << 2 | r.to.number() << 4,
    ]
}

fn decode_reloc(w: &[u32]) -> Option<Reloc> {
    let f = w[1];
    if f >> 6 != 0 {
        return None;
    }
    Some(Reloc {
        cold: f & 1 != 0,
        at: w[0],
        address: f & 2 != 0,
        kind: Fixup::from_number(f >> 2 & 3)?,
        to: RelocTo::from_number(f >> 4 & 3)?,
    })
}

/// Whether the persistent cache is turned off (`CRATE_JIT_PCACHE=0`).
pub fn disabled() -> bool {
    std::env::var_os("CRATE_JIT_PCACHE").is_some_and(|v| v == "0")
}

/// What the file must have been made by: this translator, with these
/// settings.
fn fingerprint() -> [u8; 32] {
    let mut h = sha256::Sha256::new();
    h.update(b"crate-jit pcache\0");
    h.update(env!("CRATE_JIT_SRC_HASH").as_bytes());
    h.update(env!("CARGO_PKG_VERSION").as_bytes());
    h.update(std::env::consts::ARCH.as_bytes());
    // Fastmem code tests addresses against the window size of its run.
    h.update(crate::fastmem::fingerprint().as_bytes());
    let mut vars: Vec<(String, String)> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.to_string_lossy().into_owned())))
        .filter(|(k, _)| {
            k.starts_with("CRATE_JIT_")
                && !k.starts_with("CRATE_JIT_PCACHE")
                && k != "CRATE_JIT_DUMP"
                && k != "CRATE_JIT_SHARE_VERIFY"
        })
        .collect();
    vars.sort();
    for (k, v) in vars {
        h.update(k.as_bytes());
        h.update(b"=");
        h.update(v.as_bytes());
        h.update(b"\0");
    }
    h.finish()
}

fn as_bytes(w: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding; the bytes of a u32 slice are initialized.
    unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), std::mem::size_of_val(w)) }
}

/// The key in `path.key`, made (random, readable by this user alone) if
/// there is none.
fn key_file(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut p = path.as_os_str().to_owned();
    p.push(".key");
    let p = PathBuf::from(p);
    if let Ok(k) = std::fs::read(&p) {
        if k.len() == 32 {
            return Ok(k);
        }
    }
    let mut k = vec![0u8; 32];
    {
        use std::io::Read;
        std::fs::File::open("/dev/urandom")?.read_exact(&mut k)?;
    }
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let tmp = PathBuf::from(format!("{}.{}", p.display(), std::process::id()));
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&tmp)?;
    f.write_all(&k)?;
    drop(f);
    std::fs::rename(&tmp, &p)?;
    Ok(k)
}

impl FileStore {
    fn entry(&self, off: u32, len: u32) -> &[u32] {
        let at = self.data.start + off as usize;
        &self.words[at..at + len as usize]
    }

    /// Whether the file holds an entry for the same block as `w` (`hash`).
    fn has(&self, hash: u64, w: &[u32]) -> bool {
        let Some(e) = Entry::parse_parts(w) else {
            return false;
        };
        let b = (hash >> (64 - self.bits)) as usize;
        self.index[self.starts[b] as usize..self.starts[b + 1] as usize]
            .iter()
            .filter(|&&(h, _, _)| h == hash)
            .filter_map(|&(_, off, len)| Entry::parse_parts(self.entry(off, len)))
            .any(|f| {
                f.mode == e.mode
                    && f.pc & 0xfff == e.pc & 0xfff
                    && f.avail == e.avail
                    && f.guest == e.guest
            })
    }

    fn data_bytes(&self) -> usize {
        self.data.len() * 4
    }
}

/// The file at `path` as words (it is little-endian, as the host), or None
/// if it is not a whole number of them or larger than twice `budget`.
fn read_words(path: &Path, budget: usize) -> std::io::Result<Option<Vec<u32>>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    if len % 4 != 0 || len > 2 * budget as u64 + (1 << 20) || cfg!(target_endian = "big") {
        return Ok(None);
    }
    let mut words = vec![0u32; len as usize / 4];
    // SAFETY: any bytes are valid u32s; the slice covers `words` exactly.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), len as usize) };
    f.read_exact(bytes)?;
    Ok(Some(words))
}

impl PCache {
    /// The store kept at `path`, authenticated with `key` (None: the key in
    /// `path.key`, made if missing). A file that is missing, not this
    /// translator's or fails any check gives an empty store (`refused` says
    /// why), to be written afresh.
    pub fn open(path: &Path, key: Option<&[u8]>) -> std::io::Result<Arc<PCache>> {
        let store = Self::new(path, key)?;
        store.read_file();
        Ok(store)
    }

    /// `open`, reading and checking the file on a thread of its own, so the
    /// machine starts at once: until the file is ready, blocks are translated
    /// (and kept, for the file to have them if it is missing them).
    pub fn open_in_background(path: &Path, key: Option<&[u8]>) -> std::io::Result<Arc<PCache>> {
        let seconds = std::env::var("CRATE_JIT_PCACHE_CHECKPOINT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(15);
        Self::start(path, key, Duration::from_secs(seconds))
    }

    fn start(path: &Path, key: Option<&[u8]>, delay: Duration) -> std::io::Result<Arc<PCache>> {
        let store = Self::new(path, key)?;
        let weak = Arc::downgrade(&store);
        let (stop, rx) = mpsc::channel();
        let handle = std::thread::Builder::new()
            .name("crate-pcache".into())
            .spawn(move || {
                if let Some(s) = weak.upgrade() {
                    s.read_file();
                }
                if delay.is_zero() {
                    return;
                }
                // Do not demote the initial read on the startup path.
                #[cfg(any(target_os = "macos", target_os = "ios"))]
                // SAFETY: changes only the calling thread's QoS class.
                unsafe {
                    libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_UTILITY, 0);
                }
                // First capture startup, then amortize full-file rewrites over
                // substantial growth. No backlogged requests or per-block timer.
                let mut interval = delay;
                let mut last = 0;
                while let Err(mpsc::RecvTimeoutError::Timeout) = rx.recv_timeout(interval) {
                    interval = delay.saturating_mul(6);
                    let Some(s) = weak.upgrade() else { break };
                    let bytes = s.new.lock().unwrap().bytes;
                    if bytes == 0 || (last != 0 && bytes - last < 4 << 20) {
                        continue;
                    }
                    // Bound tail fragmentation even when the disk stays full.
                    last = bytes;
                    let start = std::time::Instant::now();
                    match s.write_snapshot() {
                        Ok((n, size)) => {
                            if n != 0 && std::env::var_os("CRATE_JIT_STATS").is_some() {
                                eprintln!(
                                    "crate: checkpoint entries={n} bytes={size} ms={}",
                                    start.elapsed().as_millis()
                                );
                            }
                        }
                        Err(e) => crate_core::warn!("translation checkpoint: {e}"),
                    }
                }
            });
        match handle {
            Ok(h) => *store.worker.lock().unwrap() = Some((stop, h)),
            Err(_) => store.read_file(),
        }
        Ok(store)
    }

    fn new(path: &Path, key: Option<&[u8]>) -> std::io::Result<Arc<PCache>> {
        let key = match key {
            Some(k) => k.to_vec(),
            None => key_file(path)?,
        };
        let budget = std::env::var("CRATE_JIT_PCACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(DEFAULT_BUDGET, |mb| mb << 20);
        Ok(Arc::new(PCache {
            path: path.to_owned(),
            key,
            budget,
            fingerprint: fingerprint(),
            file: std::sync::OnceLock::new(),
            worker: Mutex::new(None),
            new: Mutex::new(NewStore::default()),
            layout: Mutex::new([None; 2]),
            verify: std::env::var_os("CRATE_JIT_PCACHE_VERIFY").is_some_and(|v| v != "0"),
            loaded: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            new_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            stale: AtomicU64::new(0),
            bad: AtomicU64::new(0),
            made: AtomicU64::new(0),
            refused: Mutex::new(None),
        }))
    }

    /// Reads and checks the file, and makes it the store's.
    fn read_file(&self) {
        let (file, refused) = match read_words(&self.path, self.budget) {
            Ok(Some(words)) => match Self::load(words, &self.key, &self.fingerprint) {
                Ok(f) => (Some(f), None),
                Err(why) => (None, Some(why.to_string())),
            },
            Ok(None) => (
                None,
                Some("not a whole number of words, or too large".into()),
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (None, Some("no file".into())),
            Err(e) => (None, Some(e.to_string())),
        };
        self.loaded.store(
            file.as_ref().map_or(0, |f| f.index.len() as u64),
            Ordering::Relaxed,
        );
        *self.refused.lock().unwrap() = refused;
        let _ = self.file.set(file);
    }

    /// The file's entries, once they are ready.
    fn file(&self) -> Option<&FileStore> {
        self.file.get().and_then(Option::as_ref)
    }

    /// Stop the loader/checkpointer before the final save.
    pub fn wait(&self) {
        let mut worker = self.worker.lock().unwrap();
        if let Some((stop, h)) = worker.take() {
            drop(stop);
            let _ = h.join();
        }
    }

    /// Checks and indexes a file's words.
    fn load(file: Vec<u32>, key: &[u8], fingerprint: &[u8; 32]) -> Result<FileStore, &'static str> {
        if file.len() < HEADER + 8 {
            return Err("short");
        }
        let (body, mac) = as_bytes(&file).split_at(file.len() * 4 - 32);
        if !sha256::same_mac(&sha256::hmac(key, &[body]), mac.try_into().unwrap()) {
            return Err("bad mac");
        }
        let w = &file[..file.len() - 8];
        if w[0..2] != MAGIC || w[2] != VERSION {
            return Err("not a crate translation cache");
        }
        if as_bytes(&w[4..12]) != fingerprint {
            return Err("another translator or other settings");
        }
        let count = w[3] as usize;
        let data_words = w[12 + 4 * LAYOUT_LEN] as usize;
        let data_at = HEADER + count * 4;
        if data_at.checked_add(data_words) != Some(w.len()) {
            return Err("bad size");
        }
        let mut layout = [[0u64; LAYOUT_LEN]; 2];
        for (k, lk) in layout.iter_mut().enumerate() {
            for (i, l) in lk.iter_mut().enumerate() {
                *l = u64_at(w, 12 + 2 * LAYOUT_LEN * k + 2 * i);
            }
        }
        let mut index = Vec::with_capacity(count);
        for i in 0..count {
            let e = &w[HEADER + i * 4..HEADER + i * 4 + 4];
            let (hash, off, len) = (u64_at(e, 0), e[2], e[3]);
            if (off as usize)
                .checked_add(len as usize)
                .is_none_or(|end| end > data_words)
                || (len as usize) < ENTRY_HEADER
                || index.last().is_some_and(|&(h, _, _)| h > hash)
            {
                return Err("bad index");
            }
            index.push((hash, off, len));
        }
        let data = data_at..data_at + data_words;
        let used = (0..count).map(|_| AtomicU8::new(0)).collect();
        let bits = (usize::BITS - count.leading_zeros()).max(1);
        let mut starts = Vec::with_capacity((1 << bits) + 1);
        for (i, &(h, _, _)) in index.iter().enumerate() {
            while starts.len() <= (h >> (64 - bits)) as usize {
                starts.push(i as u32);
            }
        }
        starts.resize((1 << bits) + 1, count as u32);
        Ok(FileStore {
            words: file,
            data,
            index,
            starts,
            bits,
            used,
            layout,
        })
    }

    /// The kept block for `mode` at `pc`, whose words to the end of the page
    /// are `words`, for a cache whose stubs are laid out as `layout`.
    /// At most `limit` guest words of it (`CodeCache::call_limit`).
    pub fn lookup(
        &self,
        mode: u32,
        pc: u64,
        words: &[u32],
        limit: usize,
        layout: &Layout,
    ) -> Option<Blob<'_>> {
        let hash = key_hash(mode, pc, words);
        let mut stale = false;
        if let Some(f) = self
            .file()
            .filter(|f| same_layout(&f.layout[kind(mode)], layout))
        {
            let b = (hash >> (64 - f.bits)) as usize;
            let (first, end) = (f.starts[b] as usize, f.starts[b + 1] as usize);
            for (i, &(h, off, len)) in f.index[first..end].iter().enumerate() {
                if h != hash {
                    continue;
                }
                let w = f.entry(off, len);
                match Entry::parse_parts(w) {
                    Some(e) if e.guest.len() <= limit && e.fits(mode, pc, words) => {
                        f.used[first + i].store(1, Ordering::Relaxed);
                        self.hits.fetch_add(1, Ordering::Relaxed);
                        return Some(Blob::File(w));
                    }
                    // Longer than asked for, or of other words.
                    Some(e) => stale |= e.guest.len() <= limit,
                    None => {
                        self.bad.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        let new = self.new.lock().unwrap();
        if let Some(list) = new.by_hash.get(&hash) {
            for &i in list {
                let w = new.entry(i as usize);
                let e = Entry::parse_parts(w);
                if e.as_ref().is_some_and(|e| e.guest.len() > limit) {
                    continue;
                }
                if e.is_some_and(|e| e.fits(mode, pc, words)) {
                    self.new_hits.fetch_add(1, Ordering::Relaxed);
                    return Some(Blob::New(w.to_vec()));
                }
                stale = true;
            }
        }
        if stale {
            self.stale.fetch_add(1, Ordering::Relaxed);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Counts an entry found that could not be placed.
    pub fn refuse(&self) {
        self.bad.fetch_add(1, Ordering::Relaxed);
    }

    /// Keeps a block just translated.
    pub fn record(&self, m: &Made) {
        let guest = &m.words[..m.guest_len.min(m.words.len())];
        let len = ENTRY_HEADER
            + m.code.len()
            + m.cold.len()
            + guest.len()
            + 2 * m.relocs.len()
            + 2 * m.entries.len()
            + 3 * m.slots.len()
            + 2 * m.fm.len();
        {
            let mut l = self.layout.lock().unwrap();
            match &l[kind(m.mode)] {
                None => l[kind(m.mode)] = Some(m.layout),
                Some(l) if !same_layout(l, &m.layout) => return,
                Some(_) => {}
            }
        }
        let hash = key_hash(m.mode, m.pc, m.words);
        let mut new = self.new.lock().unwrap();
        if new.bytes + len * 4 > self.budget {
            return;
        }
        if new
            .chunks
            .last()
            .is_none_or(|c| c.capacity() - c.len() < len || Arc::strong_count(c) != 1)
        {
            new.chunks
                .push(Arc::new(Vec::with_capacity(CHUNK.max(len))));
        }
        let c = new.chunks.len() - 1;
        // Only this mutex can grant new chunk references; there are no weak ones.
        let v = Arc::get_mut(&mut new.chunks[c]).unwrap();
        let off = v.len();
        v.push(m.mode);
        push_u64(v, m.pc);
        for n in [
            m.code.len(),
            m.cold.len(),
            guest.len(),
            m.relocs.len(),
            m.entries.len(),
            m.room.0,
            m.room.1,
        ] {
            v.push(n as u32);
        }
        push_u64(v, m.code_at);
        push_u64(v, m.cold_at);
        push_u64(v, m.base);
        v.push(m.words.len() as u32);
        v.push(0); // age
        v.push(m.slots.len() as u32);
        v.push(m.fm.len() as u32);
        v.extend_from_slice(m.code);
        v.extend_from_slice(m.cold);
        v.extend_from_slice(guest);
        for r in m.relocs {
            v.extend_from_slice(&encode_reloc(r));
        }
        for &(dist, at) in m.entries {
            v.push(dist as u32);
            v.push(at as u32);
        }
        for s in m.slots {
            for &(cold, at) in s {
                v.push((cold as u32) << 31 | at);
            }
        }
        for &(cold, at, to_cold, to) in m.fm {
            v.push((cold as u32) << 31 | at);
            v.push((to_cold as u32) << 31 | to);
        }
        // What it would not take back is not kept (checked in tests: it
        // is this translator's own output).
        debug_assert!(Entry::parse(&v[off..]).is_some());
        debug_assert_eq!(v.len() - off, len);
        let i = new.entries.len() as u32;
        new.bytes += len * 4;
        new.entries.push((hash, c as u32, off as u32, len as u32));
        new.by_hash.entry(hash).or_default().push(i);
        self.made.fetch_add(1, Ordering::Relaxed);
    }

    /// Writes the file: the entries made in this run, those of the file
    /// used in it, and the file's others aged by one rewrite, to the budget.
    /// Returns the entries and bytes written; (0, 0) when there was too
    /// little new to be worth rewriting it (`CRATE_JIT_PCACHE_SAVE=1`
    /// rewrites it whatever).
    pub fn save(&self) -> std::io::Result<(usize, usize)> {
        self.wait();
        self.write_snapshot()
    }

    fn write_snapshot(&self) -> std::io::Result<(usize, usize)> {
        // NewStore is append-only. Pin the chunks covering this prefix;
        // record() starts another chunk if the tail is still pinned. Read
        // layout AFTER capturing the prefix so every included kind is set.
        let (count, chunk_count) = {
            let new = self.new.lock().unwrap();
            (new.entries.len(), new.chunks.len())
        };
        let mut chunks = Vec::with_capacity(chunk_count);
        chunks.extend_from_slice(&self.new.lock().unwrap().chunks[..chunk_count]);
        let mine = *self.layout.lock().unwrap();
        let file = self.file();
        if mine == [None; 2] && file.is_none() {
            return Ok((0, 0));
        }
        // Each kind's layout: this run's, else the file's.
        let layout: [Layout; 2] = std::array::from_fn(|k| {
            mine[k].unwrap_or_else(|| file.map_or([0; LAYOUT_LEN], |f| f.layout[k]))
        });
        // Copy small batches of descriptors only. Allocation, duplicate
        // filtering, sorting, HMAC and disk I/O never hold the vCPU lock.
        let mut fresh = Vec::with_capacity(count);
        let mut batch = Vec::with_capacity(256);
        for i in (0..count).step_by(256) {
            batch.clear();
            batch.extend_from_slice(&self.new.lock().unwrap().entries[i..count.min(i + 256)]);
            for &(h, c, off, len) in &batch {
                let w = &chunks[c as usize][off as usize..(off + len) as usize];
                if file.is_none_or(|f| !f.has(h, w)) {
                    fresh.push((h, w));
                }
            }
        }
        let fresh_bytes: usize = fresh.iter().map(|(_, w)| w.len() * 4).sum();
        let always = std::env::var_os("CRATE_JIT_PCACHE_SAVE").is_some_and(|v| v != "0");
        if let Some(f) = file {
            // A few blocks more are not worth writing every entry again.
            if !always && fresh_bytes < f.data_bytes() / 32 {
                return Ok((0, 0));
            }
        }
        // (age, hash, words)
        let mut keep: Vec<(u32, u64, &[u32])> = Vec::new();
        if let Some(f) = file {
            for (i, &(h, off, len)) in f.index.iter().enumerate() {
                // At least a header long (`load`).
                let w = f.entry(off, len);
                if !same_layout(&f.layout[kind(w[0])], &layout[kind(w[0])]) {
                    continue;
                }
                let age = if f.used[i].load(Ordering::Relaxed) != 0 {
                    0
                } else {
                    w[17].saturating_add(1)
                };
                if age <= MAX_AGE {
                    keep.push((age, h, w));
                }
            }
        }
        for (h, w) in fresh {
            keep.push((0, h, w));
        }
        keep.sort_by_key(|k| k.0);
        let mut bytes = (HEADER + 8) * 4;
        let mut n = 0;
        while n < keep.len() && bytes + (keep[n].2.len() + 4) * 4 <= self.budget {
            bytes += (keep[n].2.len() + 4) * 4;
            n += 1;
        }
        keep.truncate(n);
        keep.sort_by_key(|k| k.1);
        let data_words: usize = keep.iter().map(|k| k.2.len()).sum();
        let mut head: Vec<u32> = Vec::with_capacity(HEADER + keep.len() * 4);
        head.extend_from_slice(&MAGIC);
        head.push(VERSION);
        head.push(keep.len() as u32);
        for c in self.fingerprint.chunks_exact(4) {
            head.push(u32::from_le_bytes(c.try_into().unwrap()));
        }
        for l in layout.iter().flatten() {
            push_u64(&mut head, *l);
        }
        head.push(data_words as u32);
        head.push(0);
        let mut off = 0u32;
        for k in &keep {
            push_u64(&mut head, k.1);
            head.push(off);
            head.push(k.2.len() as u32);
            off += k.2.len() as u32;
        }
        use std::io::Write;
        // One staging name per VM, even after repeated process kills. Never
        // truncate a leftover (possibly linked) file or steal a live writer's
        // staging name. The sidecar lock is released by close or process exit.
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::OpenOptionsExt;
        let sidecar = |suffix: &str| {
            let mut name = self.path.as_os_str().to_owned();
            name.push(suffix);
            PathBuf::from(name)
        };
        let lock = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .custom_flags(libc::O_NOFOLLOW)
            .mode(0o600)
            .open(sidecar(".lock"))?;
        // SAFETY: lock owns the descriptor through rename.
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let tmp = sidecar(".tmp");
        let _ = std::fs::remove_file(&tmp);
        let staging = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)?;
        let mut out = std::io::BufWriter::with_capacity(1 << 20, staging);
        let mut mac = sha256::Hmac::new(&self.key);
        let mut put = |w: &[u32]| -> std::io::Result<()> {
            let b = as_bytes(w);
            mac.update(b);
            out.write_all(b)
        };
        put(&head)?;
        for k in &keep {
            put(&k.2[..17])?;
            put(&[k.0])?;
            put(&k.2[18..])?;
        }
        let total = (head.len() + data_words) * 4 + 32;
        out.write_all(&mac.finish())?;
        out.flush()?;
        drop(out);
        std::fs::rename(&tmp, &self.path)?;
        Ok((keep.len(), total))
    }

    /// One line of statistics.
    pub fn stats(&self) -> String {
        self.wait();
        let refused = self.refused.lock().unwrap().clone();
        format!(
            "loaded={} hits={} newhits={} miss={} stale={} bad={} made={}{}",
            self.loaded.load(Ordering::Relaxed),
            self.hits.load(Ordering::Relaxed),
            self.new_hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.stale.load(Ordering::Relaxed),
            self.bad.load(Ordering::Relaxed),
            self.made.load(Ordering::Relaxed),
            refused
                .as_ref()
                .map_or(String::new(), |r| format!(" (file not used: {r})")),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn made_words() -> (Vec<u32>, Vec<u32>, Vec<Reloc>) {
        // Code: B to the region (stubs), a branch to the cold code, an
        // address literal of the code; cold: one word.
        let code = vec![
            0x1400_0000 | ((-0x100i32 / 4) as u32 & 0x03ff_ffff),
            0x1400_0000 | (0x800 / 4),
            0x1000,
            1,
        ];
        let cold = vec![0xd503_201f];
        let relocs = vec![
            Reloc {
                cold: false,
                at: 0,
                address: false,
                kind: Fixup::Branch26,
                to: RelocTo::Region,
            },
            Reloc {
                cold: false,
                at: 4,
                address: false,
                kind: Fixup::Branch26,
                to: RelocTo::Cold,
            },
            Reloc {
                cold: false,
                at: 8,
                address: true,
                kind: Fixup::Branch26,
                to: RelocTo::Code,
            },
        ];
        (code, cold, relocs)
    }

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("crate-pcache-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&dir);
        dir
    }

    #[test]
    fn checkpoint_before_stop() {
        let path = tmp("checkpoint");
        let partial = path.with_extension("tmp");
        std::fs::write(&partial, b"interrupted").unwrap();
        let key = [7u8; 32];
        let (code, cold, relocs) = made_words();
        let guest: Vec<u32> = (0..20).map(|i| 0x9100_0400 + i).collect();
        let layout = [3u64; LAYOUT_LEN];
        let pc = 0xffff_8000_1234_5100;
        let store = PCache::start(&path, Some(&key), Duration::from_millis(50)).unwrap();
        let block = Made {
            mode: 1,
            pc,
            words: &guest,
            guest_len: 5,
            code: &code,
            cold: &cold,
            relocs: &relocs,
            entries: &[(8, 4)],
            slots: &[],
            fm: &[(false, 4, true, 0)],
            code_at: 0x1_0000_1000,
            cold_at: 0x1_0000_1800,
            base: 0x1_0000_0000,
            room: (32, 16),
            layout,
        };
        store.record(&block);
        for _ in 0..100 {
            if path.exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        let again = PCache::open(&path, Some(&key)).unwrap();
        assert!(
            again.lookup(1, pc, &guest, 512, &layout).is_some(),
            "missing live checkpoint"
        );
        assert!(!partial.exists(), "abandoned partial file not reclaimed");
        // A writer cannot be allowed to truncate the published file. Force
        // a staging failure, then retry with a translation from a pinned tail.
        store.wait();
        let pinned = store.new.lock().unwrap().chunks.clone();
        let original = std::fs::read(&path).unwrap();
        std::fs::create_dir(&partial).unwrap();
        assert!(store.save().is_err());
        assert_eq!(original, std::fs::read(&path).unwrap());
        std::fs::remove_dir(&partial).unwrap();
        store.record(&Made {
            pc: pc + 4,
            ..block
        });
        assert_eq!(store.new.lock().unwrap().chunks.len(), pinned.len() + 1);
        assert_eq!(store.save().unwrap().0, 2);
        let final_store = PCache::open(&path, Some(&key)).unwrap();
        assert!(
            final_store
                .lookup(1, pc + 4, &guest, 512, &layout)
                .is_some()
        );
        std::fs::remove_file(path.with_extension("lock")).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn kept_blocks_come_back_only_for_the_same_words_and_a_good_file() {
        let path = tmp("roundtrip");
        let key = [7u8; 32];
        let (code, cold, relocs) = made_words();
        let guest: Vec<u32> = (0..20).map(|i| 0x9100_0400 + i).collect();
        let layout = [3u64; LAYOUT_LEN];
        let pc = 0xffff_8000_1234_5100;
        let store = PCache::open(&path, Some(&key)).unwrap();
        assert!(store.lookup(1, pc, &guest, 512, &layout).is_none());
        store.record(&Made {
            mode: 1,
            pc,
            words: &guest,
            guest_len: 5,
            code: &code,
            cold: &cold,
            relocs: &relocs,
            entries: &[(8, 4)],
            slots: &[],
            fm: &[(false, 4, true, 0)],
            code_at: 0x1_0000_1000,
            cold_at: 0x1_0000_1800,
            base: 0x1_0000_0000,
            room: (32, 16),
            layout,
        });
        // In the same run, from another page at another address.
        let blob = store.lookup(1, 0x4000_0100, &guest, 512, &layout).unwrap();
        let e = Entry::parse(blob.words()).unwrap();
        assert_eq!(e.fm_sites().collect::<Vec<_>>(), vec![(false, 4, true, 0)]);
        assert_eq!(store.new_hits.load(Ordering::Relaxed), 1);
        assert_eq!(store.save().unwrap().0, 1);

        let again = PCache::open(&path, Some(&key)).unwrap();
        assert_eq!(
            again.loaded.load(Ordering::Relaxed),
            1,
            "{:?}",
            again.refused.lock().unwrap()
        );
        let b = again.lookup(1, pc, &guest, 512, &layout).expect("kept");
        let e = Entry::parse(b.words()).unwrap();
        assert_eq!(e.code, &code[..]);
        assert_eq!(e.relocs().collect::<Vec<_>>(), relocs);
        assert_eq!(e.entries().collect::<Vec<_>>(), vec![(8, 4)]);
        // Other words past the block's: still the block (only its own
        // words and the hashed ones count); other words in it: not.
        let mut other = guest.clone();
        other[12] ^= 1;
        assert!(again.lookup(1, pc, &other, 512, &layout).is_some());
        other[3] ^= 1;
        assert!(again.lookup(1, pc, &other, 512, &layout).is_none());
        // Another mode, page offset, layout: not.
        assert!(again.lookup(0, pc, &guest, 512, &layout).is_none());
        assert!(again.lookup(1, pc + 4, &guest, 512, &layout).is_none());
        assert!(
            again
                .lookup(1, pc, &guest, 512, &[4u64; LAYOUT_LEN])
                .is_none()
        );

        // Another key, or any byte changed: the file is not used.
        let bg = PCache::open_in_background(&path, Some(&key)).unwrap();
        bg.wait();
        assert_eq!(bg.loaded.load(Ordering::Relaxed), 1);
        // A block made again while the file was read is not new: no rewrite.
        bg.record(&Made {
            mode: 1,
            pc,
            words: &guest,
            guest_len: 5,
            code: &code,
            cold: &cold,
            relocs: &relocs,
            entries: &[(8, 4)],
            slots: &[],
            fm: &[],
            code_at: 0x1_0000_1000,
            cold_at: 0x1_0000_1800,
            base: 0x1_0000_0000,
            room: (32, 16),
            layout,
        });
        assert_eq!(bg.save().unwrap(), (0, 0));
        assert!(
            PCache::open(&path, Some(&[8u8; 32]))
                .unwrap()
                .refused
                .lock()
                .unwrap()
                .is_some()
        );
        let bytes = std::fs::read(&path).unwrap();
        for at in [0, 20, 160, bytes.len() / 2, bytes.len() - 1] {
            let mut b = bytes.clone();
            b[at] ^= 0x10;
            std::fs::write(&path, &b).unwrap();
            let s = PCache::open(&path, Some(&key)).unwrap();
            assert_eq!(s.loaded.load(Ordering::Relaxed), 0);
            assert!(s.refused.lock().unwrap().is_some());
        }
        std::fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
        assert!(
            PCache::open(&path, Some(&key))
                .unwrap()
                .refused
                .lock()
                .unwrap()
                .is_some()
        );
        let _ = std::fs::remove_file(path.with_extension("lock"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn malformed_entries_are_refused() {
        let (code, cold, relocs) = made_words();
        let guest = vec![1u32; 4];
        let store_path = tmp("malformed");
        let store = PCache::open(&store_path, Some(&[1u8; 16])).unwrap();
        let m = Made {
            mode: 0,
            pc: 0x1000,
            words: &guest,
            guest_len: 4,
            code: &code,
            cold: &cold,
            relocs: &relocs,
            entries: &[],
            slots: &[],
            fm: &[],
            code_at: 0x1_0000_1000,
            cold_at: 0x1_0000_1800,
            base: 0x1_0000_0000,
            room: (32, 16),
            layout: [0; LAYOUT_LEN],
        };
        store.record(&m);
        let blob = store
            .lookup(0, 0x1000, &guest, 512, &[0; LAYOUT_LEN])
            .unwrap();
        let good = blob.words().to_vec();
        assert!(Entry::parse(&good).is_some());
        // Every single-word change of the header or the relocations either
        // still parses (a value that is fine) or is refused, never panics;
        // these must be refused:
        let bad = |i: usize, v: u32| {
            let mut w = good.clone();
            w[i] = v;
            Entry::parse(&w).is_none()
        };
        assert!(bad(3, 1000)); // code length past the end
        assert!(bad(5, 0)); // no guest words
        assert!(bad(8, 4)); // room smaller than the code
        assert!(bad(8, 1 << 30)); // room too large
        let relocs_at = ENTRY_HEADER + code.len() + cold.len() + guest.len();
        assert!(bad(relocs_at, 4000)); // relocation outside the code
        assert!(bad(relocs_at + 1, 0xff)); // unknown kind
        assert!(bad(ENTRY_HEADER + 2, 0x4000)); // address literal outside its section
        assert!(bad(ENTRY_HEADER, 0x1400_0000 | 0x200_0000)); // stub branch outside the region
        for i in 0..good.len() {
            for v in [0, 1, 0xffff_ffff, 0x8000_0000, good[i] ^ 4] {
                let mut w = good.clone();
                w[i] = v;
                let _ = Entry::parse(&w);
            }
        }
        for n in 0..good.len() {
            assert!(Entry::parse(&good[..n]).is_none());
        }
    }
}
