# fastmem: EL0 guest accesses checked by the host MMU (kegan-fastmem2, kegan-fastmem3)

`kegan-fastmem2` is based on `kegan9-wip` (3c6816b). It carries the prototype from `kegan-fastmem` (f1745c8..cdfc4c4,
ported) plus the hardening below. Fastmem is off by default; `CRATE_JIT_FASTMEM=1` turns it on (Linux only). It needs a
guest kernel with 39-bit user VAs (`CONFIG_ARM64_VA_BITS_39`: `vmlinuz-va39` in the fork's `fastmem-assets` release).
With the stock 48/52-bit kernel it stays inert (`va_ok`): safe, no gain. iOS port plan: [FASTMEM-IOS.md](FASTMEM-IOS.md).
CI support (the `kernel`, `shmem_thp` and custom-initrd inputs, `out=` capture, `ci/fmbench.c`) lives on
`kegan-fastmem-ci`.

## kegan-fastmem3: launches no longer pay for fastmem

`kegan-fastmem3` (from kegan-fastmem2 86215c0) fixes the launch regression below by deciding, per address space and
from its behaviour, *when* it runs fastmem code. Full numbers: `bench/fastmem/RESULTS3.md` (rico).

**What the launch cost was** (measured, not assumed; runs 50237207749, 50240064205, 50241916318):
- promoted but never running fastmem code (`_HOT=1e6`) = never promoted = kegan9-wip. The bookkeeping (windows,
  switches, TLBI fan-out) is free; the cost is fastmem *code* running in a phase that touches new memory and new code:
  window faults, maps and unmaps (~7 µs a page over its life against 0.15 µs for a software-TLB fill), plus the second
  translation of every block it runs;
- python's import and start-up run new code continuously (every block is new to the process's jump cache), gzip's and
  python's compute loops do not.

**The design (792a201):**
1. A process gets its window after 20 ms (`_AFTER_MS`) as before, but runs fastmem code only once a check of 8 ms of
   its own run time (`_CHECK_MS`, at the timer kicks) found fewer than 50 EL0 lookups a ms leaving translated code
   (`_MAX_MISSES`: dispatcher block lookups and jump-cache misses). Start-up, imports, a shell spawning tools never
   pass; a loop passes in one check.
2. While it runs fastmem code, it *rests* (back to software-TLB code; doubling rests from 20 ms, `_REST_MS`) whenever it
   maps more than 20 pages a ms into its window (`_MAX_MAPS`), and resumes only through the same miss check.
3. Every switch of kind retires the space's jump-cache contexts, so its lookups find the other kind's blocks. (Keeping
   them at a rest was tried, 22eaeb4: the space kept running fastmem code and mapping pages, pyimp2 +45%; reverted.)
4. A chain within a page (unguarded, shared by every process) is never patched from a block of one kind into a block
   of the other (`CodeCache::is_fm_code`), so a process never ends up in the other kind's code through a shared chain.
5. With software-TLB code running, a TLB fill no longer maps the page into the window (13k maps + 6k unmaps per pyimp2
   boot for code that never looks there).

**Tried and not kept as default:**
- *Lazy per-page fastmem code* (`_HOT=N`, 91b8377): fastmem translations only for guest code pages a timer kick found N
  times. It removes the retranslation (pyimp2 boot 88k blocks instead of 98k) and keeps gz's gain, but kicks (~4 ms)
  are far too coarse for python's flat interpreter profile: py per repeat lost all of its gain. Kept as a knob.
- *Rest on map rate alone* (aeebd19): launches still +10%, and below 20 pages/ms it also stops python's compute loop.
- Fault-around 1/4/16 and the rest length 80 ms: no difference with the gate.

**Numbers (native arm64 runner, va39 kernel for both, medians; guest s has 10 ms resolution):** full table in
`bench/fastmem/RESULTS3.md`. 1 vCPU (run 50251862966, n=7, and 50249511817/50249515547, n=5):
- python start/import and sqlite: guest s pystart1 0.16 / 0.17, pystart2 0.21 / 0.21, pyimp1 0.34 / 0.35, pyimp2
  0.52 / 0.52, sql1 0.07 / 0.08 (kegan9-wip / fastmem3; every range overlaps); CPU minus boot −2..+7%. With a warm
  pcache: 0.15/0.16, 0.19/0.20, 0.30/0.31, 0.48/0.47, 0.05/0.05. (kegan-fastmem2: pyimp2 0.48 → 0.60.)
- fork1000 / exec300 / pipe5000 / spawn: guest s 0.13/0.14, 0.17/0.17, 0.06/0.07, 0.16/0.16; CPU minus boot +2..4%
  (pipe +9 ms, inside the boot noise).
- compute per repeat: gz 0.50 → 0.28 s (**1.79x**), py 0.36 → 0.25 s (**1.44x**): all of kegan-fastmem2's gain.
- 4 vCPUs (50250720380, 50250725473, 50250730285): launches equal in guest time (pystart1 0.08/0.09, sql1 0.03/0.04,
  the rest equal); gz per repeat 1.73x, py 1.29x.
- Boot is still +40–50 ms on this runner (memfd RAM without shmem THP; unchanged, Linux-only).

**Safety:** unchanged in substance; point 5 of the safety argument below covers the mixing of kinds.

## Commits on top of kegan9-wip

| commit | what | standalone? |
|---|---|---|
| db2e31e | The MMU walk honours TCR_EL1.TBI0/TBI1 (TBID for fetches). Tagged addresses never fill the software TLB. Fixes a guest process hanging on a tagged-pointer load. | **yes**: it is the first commit on kegan9-wip |
| d434a75..28054c6 | The fastmem prototype, ported from kegan-fastmem (6 commits; conflicts with kegan-branch/pcache resolved). | no |
| a277f9a | pcache keeps a fastmem block's fault sites (file format v5). | no |
| 094f90a | Every EL0 address is tested (`lsr #39; cbnz slow`) instead of masked. Fixes the aliasing and the STRICT "hang". | no |
| 787f8ba | Fastmem builds for iOS again (`MAP_POPULATE` is Linux-only). | no |
| 30b1d0a | Memfd RAM asks for transparent huge pages. | no |
| 5955a43 | A TLBI posted by another CPU reaches a window before its address space runs again. Fixes stale reads after a cross-CPU unmap. | no (fastmem-only bug) |
| fc57105, da1c557 | Boot-cost experiment knobs, then their revert (no gain). | – |
| 859b980 | FASTMEM-IOS.md. | – |

## Status: ready for an iPad test build? **No.** Linux: correct, and fast at compute

- **Correctness (Linux, native arm64, 1 and 4 vCPUs).** These all pass:
  - every unit test (6 fastmem tests, also with `_X18` and `_MASK` under qemu);
  - fmstress `mprot`, `remap`, `fork`, `threads`, `switch` (new), `edge` and `probe`;
  - pcache with `CRATE_JIT_PCACHE_VERIFY=1`.
- **Out-of-range addresses** fault as the architecture says, and tagged pointers work.
- **Speed at 1 vCPU**, per repeat, guest time vs kegan9-wip: gz 1.71x, py 1.44x.
- **Boot** is +40–55 ms on hosts whose shared memory gets no THP (`shmem_enabled=never`, e.g. GitHub's runners), and
  60 ms *faster* than kegan9-wip where it does (`advise`, e.g. rico).
- **Launches regress.** Python start and import are 15–25% slower in guest time. fork, exec and pipe are 1–12% slower in
  CPU, and a shell spawning 200 processes is 13% slower. Details under "Launch" below. This, not correctness, is what
  keeps it from shipping as is.
- **iOS is not ported** ([FASTMEM-IOS.md](FASTMEM-IOS.md)). The guest also needs a new kernel: 39-bit VAs here, and on
  iOS a smaller VA or 16 KiB pages.

## What was wrong, and the fixes

1. **Aliasing, and the STRICT "hang"** (094f90a). The old default masked the address (`and va, #(2^39-1)`). So an EL0
   address with any of bits 39–63 set reached the page its low bits name, where the guest's MMU faults (`fmedge`: bits
   39–55, the kernel half and the low alias all read the value).
   - STRICT tested `tst va, #bits39-55; b.ne slow`. TST writes the host NZCV, which holds the guest's flags between a
     compare and its branch. A load between `cmp` and `b.cond` therefore took the wrong branch: init exited (a kernel
     panic, "Attempted to kill init"), and a probe spun.
   - The fix is `lsr c, va, #39; cbnz c, slow`, then the access at `[W, va]`. It touches no flags and needs no AND.
   - Any address at or above 2^39 takes the slow path: out of range, kernel half, wrapped, or tagged. There the walk
     faults it, or serves the tagged access (TBI, db2e31e).
   - Groups test their lowest address the same way. A failure runs the stretch's copy, in which each access is checked
     on its own.
   - Test: `the_guests_flags_live_across_window_accesses` (fails with TST).
   - Cost, measured by keeping the mask as `CRATE_JIT_FASTMEM_MASK=1` (measurements only; run 50227128170): the test
     executes +9% instructions over the mask (gz −18% instead of −25% instructions against kegan9-wip). Guest time is the
     same within the 10 ms resolution (gz 0.28 vs 0.30 s, py 0.26 vs 0.26 s per repeat): the CBNZ is never taken.
2. **The walk ignored TBI** (db2e31e, standalone). An EL0 load through a tagged pointer got a translation fault. Linux
   untagged it, found the VMA and retried forever (`fmstress probe 2` hangs on kegan9-wip; it passes with the fix).
   - The walk now untags data addresses when TCR_EL1.TBIx is set (and fetches unless TBIDx).
   - `tlb_fill` refuses tagged VAs. An entry under the tagged page would escape a TLBI, which names VA bits 55..12.
   - Tests: `mmu::top_byte_ignore_untags_data_addresses` and
     `backend::a_tagged_pointer_loads_with_tbi0_and_sees_a_remap_after_a_tlbi`. Both fail without the fix.
3. **The `fmthreads` hang on kegan8: not a fastmem bug, and already fixed in kegan9-wip.** A SIGUSR1 dump of the hung
   kegan8 guest showed EL0 at pc 0x26db14 in musl's `__vm_lock` (`ldaxr w0, [x0]` … `stlxr` loop, monitor 0). That is the
   load-exclusive bug 783d3d7 (kegan-idle) fixed. kegan8 + 783d3d7 passes, and so does kegan9-wip (qemu, 1 vCPU).
   - The test also had a race of its own: its plain loads and stores were not ordered by the acquire load after them,
     or by the release store before them. That race made fmthreads hashes differ at 4 vCPUs. Fences were added
     (fmstress in `fm-initrd2/3`).
4. **New bug, found by the new test: a stale window after a cross-CPU TLBI** (5955a43). `Smp::broadcast` waits only for
   the CPUs that run the address space. Others get the operation queued, and apply it when they next pass the
   dispatcher. But a CPU can switch address spaces inside translated code (a TTBR0 write through a call, then ERET)
   without passing the dispatcher. Its window for the incoming process still held the page that another CPU had
   unmapped and invalidated. The software TLB is emptied on every TTBR0 change, so only fastmem was affected.
   - `fmstress switch` reproduces it: T1 and a process Q yield to each other on CPU 1 while the main thread on CPU 2
     replaces T1's page. It got a stale read (`Some(0)`: the freed page, a guest-isolation break) in 6 of 6 runs at
     4 vCPUs (50228707430); kegan9-wip passed.
   - Fix: `context_changed` applies the queued TLB operations to the windows (`Smp::peek_tlb`) before choosing one.
     `broadcast` now reads which CPUs run the ASID only after posting. With SeqCst fences on both sides, either the
     poster waits for a CPU switching in, or that CPU sees the operation.
   - Test: `a_tlbi_posted_while_another_address_space_runs_reaches_its_window` (fails without the fix). After the fix,
     `fmswitch5000` passes 3 of 3 runs at 4 vCPUs (50229381957).
5. **pcache** (a277f9a). A block placed from the persistent cache did not register its fastmem fault sites, so a fault
   in it would have killed the process (the handler chains to the default action). Entries now carry (word, slow-path)
   pairs. The header grew to 20 words, the format is v5, and every site is checked to lie in the block's sections.
   pcache keys on fastmem through the block mode (bit 3) and the file fingerprint (`CRATE_JIT_FASTMEM*`).
   - Run 50229887486 (`PCACHE_WARM=1`, `CRATE_JIT_PCACHE_VERIFY=1`, fastmem with promotion at 0 ms): 108 of 108 runs
     OK.
6. **The iOS build** (787f8ba): `MAP_POPULATE` broke `cargo check --target aarch64-apple-ios -p crate-ffi`. It passes
   now.

## Numbers (GitHub arm64 runner, native, va39 kernel for both, medians; per repeat = wl2 − wl1)

kegan9-wip (3c6816b) vs kegan-fastmem2 (859b980), `CRATE_JIT_FASTMEM=1`, defaults (20 ms tier). n=5.

| per repeat, 1 vCPU (run 50230886375) | kegan9-wip | fastmem | |
|---|---|---|---|
| gz insns / guest s / CPU ms | 3.76G / 0.41 / 412 | 3.10G / 0.24 / 246 | −17% insns, **1.71x** guest |
| py insns / guest s / CPU ms | 2.83G / 0.26 / 263 | 2.20G / 0.18 / 186 | −22% insns, **1.44x** guest |
| sha insns / guest s / CPU ms | 2.00G / 0.12 / 122 | 1.88G / 0.12 / 110 | −6% (short processes, mostly under the tier) |
| boot wall / CPU | 0.559 s / 543 ms | 0.613 s / 598 ms | +54 ms (memfd RAM, below) |

- **4 vCPUs** (50230895753): gz guest per repeat 0.41 → 0.25 s (1.64x), py 0.26 → 0.18 s (1.44x), boot wall +37 ms.
  Instruction counts are noisy at 4 vCPUs (spin).
- **Output hashes** were equal across tags in every run.
### Launch (1 vCPU, n=5 or n=3; guest s have 10 ms resolution)

| workload | kegan9-wip | fastmem | run |
|---|---|---|---|
| fork1000 / exec300 / pipe5000 / spawn, CPU ms minus boot | 223 / 272 / 94 / 252 | 231 / 274 / 105 / 285 | 50231407907 |
| pystart1 / pystart2 guest s | 0.16 / 0.21 | 0.19 / 0.25 | 50231419695 |
| pyimp1 / pyimp2 guest s | 0.31 / 0.48 | 0.38 / 0.60 | 50231419695 |
| sql1 guest s | 0.07 | 0.09 | 50231419695 |
| pyimp2 guest s, warm pcache | 0.42 | 0.52 | 50231419695 |

- **Why python launches lose.** A python launch runs about 160 ms, so it is promoted 20 ms in. From then on it pays for
  two things:
  - retranslating everything it runs in fastmem mode. A pyimp2 boot translates 93.5k blocks instead of 87.5k (98k
    with a 200 ms tier), and the code grows from 27.8 to 34–38 MB;
  - a window fault and map per page it touches (about 4 µs, against 0.15 µs for a software-TLB fill), plus an unmap per
    page at exit: about 2k faults, 3–8k maps and 3–8k unmaps per boot (`CRATE_JIT_STATS`, arm-prof 50234072466 and
    50234675411).
- **What did not help:**
  - never promoting (`AFTER_MS=1e9`) is equal to kegan9-wip, which confirms the cause (50232675050);
  - a 50/100/200 ms tier, or a 64-page fault-around, does not help (50232028998, 50232675050), and 200 ms already costs
    gz (0.34 instead of 0.24 s per repeat);
  - a fill-rate gate on promotion (7a06f26, reverted) changed nothing at 0, 10, 40 or 160 fills per ms.
- **Next step (not built): promote code lazily.** In a promoted address space, software-TLB blocks stay correct,
  because the windows and the software TLB follow the same TLBIs. So keep running the existing blocks, and translate
  the fastmem version of a block only once it is hot. That needs hotness from chained execution, not just lookups. It
  would remove the retranslation cost; the per-page cost needs fewer VMAs, i.e. physically contiguous guest pages
  (16 KiB guest pages on iOS help there too).

### Per-page costs on the runner (`ci/fmbench.c`, from kegan-fastmem)

| operation | cost |
|---|---|
| signal round trip | 1.4 µs |
| mmap of one page | 1.8–2.4 µs |
| unmap | 3.0 µs |
| share of clearing a window (one VMA per page) | 3.0–3.7 µs |
| fault → map → retry | 4 µs |
| software-TLB fill, for comparison | ~0.15 µs |

These costs are why an address space gets a window only after it has run 20 ms (`_AFTER_MS`). Short processes
(fork/exec/spawn) never pay them.

### Boot cost of memfd RAM (Linux)

With fastmem off, RAM stays anonymous and costs nothing. With it on, RAM is a memfd, so its pages are shared memory. On
rico (`bench/fastmem/ramcost.c`), a first touch costs about 25% more than for anonymous memory, and teardown costs about
twice as much.
- **Transparent huge pages** (30b1d0a): `MADV_HUGEPAGE` on the RAM mapping, with images copied through it, wherever
  `shmem_enabled` allows THP.
  - Run 50230322260 (runner set to `advise`): fastmem RAM boot 0.717 s vs kegan9-wip 0.778 s. Fastmem fully on: 0.726 s.
    With `CRATE_RAM_THP=0`: 0.825 s.
  - GitHub's runner defaults to `never`, which keeps +40–55 ms. Rico has `advise` (`ramcost.c` there: 73–160 ms for
    memfd with THP vs 180–200 ms for anonymous memory).
- **Tried, no gain** (fc57105, reverted in da1c557, run 50229638941): a thread populating the top 256 MiB while the
  guest boots (+95 ms CPU, same wall), and copying images through the mapping instead of `pwrite`.
- **On iOS** RAM would be a Mach memory entry, with its own costs to measure.

## Safety argument (SECURITY.md: a guest never reaches host memory outside its RAM)

1. **The reservation.** Each CPU reserves `nwin × (2^39 + 2 MiB guard)` of host VA as `PROT_NONE`, `MAP_NORESERVE`.
   Pages in a window are only ever:
   - `MAP_FIXED | MAP_SHARED` mappings of the guest RAM memfd, at an offset `pa − region.guest_base` that lies inside a
     RAM region (MMIO and other non-RAM PAs are never mapped; they take the slow path); or
   - `PROT_NONE` again, re-reserved with `MAP_FIXED` (never `munmap`).

   `MAP_FIXED` replaces atomically, so no other host mapping can land inside a window. The reservation is unmapped only
   when the CPU is dropped, after its translated code has stopped running.
2. **Address formation.** Translated fastmem code forms only these addresses:
   - single accesses: `W + va` with `va < 2^39`. The bound is proven by `lsr t, va, #39; cbnz t, slow` immediately
     before, in straight-line code: nothing writes `va` between the test and the access, and no branch enters between
     them (blocks are entered at their start; slow paths resume after the access). The access spans at most 64 bytes;
   - groups: `W + anchor − lo + off` with `anchor < 2^39` tested the same way and `lo ≤ off ≤ hi`, where the span
     `hi − lo` is under 64 KiB.

   So every address lies in `[W, W + 2^39 + 64 KiB)`, inside the window or its 2 MiB guard. `W` (`fm_base`, or X18 with
   `_X18`, reloaded from `fm_base` on every entry and every return from Rust) is written only by Rust, to a window of
   this CPU or to the never-mapped "dead" window.

   Compared with the old mask, the bound now rests on the test's control flow instead of an AND. The data flow of the
   two is identical.
   - `CRATE_JIT_FASTMEM_MASK=1` brings back the AND, which bounds the address just as well (`va & (2^39−1)`). It is not
     architectural: addresses alias into the window. It exists for measurements only.
3. **The SIGSEGV/SIGBUS handler.** It acts only when the fault PC is a recorded fastmem site of the current CPU's cache
   (sites of blocks placed from pcache included; they are checked to lie inside the block) and the fault address lies
   in that CPU's reservation. Otherwise it chains to the previous handler, so a host bug still crashes. It either:
   - maps the page after a guest walk at EL0 that allows the access (the software-TLB fill's check); or
   - moves the PC to the site's slow path, which redoes the guest instruction through the checked access.
4. **What a window may contain.** Only non-global user pages that EL0 may read, mapped writable only if EL0 may write
   them. Kernel and global pages are never mapped.
   - A window changes only:
     - on its CPU's thread, by its handler or by its own TLB maintenance; or
     - through operations other CPUs posted. Those are applied before the CPU runs that address space again: in the
       dispatcher, or at the address-space switch itself (5955a43). The poster waits for every CPU that runs the
       address space, so after the guest's TLBI + DSB no CPU uses the old page.
   - Guest isolation (one process cannot reach another's freed pages) depends on this. It is tested by
     `fmstress switch` and `threads` at 4 vCPUs.
   - A PTE changed without a TLBI may stay mapped, as a TLB may hold it, and it is still guest RAM.
   - Balloon and discard punch holes in the memfd, so windows read zeros there.
5. **Which code runs (kegan-fastmem3) is a speed choice only.** The activity gate (promotion, rests, wakes), the lazy
   hot-page mode and the chain-kind rule decide whether a lookup returns a block's fastmem or its software-TLB
   translation. Neither choice can break 1–4:
   - a software-TLB block never touches a window;
   - a fastmem block is correct in any address space: where `W` is the dead window (not promoted) every access faults
     and the handler sends it to its slow path (3); where `W` is a resting space's window, that window is still kept
     exactly as in 4 (a rest changes only which blocks lookups return; TLBIs, switches and remote operations still
     reach the window), so its pages are as current as a TLB's;
   - `fm_base`/X18 is still written only by Rust, to this CPU's windows or the dead one.
   So mixing kinds in one address space (fastmem blocks reached through stale return addresses or chains after a
   rest, software-TLB blocks after a promotion) costs speed at worst, never isolation.

### Apple systems (kegan11-fm: iOS, macOS; `crates/crate-mach`)

The argument above holds with these substitutions; each point says what changed and why it still holds.

6. **Window size is a runtime value, fixed before any fastmem code exists.** `fastmem::configure` (called from
   `crate_machine_create` before the RAM and CPUs exist) picks the layout (2^39 … 2^32 bytes per window, 8 … 1 per
   CPU) from what the host's address space can hold with the machine's RAM + 6 GiB still free (iOS: the 64 GiB
   "jumbo" map at most). Translated code tests `lsr #win_bits`; `win_bits` is stored once and `BITS_FIXED` forbids
   any later machine in the process from changing it (it may only reuse that size, or run without fastmem). The
   pcache fingerprint includes `win_bits` and the host page, so no translation made for another size is reused. Point 2
   then reads `[W, W + 2^win_bits + 64 KiB)`, still inside the window and its 2 MiB guard.
7. **Reservations and mappings (Mach VM).** Windows are `vm_map`s of no object with current and max protection
   `VM_PROT_NONE` (`crate_mach::reserve`: nothing can ever make them accessible in place). Pages
   in a window are only ever `vm_map(VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE)` of the guest RAM's named memory entry
   (`mach_make_memory_entry_64(MAP_MEM_NAMED_CREATE)`, the same object the machine's RAM mapping is), at an offset
   inside a RAM region, or `VM_PROT_NONE` again by another `VM_FLAGS_OVERWRITE` reservation. Overwrite replaces in one
   step under the map lock, like `MAP_FIXED`, so nothing else can be placed in a window; a failed re-reservation
   aborts the process rather than leave a hole. The memory entry is created with max protection read/write only
   (never execute); the window never maps anything but this object. `MADV_FREE_REUSABLE` on the RAM mapping (balloon,
   discard) leaves window mappings of the same pages reading old bytes or zeros — guest RAM either way.
8. **16 KiB host pages, 4 KiB guest pages.** One window mapping is one host page = four guest pages. It is made only
   by `fastmem::group`: all four 4 KiB pieces walked at EL0 (the faulting piece for the faulting access, the others
   for reads), each non-global, user-readable, and together one physically contiguous run starting at a 16 KiB-aligned
   PA inside one RAM region; writable only if all four are writable. A host page holding any piece the guest may not
   access (kernel, unmapped, global, elsewhere in PA, or less permissive) is never mapped: those accesses take the slow
   path for the whole host page. TLB maintenance of any piece (`invalidate_va` rounds to host pages, `revalidate`
   re-walks every piece and keeps the page only if all four map to the same place) removes or downgrades the whole host
   page. With a 16 KiB-granule guest (the fast-memory kernel) guest and host pages coincide and point 4 applies as is.
   Unit tests with 16 KiB host pages emulated on Linux (`CRATE_JIT_FASTMEM_HOST_PAGE`, `machine_with(14)`) cover
   contiguous, scattered, mixed-permission and remapped runs.
9. **The fault handler is a Mach exception port of the vCPU thread.** Under a debugger (StikJIT keeps one attached for
   JIT), a fault becomes `EXC_BAD_ACCESS` and goes to the thread's exception port first, the task's (the debugger's)
   next; a signal handler would not run. Each vCPU thread gets its own receive right with
   `EXCEPTION_STATE | MACH_EXCEPTION_CODES` for `EXC_MASK_BAD_ACCESS` only; a handler thread receives the message
   while the faulting thread is suspended in the kernel. It applies point 3's tests unchanged (the PC is a fastmem
   site of this CPU's cache, the address is in this CPU's windows) on the state the kernel sent, and replies:
   - `KERN_SUCCESS` with the same state (page mapped: the instruction runs again) or the PC moved to the site's slow
     path (only `__pc` changes; that is all xnu accepts for hardened exceptions anyway);
   - `KERN_FAILURE` for anything else, so the exception goes on to the task port / debugger / crash report as if we
     were not there: a host bug still stops the app.
   Races: the faulting thread is stopped until the reply, and it is the only thread that runs this CPU's translated
   code, so the handler has the CPU to itself, as the signal handler did on the thread itself. Other CPUs' changes to
   this CPU's windows are posted and applied by this CPU (point 4), never by the handler thread of another CPU. A
   reply for a thread that died is dropped by the kernel. A CPU whose thread cannot get a port runs without fastmem
   (`fastmem_unavailable`), before any fastmem code of it ran.
10. **Fail-safe.** `configure` proves fault delivery first (`crate_mach::self_test`: a fault in a test window must be
    both redirected and mapped through a fresh exception port; without a debugger, signals are the fallback) and
    reserves the windows; any failure turns fastmem off for the machine (status "off: why"), which then is kegan10:
    plain RAM, no windows, no ports, no fastmem translations. X18 is never used on Apple systems.

## Fastmem during launches (kegan-fmlaunch): lazy per-block promotion, batched fault-around

Both off or neutral by default; numbers in `bench/fmlaunch/RESULTS.md` (rico qemu, fm16k kernel).
- **Lazy per-block promotion** (`CRATE_JIT_FASTMEM_LAZY=N`, `crate_config_set_jit_fastmem_lazy`, default 0 = off):
  every EL0 software-TLB block (and each call return point in it) counts down a u16 slot of `CpuState::hot` at
  entry (`ADD x17, sp, #hi; LDRH; SUB; STRH; CBZ` - no flags, x15/x17 only, the slot from the page offset and first
  words so the code is position independent for pcache). On zero it re-arms; if the running address space is lazily
  promoted (`CpuState::fm_lazy`, kept by the dispatcher and `context_changed`) it first exits with `Exit::Hot`
  before running anything, the dispatcher marks the block's PA hot and its next lookup makes/finds the fastmem
  translation; guarded chains into the page are unchained. Lazy spaces promote at `_AFTER_MS` without the miss gate.
  Pitfalls found: a hot loop entered only through a cold block's return point (plain->plain in-page chain into the
  loop head stays forever) -> count return points; the hot exit must walk when the fetch cache misses (blocks
  reached through the jump cache never fill it), else blocks never become hot and exit every N runs; blocks without
  memory accesses must count too (fastmem blocks are never chained to software-TLB blocks in their page).
  Still +7% instructions and slower under qemu on python import / compute (counting + ~10k extra translations), so
  it stays off.
- **Batched fault-around** (`CRATE_JIT_FASTMEM_BATCH=0` off): the pages a fault maps around its own that are one
  guest page each at contiguous PAs with the same permission are mapped by one host call per run
  (`Fastmem::map_run`; block mappings and pages smaller than a host page keep the per-page path, which records
  them for TLBIs). Totals line: "map calls".
- Safety: both only choose which translation a lookup returns, or map pages the per-page path would map with the
  same checks (point 5 and 1-4 below).

## Demotion of EL0 code that faults its way to the slow path (kegan-fmdemote)

An iPad log (kegan13, Firefox/GNOME scrolling with Venus: "blobs shown in a window of 8192 MiB") showed one CPU with
744672 window faults, 596953 of them sent to the slow path (the other CPUs ~4-6k). Guest memory that is not RAM
(a Venus/virtio-gpu host-visible blob in the GPU window, a device page) mapped into a process can never be mapped
into a window, so every access of fastmem code to it faulted (~12-17 us through the Mach exception port) and went
to its slow path, forever.

Now each fault the handler sends to the slow path is counted against the *block* it came from (fastmem sites carry
the block's guest physical address): a redirect for memory that is not RAM weighs 16, one for anything else that is
not the guest's own fault (a host page that cannot be mapped, a fault the mapping did not cure) weighs 1, the
guest's own faults (its tables refuse the access) nothing. At 4 x 16 (`CRATE_JIT_FASTMEM_DEMOTE=4`, 0: off) the
block is demoted: a per-machine bitmap (by block PA, reset by `configure`) makes `fm_code` pick its software-TLB
translation from the next dispatcher visit on, and its page's code is dropped on every CPU (`Remote::CodePage`,
as for IC IVAU); the page's other blocks get their fastmem translations back. The totals line counts "redirects for
memory that is not RAM" and "blocks demoted".

**Second iPad run (kegan14 = kegan13 + f52f081): the not-RAM rule did not fire** (one CPU 345562 faults, 295414 to
the slow path, "0 redirects for memory that is not RAM"). So every slow-path fault is now counted by reason
(`FmStats::why`: dead window, outside the window, repeat, debug, guest walk not-present / access-flag / permission /
other, global, not RAM, unmappable, map failed) and per block (`RedirectTop`: the 4 blocks with most redirects, their
reasons and last data VA), logged after the totals as "a CPU's slow-path faults by reason: ...; top blocks: ...".
And demotion covers any reason: a block whose redirects hit the *same guest 16 KiB page* 8 times
(`REPEAT_PAGE`) counts one repeat (weight 16), 4 repeats demote it (`_DEMOTE`); not-RAM and dead-window redirects
weigh 16 each; a block's first faults on new pages (demand paging, a COW) weigh nothing. Rico probes (`devmemb
mprot|guard|wp|cow|madv N`, 1 vCPU, fm16k): kegan13 redirects guard 20600 / wp 20564 / cow 20546 / madv 38984 of
~41-78k faults (one per iteration: the window never helps a page the guest keeps protecting); with this 667 / 600 /
1312 / 1573 (1-5 blocks demoted). mprot (RO/RW toggling) has no redirects but maps+unmaps the page every iteration
(41k each) both ways: churn, not slow path.

Rico repro (`bench/fmlaunch`, guest `devmemb c000000 100000`: /dev/mem mapping of a device hole, read in a loop,
fm16k kernel, 1 vCPU): kegan13 101563 faults / 100608 redirects, guest 2.89 s; with demotion 1512 faults, 4
not-RAM redirects, 1 block demoted, guest 1.84 s; pycpu unchanged. Safety: demotion only picks which translation
a lookup returns (point 5 below).

## Knobs

| variable | effect |
|---|---|
| `CRATE_JIT_FASTMEM=1` | on (Linux) |
| `_AFTER_MS` | per-address-space promotion threshold, default 20 |
| `_MAX_MISSES` | (fastmem3) promote or wake only while EL0 lookups leave translated code < N/ms over the last check, default 50; 0: no gate |
| `_MAX_MAPS` | (fastmem3) rest while the space maps > N pages/ms into its window, default 20; 0: never rest |
| `_CHECK_MS` | (fastmem3) length of a check (the space's own run time), default 8 |
| `_REST_MS` | (fastmem3) first rest, doubling per rest up to 32x, halving per good check, default 20 |
| `_HOT` | (fastmem3) lazy mode: fastmem code only in guest code pages a timer kick found N times; default 0 (off) |
| `_AROUND` | fault-around pages, default 16 |
| `_LAZY` | (fmlaunch) lazy per-block promotion after N runs of a block; default 0 (off) |
| `_BATCH=0` | (fmlaunch) map fault-around pages one host call each |
| `_LAZY_FILLS=1` | (fmlaunch, measurements) software-TLB fills map into the window in lazy mode too |
| `_DEMOTE` | demote a block after N not-RAM / dead-window redirects, or N times 8 redirects on one guest page (any reason); default 4; 0: never |
| `_WINDOWS` | windows per CPU, default 8 |
| `_PAGES` | mapped-page budget |
| `_X18=1` | window base in X18 (Linux only) |
| `_MASK=1` | the old aliasing mask; measurements only |
| `CRATE_JIT_STATS=1` | (fastmem3) also prints rests/wakes and ms in the fault handler, maps and unmaps |
| `CRATE_RAM_THP=0` | no THP request for the memfd RAM |
| `CRATE_RAM_PWRITE=1` | load images with `pwrite` even with THP |

## Remaining blockers before shipping

0. **The launch regression: fixed on kegan-fastmem3** (the activity gate at the top of this file); python
   start/import 15–25% slower on kegan-fastmem2, equal within noise on kegan-fastmem3, compute gain kept. The gate's
   thresholds (50 misses/ms, 20 maps/ms, 8 ms checks) were tuned on Linux costs; on iOS, Mach VM costs per page
   differ, so they need a device check.
1. **The iOS port**, per [FASTMEM-IOS.md](FASTMEM-IOS.md): Mach memory entries, thread exception ports under the
   debugger, 16 KiB pages, and a VA budget measured on the iPad. Then a device A/B.
2. **A guest kernel** with user VA ≤ the window: VA_BITS_39 here, and VA_BITS_36 with 16 KiB pages, or a
   `DEFAULT_MAP_WINDOW_64` patch, for iOS.
3. **Promoted processes pay for page changes.** Each mprotect, munmap or fork page change costs syscalls; fmstress with
   promotion at 0 ms ran 2–4x the guest time of kegan9-wip. The 20 ms tier protects short processes only. Long-running
   remap-heavy guests, such as JITs and garbage collectors, need a device check.
