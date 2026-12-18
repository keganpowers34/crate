# fastmem: EL0 guest accesses checked by the host MMU (kegan-fastmem)

Branch `kegan-fastmem` (base kegan8 = 19b2ca4), off by default. Turn it on with `CRATE_JIT_FASTMEM=1` (Linux only).
Commits: f1745c8 (prototype), 8049a58 (memfd hole punching), 8967301 (per-process tiering, fault-around, populated maps),
16f98be (refill the window when the running ASID is invalidated), fa0a604 (load the kernel and initrd with pwrite).
CI support lives on the separate branch `kegan-fastmem-ci`: the arm-bench/arm-prof `kernel` input, custom initrds from the
`fastmem-assets` release, and `ci/fmbench.c`.

## Verdict: **continue** (do not ship as is)

Compute gets much faster: gz 1.6x, py 1.4x guest time on native arm64. Launches do not regress beyond noise, apart from
+50 ms at VM boot, which comes from the Linux memfd RAM backing. Shipping still needs:

1. **The 39-bit guest kernel.** The stock Debian kernel uses 48/52-bit user VAs, so fastmem stays inert on it (it is safe,
   just gives no gain). Moving to the 39-bit kernel means rebuilding the shipped kernel with
   `CONFIG_ARM64_VA_BITS_39`, which also caps a process at 512 GiB of VA.
2. **Address aliasing.** EL0 addresses with bits 39–55 set must fault the way the architecture says; today they reach the
   process's own page with the same low bits. Two open bugs block the fix:
   - strict mode (`_STRICT`, which adds `tst` + `b.ne`) hangs a guest;
   - the guest stress test `fmstress threads` hangs, on kegan8 too.
3. **The iOS port** (see below). Every number here is Linux, signals and memfd; iOS needs Mach exceptions or signals plus
   `vm_remap`, and a device A/B test.

## Numbers (GitHub arm64 runner, native, va39 kernel for all refs, n=5, medians; per repeat = wl2 − wl1)

1 vCPU, run 50220710456 (16f98be). Columns are kegan8 / fastmem / fastmem+X18. Percentages are instruction changes; the
multipliers are guest-time speedups over kegan8.

| per repeat | kegan8 | fastmem | fastmem + X18 base |
|---|---|---|---|
| gz insns / guest s | 3.83G / 0.52 | 2.89G (−25%) / 0.32 (**1.62x**) | 2.64G (−31%) / 0.31 (1.68x) |
| py insns / guest s | 2.99G / 0.41 | 2.16G (−28%) / 0.30 (**1.37x**) | 2.00G (−33%) / 0.28 (1.46x) |
| sha insns / guest s | 1.78G / 0.15 | 1.68G (−6%) / 0.13 | 1.67G (−7%) / 0.14 |

- **sha** runs short processes (about 30 ms each), and most of them finish before the 20 ms promotion threshold. With
  promotion after 0 ms, sha is −21% instead (run 50219899097: −21..−25%), but fork and exec get slower (below).
- **Repeat runs agree.** 50219899097 (8967301) gave gz 1.65x and py 1.33x.
- **4 vCPUs.** Run 50219913520 (8967301, `AFTER_MS=5`) gave gz −27% (1.83x guest) and py −27% (1.34x guest).
- **Fastmem never promoted** (`AFTER_MS=1e6`, so only the memfd RAM and the extra code are in play): gz/py/sha change
  0/−1/+6% in instructions and 1.00x in guest time. Off and unpromoted cost nothing in compute.
- **Hashes.** All output hashes were equal across every tag in every run: mp at 1 and 4 vCPUs, exc, boot, and the custom
  launch suite.

### Launch, fork and exec (1 vCPU; guest seconds have 10 ms resolution)

| | kegan8 | fastmem (20 ms tier) | fastmem never promoted | fastmem promoted at once (old, f1745c8) |
|---|---|---|---|---|
| fork200 guest s (50221812993, n=7) | 0.07 | 0.08 | 0.07 | 0.12 |
| exec100 guest s | 0.12 | 0.13 | 0.13 | 0.22 |
| pipe1000 guest s | 0.03 | 0.03 | 0.03 | 0.03 |
| fork1000 / exec300 / pipe5000 / spawn guest s (50222459526) | 0.13 / 0.16 / 0.06 / 0.16 | 0.13 / 0.17 / 0.07 / 0.16 | 0.14 / 0.16 / 0.06 / 0.15 | — |
| boot wall s (50221805842, n=7) | 0.758 | 0.812 | 0.809 | 0.86 |
| boot BENCH-END uptime s | 0.55 | 0.58 | 0.57 | — |

- **Promoting every process at once regressed launch badly** (first version): fork +0.25 ms per fork and exec +0.9 ms per
  exec. On the runner (`ci/fmbench.c`), the costs of a window page are:

  | operation | cost |
  |---|---|
  | signal round trip | 1.4 µs |
  | mmap of one page | 1.8–2.4 µs |
  | unmap | 3.0 µs |
  | share of clearing a window (one VMA per page) | 3.0–3.7 µs |
  | fault → map → retry | 4 µs |
  | software-TLB fill, for comparison | ~0.15 µs |

  The fix, in 8967301, is tiering. Fastmem code is a separate block mode (bit 3), and an address space gets a window and
  fastmem code only after it has run 20 ms of host time (`CRATE_JIT_FASTMEM_AFTER_MS`). After that change, fork, exec,
  pipe and spawn are equal to kegan8 within the 10 ms resolution.
- **Boot is +50 ms wall** (+0.03 s guest uptime) even with fastmem never promoted. The cause is guest RAM as a
  memfd/shmem: host shmem faults instead of anonymous memory, and fa0a604 (pwrite of the kernel and initrd) did not
  remove it. This cost is Linux-only; iOS would back RAM differently (below). Possible fixes, not tried yet:
  - back RAM with a memfd only when fastmem is on;
  - `MADV_POPULATE_WRITE` of the low RAM;
  - hugetlb / THP shmem.

## Tests

- **Unit tests.** `crate-jit` lib has 82 tests (78 from kegan8 plus 4 new `fastmem_tests`); smoke, shared_code and
  crate-host also run. All pass natively for kegan8, kegan-fastmem, -x18 and -strict (run 50220731827), and under qemu,
  including the fastmem tests with `_X18` and `_STRICT`. The fastmem tests cover:
  - loads, stores, pairs, vectors, groups, exclusives and DC ZVA through the window;
  - guest faults going to the guest;
  - RO→RW and RW→RO changes with a TLBI, and a fork-style ASID flush (write-protect, then refill or downgrade);
  - ASID switches and flushes, 2 MiB blocks, and more than 8 address spaces (eviction);
  - addresses at the window's top edge, past it, wrapped, tagged and high.
- **Guest stress** (`bench/fastmem/fmstress`, initrd `fm-initrd.cpio` in the fastmem-assets release; run 50220731827, 4
  vCPUs, promotion at 0 ms). These pass with fastmem, and their counts match kegan8:
  - `fmmprot200`: mprotect RO/NONE/RW cycling, where stores to RO and NONE pages must fault;
  - `fmremap500`: munmap plus MAP_FIXED, and MADV_DONTNEED; the new zero contents must be seen, never the old;
  - `fmfork50`: copy-on-write in both directions.

  Under qemu at 1 vCPU, `fmmprot50`, `fmremap100` and `fmfork10` pass with fastmem as well.
- **Open bugs from the stress run:**
  - **`fmthreads`** (4 threads read and write while the main thread remaps and mprotects) **hangs on kegan8 as well**, so
    it is either a test bug or a pre-existing engine bug. It is not diagnosed, so fastmem's cross-vCPU TLBI behaviour is
    **not yet proven by a guest test**. The unit tests cover only one vCPU.
  - **`_STRICT=1` hangs a guest.** `fmmprot200` timed out after 1800 s at 4 vCPUs, and a single EL0 load with bit 40 set
    hangs at 1 vCPU under qemu. Root cause not found.
  - **Pre-existing kegan8 bug found: `mmu::walk` ignores TCR_EL1.TBI0.** Linux sets TBI0 for user space, so any EL0 load
    through a tagged pointer gets a translation fault. The guest kernel untags the address, finds the VMA fine and
    retries, forever: the process hangs (`fmstress probe 2`). Fastmem happens to get tags right because the mask drops
    them.
- **`fmedge`** (fastmem): the top-of-space page, the address just past it, and a tagged address all behave correctly.
  Three addresses that should fault instead read the value:

  | address | should | actually |
  |---|---|---|
  | bits 39–55 set | fault | reads the page's value 0x1234 (alias) |
  | kernel-half address at EL0 | fault | reads 0x1234 |
  | the same address − 2^39 | fault | reads 0x1234 |

  This is the aliasing in "Fidelity" below.

## Safety argument (SECURITY.md: a guest never reaches host memory outside its RAM)

1. **The reservation.** Each CPU reserves `nwin × (2^39 + 2 MiB guard)` of host VA as `PROT_NONE`, `MAP_NORESERVE`.
   Pages in a window are only ever:
   - `MAP_FIXED | MAP_SHARED` mappings of the guest RAM memfd, at an offset `pa − region.guest_base` that
     `GuestMemory` checked to lie inside a RAM region (MMIO and other non-RAM PAs are never mapped, so they take the
     slow path); or
   - `PROT_NONE` again, re-reserved with `MAP_FIXED`, never `munmap`.

   Because `MAP_FIXED` replaces atomically, no instant exists in which the range is unmapped, so no other host
   allocation can be placed inside a window. The whole reservation is unmapped only when the CPU is dropped, and
   translated code cannot run after that.
2. **Address formation.** Fastmem code forms exactly these addresses:
   - `fm_base + (va & (2^39−1))` plus an access of at most 64 bytes (`[W, Xc]`, or the host address in `b`);
   - for groups, `W + (anchor & mask) − lo + off` with `lo ≤ off ≤ hi`, where the group span `hi − lo` is less than
     64 KiB and therefore below the 2 MiB guard.

   So every address lies in `[W, W + 2^39 + 2 MiB)`: inside the window or its guard. `fm_base` is written only by Rust
   (`Fastmem::switch` and `tick`), always to the base of a window of this CPU or to the "dead" window, which has no
   pages mapped. With `_X18`, X18 is reloaded from `fm_base` on every entry from Rust and on every return from a Rust
   call (`crate_jit_enter`, `call_rust`).
3. **The SIGSEGV/SIGBUS handler.** It acts only when the fault PC lies in a recorded fastmem site (`fm_sites`) of the
   current CPU's cache and the fault address lies in that CPU's reservation. Otherwise it chains to the previous handler,
   so a host bug still crashes. It either:
   - maps the page after a guest walk at EL0 that allows the access, which is the same check the software TLB fill
     does; or
   - moves the PC to the site's slow stub, which re-executes the guest instruction through the interpreter's checked
     access.
4. **What a window may contain.** Only non-global (user) pages that EL0 may read, mapped writable only if EL0 may write
   them.
   - Kernel and global pages are never mapped, so EL0 code cannot read or write guest kernel memory through a window,
     even via an aliased address.
   - A guest PTE change without a TLBI leaves a stale mapping. That is permitted architecturally, as a TLB may hold it,
     and the mapping is still guest RAM.
   - TLBI by VA, by ASID, VMALLE1 and MMU changes unmap, refill or clear as described in `fastmem.rs`.
   - Balloon or discard punches holes in the memfd, so windows read zeros and never another file's pages.
5. **Fidelity, not host safety.** In the default (non-strict) mode, an EL0 address with any of bits 39–55 set aliases to
   the low 39 bits instead of taking a translation fault. It reaches only the same process's own user pages, so it
   breaks neither host nor guest-kernel isolation. It is an architectural deviation, however: a program relying on
   SIGSEGV for such pointers behaves differently. `_STRICT` (`tst va, #0x00ffff8000000000` + `b.ne slow`) closes the
   hole but is currently buggy (hang). It must be fixed before shipping.

## What the iOS port needs

- **Guest kernel.** The VA_BITS_39 rebuild. Alternatively, keep 48-bit and add a range check, using a 2^47 window, which
  iOS will not give.
- **Host VA.** 8 windows × 512 GiB per vCPU is about 4 TiB per vCPU, which needs the extended virtual addressing
  entitlement (`com.apple.developer.kernel.extended-virtual-addressing`). Without it, iOS processes get roughly 8–64 GiB
  of VA. Options:
  - 1 window per vCPU (rebuilt on switch), plus a 39→36-bit trick: make the guest kernel use a 36-bit user VA (64 GiB),
    patching `TASK_SIZE` or using `mmap_min/max`;
  - or windows shared by all vCPUs, one per address space.
- **Mapping guest RAM pages.**
  - There is no memfd. Use `vm_remap(mach_task_self(), &dst, 4096, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, task, src, FALSE /*share*/, &cur, &max, VM_INHERIT_NONE)`
    from the RAM allocation, or `mach_make_memory_entry_64` once with `vm_map` per page.
  - The host page is 16 KiB on iOS (the guest's is 4 KiB). Either the guest runs 16 KiB pages (`ARM64_16K_PAGES`,
    which goes well with VA_BITS 36 or 47), or 4 KiB guest pages whose 16 KiB host page is not uniformly mapped must
    stay on the slow path. That needs a host-granule check at map time: map only when the four guest pages of a host
    page are contiguous in PA with equal permissions.
- **Fault delivery.** When a debugger is attached (needed for JIT on iOS without TXM tricks), EXC_BAD_ACCESS goes to the
  debugger's Mach exception port first. Install a Mach exception handler thread on the task port (`task_set_exception_ports`
  with `EXC_MASK_BAD_ACCESS`, `EXCEPTION_STATE_IDENTITY`, `ARM_THREAD_STATE64`) and edit the PC there. That is also
  faster than signals. The handler must get the faulting vCPU from the thread's state, not from a TLS read in a signal
  context.
- **X18.** It is reserved on Darwin. Keep the base in `CpuState` (the default variant, about 3% fewer gains than X18) or
  give up one of X15–X17.
- **Fault costs.** Measure the per-page costs on device (the fmbench equivalent). The 20 ms tier exists because Linux
  mmap, munmap and signal costs are 10–25x a software-TLB fill; Mach may differ.
- **JIT memory.** Windows are data, not code, so they need no MAP_JIT and no W^X. Nothing else changes.

## Next steps if continued

1. Fix the strict-mode hang and make strict the default. It costs 2 instructions per access; measure it.
2. Fix the kegan8 TBI walk bug, separately and on its own merits.
3. Diagnose the `fmthreads` hang (it happens on kegan8 too).
4. Add a cross-vCPU TLBI guest test.
5. Cut the Linux boot cost of memfd RAM.
6. Build an iOS spike: `vm_remap`, a Mach exception handler, a 16 KiB page decision, and VA budget numbers.
