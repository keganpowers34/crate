# Software memory checks: what is left, and what it would take to remove them

Measured on rico (qemu-user instruction counts, kegan8 = 19b2ca4, 1 vCPU, per repeat = run(wl2) - run(wl1),
classes from `bench/mp/mp_prof_report.py`). Not device timings.

## Where the checks stand

Every EL0 load/store (or group of them off one base, see `translate::Group`) runs

```
add   c, va, #size-1          // only when the access may cross a page
ubfx  b, c, #12, #15          // TLB index
sub   b, sp, b, uxtx #4       // entry address (near table: EL0 loads)
  (add b, sp, b, uxtx #4 ; sub b, b, #below, lsl #12 for the other tables: EL0 stores, EL1)
ldp   c, b, [b, #-16]         // tag, delta
sub   c, c, va, lsr #12       // tag compare
cbnz  c, slow
ldr   rt, [va, b]             // the access
```

| per repeat | translated insns | TLB-check classes (ubfx, table address, far table, ldp, compare, cbnz, crossing/address add) | checks |
|---|---|---|---|
| gzip -6 + gunzip 4 MB | 3.94G | 1.70G (43%) | ~270M, 6.3 insns each |
| python cpu | 3.26G | 1.36G (42%) | ~202M, 6.7 insns each |
| busybox sha256 (per pass) | 0.42G | 0.12G (28%) | ~19M |

The sequence is at its floor for a direct-mapped software TLB: one index op, one address op, one pair load,
one compare, one branch; the crossing add is needed because an access that crosses a page must not use the
first page's delta (the next guest page is generally not the next host page).

## Page locality across executions (measured, native guest run)

`tools/qemu-plugins/sitepage.c` (qemu plugin) records, for each load/store, whether it touched the same 4 KiB page as
(a) the previous execution of the same instruction (a per-site page cache) and (b) the previous access through the
same base register (a per-register cache):

| program | loads: same page as site's last / reg's last | stores: site / reg |
|---|---|---|
| gzip -6 (4 MB) | 83.3% / 70.4% | 93.5% / 69.7% |
| python3 pycpu.py 1 | 89.0% / 54.4% | 87.3% / 76.6% |
| busybox sha256sum | 99.3% / 97.0% | 99.99% / 99.99% |

gzip's hottest loads (longest_match: `prev[cur_match & WMASK]`, `window[...]`) index 64 KiB tables at random and hit
their last page only ~69% of the time.

## Designs considered (none built: each is a net loss or within noise by this model)

1. **Per-site page cache in the state** (each check site owns a slot {page, delta}; hit path `ldp; sub; cbnz`).
   The hit path drops only the index and table-address ops (~2 of 6.5 insns: the crossing case needs a second
   compare, e.g. slot holds 2*page and both `va>>12` and `(va+size-1)>>12` are subtracted). A miss pays the wasted
   slot test, the full check, the fill (`lsr`, `stp`) and two branches: ~+8.6 insns. Break-even hit rate ~81%:
   gzip (83%) ~0, python (89%) ~+0.7 insns/check = ~4% of translated code at best. Also, LDP reaches only
   -512..+504 from SP, where the near TLB and the guest registers already sit: slots need a state re-layout or two
   LDRs (+1 insn on the hit path, which makes it a loss everywhere).
2. **Loop-carried proofs in host registers** (a self-loop keeps {page, delta} of a base register live across the
   back edge; per-iteration check `sub; cbnz`). Saves ~4 insns per check, but needs 2 host registers per proven
   base plus scratch; only X15..X17 are free at block level (X18 is the platform register) and groups already pin
   one. And gzip's hot loops index random pages (69%), python's hot code is the interpreter's indirect dispatch,
   not self-loops. Estimated reach < 5%.
3. **Per-register cache** (slot per guest base register): lower hit rates than per-site (54-70% on loads).
4. **One table for EL0 loads and stores** (the far-table op, 1.5% gzip / 2.4% python): needs 32-byte entries or a
   shift of 5, which `SUB (extended register)` with SP cannot do; loads would pay for it.

Better grouping inside basic blocks was measured earlier at <= ~10% of checks (bench/mp/RESULTS.md).

## What a ~1.5x single-core gain would need: host-MMU ("fastmem") EL0 accesses

1.5x on gzip per repeat = -1.28G of 3.85G; the whole check machinery is 1.70G. Only taking the table lookup out of
the access path gets there: let the host MMU do the guest's EL0 translation.

- Reserve one host window W covering the guest's whole user (TTBR0) range; the access becomes
  `and/ubfx a, va, #0, #VA_BITS` (or nothing, with a guarded window) + `ldr rt, [xW, a]`, xW a pinned host register
  (one of X15..X17 given up for good). ~1-2 insns instead of ~7.
- Guest pages are mapped into W at fill time (Linux: memfd RAM + `mmap(MAP_FIXED|MAP_SHARED)`; iOS: a memory entry
  for guest RAM + `mach_vm_map`/`mach_vm_remap`), read-only unless the PTE allows writes and the page is dirty.
  Unmapped/forbidden pages are PROT_NONE: the access faults, a SIGSEGV/SIGBUS (Mach exception) handler maps the
  host PC to its site (word, guest PC, register cache) and runs today's slow path, then resumes.
- TLBI / ASID switch / MMU off: unmap what the window holds for the invalidated range (keep a list of mapped pages,
  one window per recent ASID if VA allows).
- Isolation: W only ever maps guest RAM; the mask keeps every address inside W, so host memory outside guest RAM
  stays unreachable (SECURITY.md).

Blockers to check first, on the iPad, before writing any of it:
1. VA: Debian's arm64 kernel uses 48-bit VA (user mappings near 2^48 -> a 256 TiB window). Needs either a guest
   kernel with `CONFIG_ARM64_VA_BITS_39` (512 GiB user space; the images are built in oneamendez/arm64-desktop-images)
   or two windows + a range check (~3-4 insns/access, about half the gain). And iOS must allow reserving that much:
   test `mmap(PROT_NONE, 512 GiB)` with the extended-virtual-addressing entitlement.
2. Faults inside JIT code on iOS while a debugger is attached (how JIT is enabled): EXC_BAD_ACCESS goes to the
   debugger first. If it cannot be passed back cheaply, fastmem is not viable on device.
3. Fill cost: a map syscall per first touch of a page (~1-2 us) vs ~0.1 us now: exec/fork-heavy work (spawn, boot)
   would slow down; needs measuring against the per-access win.
