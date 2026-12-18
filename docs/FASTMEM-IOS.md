# fastmem on iOS: feasibility and port plan (not built, no device tested)

Status: nothing below has run on a device. On Linux, `kegan-fastmem2` works. With fastmem off, the iOS build still
compiles (`cargo check --target aarch64-apple-ios -p crate-ffi`). `Fastmem::new` returns `None` off Linux, so the iOS
app behaves as before. This note lists what the iOS port needs, with the code it would add, the open questions, and how
to answer each one on the iPad (iPad Air M3, iPadOS 27, SideStore, JIT through StikJIT).

## 1. What changes and what stays

| piece | Linux (today) | iOS (to build) |
|---|---|---|
| guest RAM | memfd + `MAP_SHARED` (`MemfdRam`) | a named Mach memory entry, mapped with `vm_map` (`MachRam`) |
| window pages | `mmap(MAP_FIXED\|MAP_SHARED, memfd, off)` | `vm_map(..., VM_FLAGS_FIXED\|VM_FLAGS_OVERWRITE, entry, off, FALSE, ...)` |
| re-reserve (unmap) | `mmap(PROT_NONE, MAP_FIXED\|MAP_ANON)` | `vm_map` of `MEMORY_OBJECT_NULL` with `VM_PROT_NONE`, `VM_FLAGS_FIXED\|VM_FLAGS_OVERWRITE` (atomic, as on Linux) |
| fault delivery | SIGSEGV/SIGBUS handler | Mach exception port per vCPU thread (`thread_set_exception_ports`), with a signal handler as the fallback |
| host page | 4 KiB | **16 KiB**: either guest 16 KiB pages, or map only uniform 16 KiB groups |
| window size | 2^39 (guest VA_BITS_39) | 2^36 or less, set at run time (`WIN_BITS`) |
| window base | `CpuState::fm_base` (or X18) | `CpuState::fm_base` only: X18 is reserved on Darwin |
| translated access | `lsr #WIN_BITS; cbnz slow; ldr [W, va]` | the same, with `WIN_BITS` from the VA budget |

Nothing changes in translated code apart from `WIN_BITS` becoming a run-time value. It is already the LSR immediate,
so the code shape stays fixed and pcache stays valid, because the fingerprint covers the `CRATE_JIT_*` settings. The
range check (`lsr`+`cbnz`) is what makes a smaller window correct: any address at or above `2^WIN_BITS` takes the slow
path.

## 2. Guest RAM and window pages (Mach VM)

iOS has no memfd, and `shm_open` is reported to fail inside the app sandbox (unverified). A named Mach memory entry
can be mapped any number of times. DolphiniOS's `MemArenaDarwin` does the same thing for its fastmem arena.

```rust
// crates/crate-host/src/ram.rs (iOS/macOS), sketch. FFI from <mach/mach.h>,
// <mach/vm_map.h>, <mach/memory_entry.h>.
extern "C" {
    fn mach_task_self() -> u32;
    fn mach_make_memory_entry_64(task: u32, size: *mut u64, offset: u64, perm: i32,
                                 handle: *mut u32, parent: u32) -> i32;
    fn vm_map(task: u32, addr: *mut usize, size: usize, mask: usize, flags: i32,
              object: u32, offset: u64, copy: i32, cur: i32, max: i32, inherit: u32) -> i32;
    fn vm_deallocate(task: u32, addr: usize, size: usize) -> i32;
}
const VM_PROT_RW: i32 = 1 | 2;
const MAP_MEM_NAMED_CREATE: i32 = 0x020000;
const VM_FLAGS_FIXED: i32 = 0;
const VM_FLAGS_ANYWHERE: i32 = 1;
const VM_FLAGS_OVERWRITE: i32 = 0x4000;
const VM_INHERIT_NONE: u32 = 2;

pub struct MachRam { ptr: *mut u8, len: usize, entry: u32 }

impl MachRam {
    pub fn new(len: usize) -> Result<Self> {
        let mut size = len as u64;
        let mut entry = 0;
        // A named, purgeable-free anonymous object of `len` bytes.
        let kr = unsafe { mach_make_memory_entry_64(mach_task_self(), &mut size, 0,
                              MAP_MEM_NAMED_CREATE | VM_PROT_RW, &mut entry, 0) };
        if kr != 0 { return Err(Error::NoMemory(format!("memory entry: {kr}"))); }
        let mut at = 0usize;
        let kr = unsafe { vm_map(mach_task_self(), &mut at, len, 0, VM_FLAGS_ANYWHERE,
                                 entry, 0, 0 /*share*/, VM_PROT_RW, VM_PROT_RW, VM_INHERIT_NONE) };
        if kr != 0 { return Err(Error::NoMemory(format!("vm_map RAM: {kr}"))); }
        Ok(MachRam { ptr: at as *mut u8, len, entry })
    }
}
// RamBlock::map_fd() becomes a platform handle: Some(Handle::MachEntry(entry, 0)).
// discard(): madvise(MADV_FREE_REUSABLE) on the main mapping frees the pages for
// every mapping of the entry (to check on device: the window mappings must then
// read zeros or the guest's new data, never stale pages).

// fastmem.rs: Fastmem::map on Darwin.
unsafe fn map_page(at: usize, entry: u32, off: u64, page: usize, writable: bool) -> bool {
    let mut a = at;
    let prot = if writable { VM_PROT_RW } else { 1 };
    vm_map(mach_task_self(), &mut a, page, 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
           entry, off, 0, prot, VM_PROT_RW, VM_INHERIT_NONE) == 0
}
// reserve(): vm_map(.., VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, MACH_PORT_NULL (0), 0,
// FALSE, VM_PROT_NONE, VM_PROT_NONE, ..). It replaces the range in one call, as
// MAP_FIXED does, so no instant leaves the range free for another allocation.
// (vm_remap(task, &dst, len, 0, FIXED|OVERWRITE, task, ram_ptr + off, FALSE, ..)
// is the alternative if memory entries misbehave.)
```

Safety is the same as on Linux. Only pages of the RAM entry, at offsets inside a RAM region, ever go into a window.
Everything else is `VM_PROT_NONE`, and the address check bounds every access to the window plus its guard.

## 3. 16 KiB host pages

A window page is 16 KiB on iOS, so it can only be mapped when all four 4 KiB guest pages it covers:
- map to one 16 KiB-aligned, physically contiguous stretch of guest RAM;
- have the same permissions; and
- are all non-global user pages.

Linux's 4 KiB allocator rarely produces this, so most pages would take the slow path. Worse, such an access would fault
every time (signal or exception round trip, about 4 µs, where the software TLB takes 0.15 µs). Options, best first:

1. **Guest kernel with 16 KiB pages** (`CONFIG_ARM64_16K_PAGES`, `CONFIG_ARM64_VA_BITS_36` (64 GiB user space) or 47).
   Every guest page is then a host page. Debian arm64 user space runs on 16 KiB kernels; Asahi Linux ships them. A few
   programs that hard-code 4 KiB pages misbehave (old jemalloc builds, some JITs). Shipping this means a second kernel
   image and an A/B test of compatibility.
2. 4 KiB guest pages plus multi-size THP in the guest (`/sys/kernel/mm/transparent_hugepage/hugepages-16kB/enabled = always`,
   Linux 6.8+). Anonymous memory then comes in 16 KiB folios. Map a window page only when the four pages are uniform; for
   the rest, mark the host page "slow" so the translated code stops faulting on it. This needs a per-page "never map" set,
   and a fault there should not repeat: the handler would patch the site to its slow path. Page-cache folios (libraries)
   depend on the filesystem. This option is more code and gives less.

Recommendation: option 1, decided by a device test. The window code needs `PAGE` = 16 KiB for the host and the guest
granule check (`ttbr0_page_shift == 14`); `va_ok` turns fastmem off for a 4 KiB guest.

## 4. How much address space: windows

Each address space needs a window of `2^WIN_BITS` bytes plus a 2 MiB guard. The Linux build gives each vCPU 8 windows
of 2^39, which is 4 TiB per vCPU. iOS will not give that.

- Without `com.apple.developer.kernel.extended-virtual-addressing`, an app's VA is small. Apple does not document the
  number; reports range from about 8 to 16 GiB, depending on the device.
- With the entitlement it is much larger (tens of GiB or more). It is still undocumented, so measure it.
- SideStore can only sign an entitlement that the App ID allows. A free developer account must be able to add the
  "Extended Virtual Addressing" capability to the App ID. Check this on the installed app: run `ldid -e` on the IPA, or
  read `SecTaskCopyValueForEntitlement` at run time and log it.

A probe to run on the iPad at app start, logged by the app:

```rust
/// The largest PROT_NONE reservation the process gets now (binary search).
fn va_budget() -> usize {
    let (mut lo, mut hi) = (0usize, 1usize << 46);
    while hi - lo > 1 << 30 {
        let mid = (lo + hi) / 2;
        let p = unsafe { libc::mmap(std::ptr::null_mut(), mid, libc::PROT_NONE,
                                    libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
        if p == libc::MAP_FAILED { hi = mid } else { unsafe { libc::munmap(p, mid) }; lo = mid }
    }
    lo
}
```

The plan derived from the budget `B` (keep a quarter of it free for the app):

| budget `B` | layout |
|---|---|
| ≥ 8 × 4 × 2^36 (≥ 2 TiB) | as on Linux, `WIN_BITS` = 36 (16 KiB guest, VA_BITS_36), 8 windows per vCPU |
| ≥ 64 GiB | `WIN_BITS` = 36, 1 window per vCPU, cleared on every switch (expensive: the 20 ms tier keeps only long-running processes in it) |
| ~ 16 GiB | `WIN_BITS` = 33 or 34, with the guest's user mappings kept below 2^WIN_BITS (next point) |
| < 8 GiB | off |

**Smaller window, same guest page size.** The address check already sends every address at or above `2^WIN_BITS` to the
slow path, so the window can be smaller than the guest's VA range. It only pays off if processes live below
`2^WIN_BITS`. Linux places `mmap_base` and the stack at the top of the user range, so a guest kernel patch is needed:
lower `DEFAULT_MAP_WINDOW_64` in `arch/arm64/include/asm/processor.h`. Linux already uses it for 52-bit VA kernels to
keep user mappings below 2^48 unless a program asks for more. This one-line change, `#define DEFAULT_MAP_WINDOW_64
(UL(1) << 34)`, puts the stack, `mmap_base` and heaps below 16 GiB. Programs that pass high hint addresses still work;
those mappings just take the slow path.

**Windows shared by vCPUs** (later): one window per address space for all vCPUs, instead of one per (vCPU, address
space), divides the VA by the vCPU count. A TLBI then unmaps once for everyone, which is simpler than the per-vCPU queue
in `smp.rs`. The fault handler must take a lock, and a page mapped for one vCPU becomes visible to all, which a TLB
shared by all CPUs is allowed to do.

## 5. Fault delivery when a debugger is attached

On iPadOS 27 with StikJIT, JIT on newer devices (TXM) works by keeping the debugger attached. A debugged process's
`EXC_BAD_ACCESS` goes to the debugger's task exception port before it becomes a signal. Every window fault (thousands
per second while pages map in) would stop the app in the debugger, or the debugger would turn it into a crash. Thread
exception ports come before task ports, so each vCPU thread installs its own. They then win over the debugger's task
port, and only faults that are not ours reach it.

```rust
// Once per vCPU thread, before it first runs translated code:
let mut port = 0;
mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &mut port);
mach_port_insert_right(mach_task_self(), port, port, MACH_MSG_TYPE_MAKE_SEND);
thread_set_exception_ports(mach_thread_self(), EXC_MASK_BAD_ACCESS, port,
    (EXCEPTION_STATE | MACH_EXCEPTION_CODES) as i32, ARM_THREAD_STATE64);
// One server thread for all vCPUs (a port set), looping:
//   mach_msg(&mut req.head, MACH_RCV_MSG, 0, size_of::<Req>(), set, 0, 0);
//   req.head.msgh_id == 2406 (mach_exception_raise_state), codes[0] = KERN_*,
//   codes[1] = the fault address; new_state = old_state (ARM_THREAD_STATE64:
//   x[29], fp, lr, sp, pc, cpsr).
//   The faulting thread is suspended meanwhile, so the handler works on its Cpu
//   as the signal handler does.
//   Which vCPU: translated code's SP is the vCPU's CpuState (as the signal
//   handler relies on); take it from state.__sp, check it against the
//   registered CpuStates, and get the Cpu from CpuState::cpu_ptr. No TLS.
//   match cpu.fastmem_fault(state.__pc, codes[1]) {
//       Some(to) => { new_state.__pc = to; reply RetCode = KERN_SUCCESS }
//       None => reply KERN_FAILURE   // not ours: the debugger's / the crash
//   }
//   mach_msg(&mut reply.head, MACH_SEND_MSG, size_of::<Reply>(), 0, 0, 0, 0);
```

- Request and reply layouts are the MIG ones for `mach_exception_raise_state` (`mach_exc.defs`; Dolphin's `MemTools.cpp`
  writes them out by hand). Arm64e PAC: `__pc` in the thread state is a signed pointer on arm64e. crate is arm64 (not
  arm64e), where it is plain. Use `arm_thread_state64_get_pc` and `arm_thread_state64_set_pc_fptr` to be safe.
- When no debugger is attached (older JIT methods, macOS), the existing signal handler works as is. Darwin reports a
  `PROT_NONE` page as `SIGBUS` and an unmapped one as `SIGSEGV`, and both are handled. The ucontext fields are
  `uc_mcontext->__ss.__pc` and `__es.__far`.
- Cost: a Mach exception round trip is a few microseconds, and it may be more than a signal. The 20 ms tier and
  fault-around (16 pages) keep the count low. Measure it on the device: port `ci/fmbench.c` (signal or exception round
  trip, map a page, unmap, a full fault). Re-tune `CRATE_JIT_FASTMEM_AFTER_MS` from the numbers; it exists because
  Linux's per-page costs are 10–25x a software-TLB fill.

## 6. Order of work for a first iPad test build

1. Probe build (no fastmem): log `va_budget()`, the entitlements, and the exception round trip plus the
   map/unmap/fault costs (fmbench port).
2. `MachRam` + `Fastmem` on Darwin, behind `CRATE_JIT_FASTMEM=1` (or a config flag in `crate-ffi`), with `WIN_BITS` and
   the window count from the budget table.
3. A guest kernel: 16 KiB pages, VA_BITS_36, or the 4 KiB `DEFAULT_MAP_WINDOW_64` patch for a smaller window.
4. On device: run fmstress (switch, threads, mprot, remap, fork, edge, probe) at 1 and 4 vCPUs, then
   `crate-bench.sh` A/B against the current build (gzip and python per repeat; the expectation from Linux is 1.4–1.8x
   guest time), plus launch timings.

## 7. Risks

- **The VA budget may be too small even with the entitlement.** Then fastmem is limited to one small window per vCPU,
  and only long-running processes benefit.
- **16 KiB guest pages** are a user-visible change, so a compatibility test is needed.
- **The debugger-attached exception path is unverified.** StikJIT's TXM flow might itself depend on exception ports
  (it handles BRK-based JIT requests). Check that a thread-level `EXC_MASK_BAD_ACCESS` port does not interfere with its
  `EXC_BREAKPOINT` handling. The masks are disjoint, so it should not.
- **Memory accounting.** Pages mapped twice count once (shared object), but jetsam's footprint counting for
  memory-entry-backed RAM must be checked against the current anonymous RAM on device.
