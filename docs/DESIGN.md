# Design

How the pieces in [PLAN.md](PLAN.md)'s diagram meet in code, as of
milestones 3 to 5 and the translator work of milestone 6.

## The board and the CPU backend

A machine builds a `Board` (crate-core): guest RAM, an MMIO bus, the
interrupt controller, each CPU's MPIDR, where the boot CPU starts, PSCI, and
the run state. A CPU backend implements `CpuBackend::run(&Board)` and returns
when the machine stops. Neither side knows how the other is built: crate-virt
never names hvf, and crate-hvf never names a device.

What a backend needs from the interrupt controller is `CpuInterrupts`: whether
each CPU's IRQ and FIQ signals are asserted, and reads and writes of the
system registers the controller owns. The controller calls back through
`CpuWaker` when a CPU should look again; the backend decides what that means
(hvf: leave guest code with `hv_vcpus_exit`, or wake a CPU sleeping in WFI).

PSCI is one model in crate-core that every backend calls with x0 to x3. CPU_ON
hands an entry point to the CPU's thread, which waits in `Psci::wait_for_on`;
SYSTEM_OFF and SYSTEM_RESET stop the machine.

## Devices

A device is an `MmioDevice` (a register window: reads and writes of 1, 2, 4
or 8 bytes at an offset) put on the bus at an address, plus an `IrqLine` into
the interrupt controller. Devices hold their own locks, since any vCPU thread
may reach them. Adding one is: implement `MmioDevice`, insert it on the bus,
and describe it to the guest (for virt, a device-tree node). Host resources
come through traits too: `BlockBackend` for storage, `NetBackend` and
`FrameSink` for Ethernet frames, plain callbacks for console output.

Lines are levels. A device holds its line high while it wants attention;
edge-triggered inputs are the interrupt controller's concern.

## The GICv3

crate emulates the whole GICv3 itself rather than using the Hypervisor
framework's GIC (`hv_gic_create`), because the translator needs the same
model and hvf is the reference the translator is tested against.

- A single security state (GICD_CTLR.DS = 1), affinity routing always on, no
  LPIs and no ITS. virtio-mmio interrupts are wires, so nothing needs MSIs yet.
- The CPU interface is the ICC_* system registers. On hvf they trap to the
  host (exception class 0x18) and go to `CpuInterrupts::read_sysreg` and
  `write_sysreg`; the translator will call the same functions.
- Five priority bits and preemption on all of them, which is what the
  smallest binary point gives. A larger binary point is stored and otherwise
  ignored; Linux never sets one.
- One lock over the whole controller. Before every guest entry hvf asks it
  for the CPU's IRQ level, which scans the private interrupts and the SPIs
  routed to that CPU; with 96 interrupts that is cheap next to an exit, and a
  cached per-CPU summary is the obvious step when it is not.

## Timers on hvf

The virtual timer runs in hardware. When it fires the framework exits with
`VTIMER_ACTIVATED` and masks it; crate raises PPI 11 (INTID 27) and, before
each later entry, checks the timer's condition from CNTV_CTL_EL0 and
CNTV_CVAL_EL0 against the counter. Once the guest has re-armed or masked it,
the line drops and the timer is unmasked. A WFI sleeps on a condition variable
until an interrupt is signalled or the timer's deadline, so an idle guest
costs nothing on the host.

## virtio

Devices (`VirtioDevice`: block, net, console) are split from their transport.
The transport is virtio-mmio, version 2: no PCI configuration space, BARs or
MSI to emulate, and Linux finds each device from one device-tree node. Debian's
kernel has virtio_mmio as a module, which its initramfs loads; PCIe can come
later as a second transport over the same devices, when a GPU's BARs or a
guest that only knows PCI needs it.

Queues run where the work starts: on the vCPU that notified the queue (block
requests, transmitted frames, console output), or on a backend's thread for
traffic from outside (received frames, console input). Everything in a queue
is guest-controlled and checked: indices, lengths, chain loops, indirect
tables.

Block requests read and write guest memory in place with `pread`/`pwrite` on
the vCPU that submitted them. Network frames go to libslirp, which runs on its
own thread because it is not thread-safe; frames the guest has posted no
buffers for wait in a small backlog. No offloads are offered yet, so TCP
moves about 20 MB/s. Every host socket libslirp makes is set SO_NOSIGPIPE on
Apple systems as it is registered, so writing to a forwarded connection whose
other end has gone fails with EPIPE rather than raising SIGPIPE, which there
goes to the whole process: an app embedding crate need not ignore it.

### Memory: the balloon

Guest RAM is one anonymous private mapping (`crate-host::ram`): a page costs
the host nothing until the guest touches it. A Linux guest touches all of its
RAM in time (page cache, short-lived processes) and never says when it frees
a page, so without help the host's footprint only grows, to the VM's whole
size plus the JIT region and the GPU's buffers; on iOS that is what gets the
app killed. **virtio-balloon** (`virtio::balloon`, last virtio slot, on by
default through the C API, `--balloon` in crate-run) gives memory back:

- *Free page reporting* (`VIRTIO_BALLOON_F_REPORTING`): Linux hands the
  device free blocks of at least 2 MiB (`page_reporting_order`, pageblock
  order on 4 KiB pages) about 2 s after they come free; the device releases
  them and completes the buffer, and the guest keeps using them as it likes.
- *Inflating*: the host sets `num_pages` (`BalloonControl::set_target`,
  `crate_machine_set_balloon_target`); the driver takes that many 4 KiB pages
  out of use, dropping cache to find them, and lists them on the inflate
  queue. A host page larger than 4 KiB (16 KiB on Apple silicon) is released
  once every 4 KiB page in it is in the balloon. `VIRTIO_BALLOON_F_DEFLATE_ON_OOM`
  lets the guest take pages back rather than kill a process.

Releasing is `GuestMemory::discard` -> `RamBlock::discard`: whole host pages
only, inside one RAM region, every guest address and length checked.
`MADV_DONTNEED` on Linux; `MADV_FREE_REUSABLE` on Darwin, where DONTNEED
leaves pages in `phys_footprint` (what jetsam reads). Nothing is unmapped, so
the CPUs, the translator's host pointers and devices reach a released page as
before and it simply faults back in, zeroed or with old bytes; a free page's
contents mean nothing to the guest. `MUST_TELL_HOST` and `PAGE_POISON` are not
offered: a guest that poisons or zeroes free pages (page_poison=1,
init_on_free=1) turns reporting off by itself. Queue order is inflate,
deflate, reporting (statsq and free_page_vq are never offered, and queues of
features that are off take no number).

## The GPU, the display and input

**virtio-gpu** (crate-devices, `virtio::gpu`) has one scanout. Every command
runs on the device's own thread, `crate-gpu`: a vCPU's notify only wakes it,
and the thread owns the 3D renderer, since a GL context is current on one
thread at a time. 2D resources are the device's: their pixels live in host
memory, filled from the guest's backing by TRANSFER_TO_HOST_2D. 3D resources
are the renderer's (`crate_core::gpu::Renderer`, virglrenderer in practice):
capability sets, contexts, 3D resources, transfers and command submission go
to it. A command with a fence is answered when the renderer retires its fence;
with a renderer every fence goes through it, because Linux takes an answered
fence as every earlier one done. Fences are polled every half millisecond while
some are outstanding, and not at all otherwise. No blob resources yet.

**Modes** are a list the app gives, preferred first: GET_DISPLAY_INFO reports
the first, and the EDID (VESA E-EDID 1.4) carries each as a detailed timing
with CVT timings at 60 Hz (reduced blanking when the CRT timing's clock is too
fast for a descriptor), three in the base block beside a monitor name and six
in each CTA-861 extension block. Linux lists exactly those modes, and the guest
changes between them itself. The app can offer new ones while it runs (a phone
rotating or folding), and they arrive as the display unplugged and plugged back
in, because a compositor reads a connector's modes when it connects and not
again while it stays connected (labwc on wlroots 0.18 keeps the old list). The
scanout reads as disabled, with no EDID, and a display event is raised; once
the guest has read that and turned the scanout off, or after a second if it
does not, the display comes back with the new modes and a second event. Each
compositor then makes a new output at the new preferred mode, with nothing to
install in the guest. Modes that arrive while the display is out replace the
ones it comes back with, and the same modes again change nothing. A second
event raised before the guest clears the first waits for the clear, which
would otherwise take both.

**Frames** go to a `DisplaySink` as R, G, B, A, with the cursor drawn in (from
UPDATE_CURSOR's resource; the fourth byte is read as alpha even when the
resource says X, because Linux makes every dumb buffer XRGB). A
RESOURCE_FLUSH updates the device's copy of the screen in the flushed
rectangle only, so a blinking cursor costs a few pixels; for a 3D resource that
is a GL readback. Nothing is read back while the sink is not active: the
device remembers the screen is stale and reads it whole at the next flush or
when a viewer asks (`DisplayControl::refresh`).

**virglrenderer** (crate-host, `virgl`) is loaded with dlopen when a machine
asks for 3D, as is the EGL it runs on, so crate builds and runs without them
and a GPU that cannot start is 2D. The contexts are crate's own, through
virglrenderer's callbacks: ANGLE's display on Vulkan unless told otherwise
(OpenGL ES 3.1 for the guest; Metal stops at 3.0 and the guest at 2.0),
surfaceless contexts, every one sharing with a primary context. A scanout is
read back by attaching the resource's texture to a framebuffer of the primary
context and `glReadPixels` as RGBA (OpenGL ES cannot read BGRA). Two things
virglrenderer needs from its host that its header does not say: whatever
context was current goes back after a readback and after creating a guest
context, because virglrenderer makes the new context current to set it up yet
believes the earlier one still is; and its `virgl_box` is taken to be the
virtio box (six 32-bit fields). `CRATE_GL_DEBUG=1` makes debug contexts and
logs ANGLE's own messages, which name the failing call. Once started,
virglrenderer stays for the life of the process:
`virgl_renderer_cleanup` waits for the thread of its render server, which the
build crate uses starts even without venus and never finishes. A freed machine
resets the renderer and releases its context, and the next one takes it up on
its own GPU thread.

**virtio-input** devices are a keyboard (every key code from KEY_ESC to
KEY_MICMUTE, with EV_REP so the guest repeats held keys) and a tablet (ABS_X
and ABS_Y from 0 to 32767, BTN_LEFT, BTN_RIGHT, BTN_MIDDLE, REL_WHEEL and
REL_HWHEEL), each its own device on virtio-mmio. Events the guest has posted
no buffers for wait in a backlog of 1024.

**The VNC server** (crate-vnc) is a `DisplaySink` that keeps a copy of the
screen and, per client, the part that changed since it was last sent. RFB 3.8
(3.3 and 3.7 too), security None, Raw in any true-colour format the client
sets, DesktopSize when the screen changes size. It is active only while a
client is connected; the first client's answers wait up to half a second for
the whole frame the server asks for. Each client has a thread reading its
messages and one sending updates. Keysyms become the Linux key codes of a US
keyboard, with Shift pressed around a symbol that needs it when the client
holds none (some clients send capitals without Shift); RFB's wheel buttons scroll.

## The virt memory map

    0x0800_0000  GICv3 distributor, 64 KiB
    0x0810_0000  GICv3 redistributors, 128 KiB per CPU, up to 32 CPUs
    0x0900_0000  PL011 UART                       SPI 1
    0x0901_0000  PL031 RTC                        SPI 2
    0x0a00_0000  virtio-mmio, 0x200 apart, 32     SPI 16 onwards
    0x4000_0000  RAM, up to the end of a 36-bit address space

The kernel goes at the start of RAM, the device tree in the last 2 MiB and the
initrd just below it. The boot CPU starts at EL1 with the MMU off, interrupts
masked and the device tree's address in x0.

## The translator (jit backend)

The `jit` backend (crate-jit) runs guest code on the same board and devices as
`hvf`, for hosts with no hypervisor. It translates a block at a time: most
instructions are copied into the host block unchanged, and only the ones that
touch the machine are rewritten.

**The register convention.** While translated code runs, the guest's registers
live in the host's registers of the same number — guest X0..X30 in host
X0..X30, the guest's NZCV, FPCR and FPSR in the host's, the guest V0..V31 in the
host's — so a guest instruction that only moves data between registers *is*
the same host instruction. The exceptions are X18, the platform register: the
host OS reserves it and clobbers it (macOS zeroes it on preemption), so guest
X18 lives in the state and every instruction that names it, data processing,
SIMD transfers and memory alike, runs against a borrowed register; and X15..X17,
whose guest values live in the state wherever one block hands over to another
(the dispatcher, a chained branch, the jump cache, the memory stub), so their
host registers are free scratch there. A block loads one into its host register
when an instruction names it and stores it back before it leaves, if it
changed it. The host
stack pointer does not hold the guest's; it points into the `CpuState` block,
at its register slots, so translated code spills a register with a plain
`STP Xn, Xm, [SP, #off]` and reaches every field with an immediate offset. The guest's own SP lives in the
state too. FPCR and FPSR stay in the host's registers between runs as well as
during them: the dispatcher does no floating point, and reading or writing
them stalls the host.

**Loads and stores** take an inline fast path on three scratch registers. The
guest address is computed into one, the software-TLB entry (direct-mapped, 32K
entries of 4 KiB pages per exception level and kind of access) for the page of
its last byte is loaded, and its tag compared with the page of its first, so an
access that crosses a page never matches; on a hit the host runs the guest's
own instruction — same size, sign, ordering, exclusivity — at the host
address: a single register's load or store adds the entry's delta to the
guest address as its register offset (`LDR Wt, [Xva, Xdelta]`), the others
run at the host address with no offset (LDP at offset zero, the no-offset
forms), and the host does any writeback itself. The TLBs lie below the
address SP holds, the one for EL0 loads right below it, so code reaches that
table's entry for an index in one instruction (`SUB Xd, SP, Xi, LSL #4`) and
the others' in two. A run of accesses off one base register with nothing
between them that changes it, branches or leaves (a prologue's stores, a
structure's fields) shares one check of the page that holds them all: the
first finds the host address of the base and keeps it in one of X15..X17 (and
in the state across a slow path in the stretch), the others are each a single
host instruction at it with their own offsets, and if the check fails the
whole stretch runs from a cold copy translated with every access through its
own check, which rejoins the code after the stretch with every register where
that code has it. The scratch registers are X15..X17 when the access does
not name them; otherwise the block borrows others, preferring one the rest of
the block overwrites before reading, then one it does not name again, and puts
a borrowed register back only when an instruction names it or the block
leaves, so a block of several accesses borrows once. Everything is back in
place before anything leaves the block, so the guest's registers at a fault are
exact. A miss, a device, an access that crosses a page or a misaligned
exclusive goes out of line to a stub shared by the code region, which saves
what a call into Rust may clobber (X0..X14, the flags and the vectors, plus the
instruction's own operands among X19..X29) and calls the slow path, then
returns with RET to keep the CPU's return prediction paired with the call. The
slow path performs the access on the state's copies of the registers and fills
the TLB entry (a load of a page it may also write fills the store TLB too).
Refills were 15% of a compile's time, mostly page walks: a walk cache keeps
the descriptor one level above the pages for the 128 most recent 2 MiB
regions, so most walks read one descriptor instead of four. It holds only
valid descriptors, which the guest changes only by breaking them and
invalidating their TLB entries, so it is emptied by the invalidations that
can reach a table entry (TLBI VMALLE1, ASIDE1, and VAE1/VAAE1, which are not
limited to the last level); the last-level forms VALE1 and VAALE1, which the
kernel uses for page changes, keep it. Lower-half descriptors are tagged
with TTBR0's table, so a context switch keeps them for when that address
space runs again.
Exclusives are a monitor (address and value) set by the load and a
compare-and-swap at the store, CAS and the LSE atomics are the host's own
instructions on the host address, and the slow path uses host atomics for all
of them, so both paths are correct across CPUs. The swap always acquires (CASA
or CASAL), though a store-exclusive has no such order. Between a real LDAXR and
the STLXR that succeeds no other CPU wrote the location, so the load's acquire
is enough to keep a lock's critical section after the locking. The swap only
sees that the value is the same again: another CPU may have taken and released
the lock in between, and loads of the critical section done early, after the
load-exclusive, would then miss what it wrote. With a plain CASL that lost up to
a quarter of the updates in a lock test on ARM and corrupted node's heap (musl
locks with LDAXR/STLXR); an x86 host under qemu never shows it. An access to a physical address no device claims reads as zero and
ignores writes, as on hvf.

**One translation per physical page.** A block never crosses a 4 KiB page and
is found by the physical address of its first instruction and its mode (EL,
and single-instruction for debug). Every guest address it computes — ADR and
ADRP, literal addresses, link values, branch targets, the PC an exit records —
is the block's run-time page (`page_va`, set by whoever enters it from
outside its page) plus an offset. So a library is translated once however each
process's layout places it; spawning a process does not retranslate the C
library. The code cache keeps, per physical page, the blocks made from it, so
IC IVAU drops no others.

**Rewritten code.** A JavaScript engine packs many small functions on a page and
patches them (inline caches, jumps, calls) while it runs, each time with an IC
IVAU. Dropping the page's blocks every time made them all again: in a page of 64
functions of which one changes, 98% of the blocks made again came from the same
words. So the first invalidation that finds code drops all of the page's, and
the page counts as rewritten; from then on every block made from it is noted
with its guest words, and every branch patched from one of its blocks to another
with the word it replaced. A later IC IVAU reads the page's 1,024 words and drops
only the blocks whose words are no longer the noted ones, puts back the branches
to them from the blocks that stay, makes the guarded chains into them fail, and
empties only the jump-cache entries that lead to them (`revalidate_page`,
`page_code_dropped`). If no block is left the page is no longer noted as
rewritten. Rewritten pages are not kept between runs. Kernel code all CPUs share
still goes by the page. `CRATE_JIT_KEEP_CODE=0` drops the page every time,
`CRATE_JIT_EXACT_DROP=0` empties the whole jump cache.

Why a CPU may keep running a block across a write to its page. The architecture
(Arm ARM, B2.2.5) has the writer store, clean (DC CVAU), DSB, invalidate (IC
IVAU), DSB, and promises another CPU the new instruction after its own context
synchronization; before that it may run the old or, for a few instructions (B,
BL, NOP, BRK, ISB and the exception calls), exactly the old or the new. An
instruction cache may also refetch any line at any time. A block kept is one a
cache refilled just now would give:

- The invalidation reaches CPU B through its queue, posted after the writer's
  stores (the queue's lock releases them to B). B applies it before the first
  guest instruction after its next context synchronization (`sync_request`) or
  dispatcher entry, as before. B reads the page then, so for every word it sees
  the writer's store or a later one.
- A block is noted with the very words it was translated from, a copy taken
  before translating, never read a second time. It stays only if each word equals
  the one in memory now, so it is the block B would make if it had dropped it. A
  word changed and changed back is no exception: the block is right for what
  memory holds.
- Another CPU may write the page while B reads it. Each word is read whole, old or
  new; if B sees the old one and keeps the block, that writer has yet to issue its
  own IC IVAU, which makes B look again. The same holds for a block translated
  while the page is being written: `Smp::note_code` comes before the words are
  read, so either the writer sees that B may have code and tells it, or B has read
  the new words.
- Only blocks change hands, not parts of them: B drops blocks between guest
  blocks, in its dispatcher or in the call an IC IVAU makes, and in the latter only
  when the block that issued it is of another physical page (its own page goes
  through the dispatcher), so no code on the way back is dropped. The space of
  dropped code is not used again until the region is emptied, which only the
  dispatcher does. The branches put back are one word each, written by the one CPU
  that runs the region, then cleaned to its instruction cache.
- What leads to a dropped block: the block table and the jump-cache entries
  (removed), branches from its own page (put back), guarded chains from others
  (their key no longer matches). Every branch into a block is one of these.

CTR_EL0 gives 4 KiB as the smallest instruction-cache line: an IC IVAU looks at
its whole 4 KiB page anyway, and the guest then issues one per page, not 64
(`CRATE_JIT_IC_PAGE=0`: 64 bytes).

**Branches.** A direct branch to the same page ends in a branch the dispatcher
patches to the target block (chaining); since such chains never leave a page,
the blocks of an invalidated page take every chain into them along. A direct
branch or call to another page is chained too, behind a guard: one
translation serves every address its page is mapped at, so the target may be
another page of code each time. The guard compares a key, the target address
with a number XORed into its top 16 bits (where a PC's own bits are all equal),
with the key the branch was patched for, kept in a cold literal beside the
address of the branch. The number is the EL0 jump cache's context number for
the address space, or for EL1 a generation; either changes exactly when the
jump cache would drop an entry for the target (a TLBI that reaches it, a
change of TTBR0 or ASID, a flush of the cache), so the branch is taken only
when a lookup would have found the block it goes to. Dropping a page's code
resets the keys of the chains into it. A failed guard looks the target up
through a variant of the jump-cache stub that records the site, and the
dispatcher patches the branch, or only its key, when it next has the CPU back:
nothing else can change a key meanwhile. These were half of a compile's
lookups (gcc -O2: 8% fewer cycles; again: 12%). Other branches — indirect
ones and returns — look the target up in a jump cache (64K entries per EL,
the PC's high bits folded into the index), in a stub per EL; a hit branches
straight into the block. Each EL
has 32 copies of the stub, and a site branches to the one its guest address
picks, so the CPU predicts each copy's indirect branch from the few sites
that share it instead of one branch from all of them (a cold start of node
took 8% fewer cycles).
An EL0 block does not end at a conditional branch either (up to eight of
them, `CRATE_JIT_SUPERBLOCK`): the code the branch falls through to is
translated right after it, and the branch goes to a tail after the block's
code that continues at the target as a block end would. Falling through then
costs nothing, where it used to be a second branch, and a group of accesses
may span the branch. A forward branch to the same page ends its tail in a
chain followed by a marker (a UDF holding the distance back to the branch);
when the dispatcher patches the chain it also points the conditional branch
itself at the target block if that is within reach, so the taken way is a
single branch too. The block's guest-instruction length covers everything it
was translated from, so invalidation and template checks see all of it.
Calls (BL, BLR) do not end a block: a call is a host BL to a tail that sets the
link and goes to the target, and the code the call returns to is translated
right after the BL, as an entry of the block of its own (the block for that
PC from then on). A return's lookup, in a second stub per EL, reads the PC from X30 itself (no
copy to X16 first; a RET naming another register takes the indirect
branch's lookup), jumps to the entry it finds with RET, and the CPU's return stack, filled by the host BL,
predicts it; a return was 38% of a compile's lookups, and through one shared
indirect branch it was mostly mispredicted. EL0
entries carry a per-CPU context number for the address space (ASID and TTBR0)
they were filled in, so a context switch keeps them, and a TLBI of an address
space retires its numbers instead of emptying the cache; a TLBI for one
address space still reaches EL0 code from a global or an upper-half mapping,
which every address space may share. Backward chained branches, jump-cache
lookups and ISB test the CPU's exit request, so no loop of translated code
keeps a CPU from its dispatcher.

EL0 code has each guest call translated once (`CodeCache::call_limit`, `CRATE_JIT_CALL_ONCE=0`: off). Blocks
overlap (each starts wherever a branch went), so a call used to be copied into several, but the jump cache has one
entry for its return point: returns to the other copies did not match the return stack and were mispredicted (16%
of python's). Now each call is an entry of its own, and a block that comes to a call which already has one ends
there with a chain to it. Templates and kept translations (`pcache`) longer than that are not taken. Natively this
took 10-13% of the cycles off python's compute loop and 2% off gzip's.

**System registers** that are plain state (TPIDR, SP_EL0, ELR, SPSR, ESR, FAR,
VBAR, PAR, CPACR, CONTEXTIDR), the host's own (NZCV, FPCR, FPSR, and the
counter, which guest and host share), constants (CTR, DCZID, MIDR, MPIDR,
CurrentEL) and reads of the translation controls (SCTLR, TTBRx, TCR, MAIR) are
inline; so are DAIF reads and writes, which leave for the dispatcher only when
they unmask an interrupt that may be pending. The kernel reads TCR_EL1 about a
million times per CPU in a compile. Everything else exits to the dispatcher,
which emulates it as before (delegating the GIC's CPU interface to the
controller), takes exceptions to VBAR with SP banking, and returns through
ERET.

**Kernel entry and exit without the dispatcher.** A process's work is
mostly syscalls, page faults and context switches, and each used to be one
or two dispatcher round trips (saving and loading every register, the
dispatcher's checks, a block lookup): a getpid cost about 3,300 host
instructions, 1,100 of them there. Now an SVC at EL0 is an inline sequence
that makes the dispatcher's exception entry on the state (ESR, ELR, SPSR
from the host's flags and PSTATE, SP banked, EL1h with DAIF masked, the
monitor cleared) and goes to the vector through EL1's jump-cache lookup; an
ERET at EL1 likewise restores PSTATE and the flags from SPSR, unbanks SP and
goes to ELR through the lookup of the EL it returns to. Both leave for the
dispatcher as before when it must look first: self-hosted debug is active or
the bare runner runs (`exc_slow`), another CPU's instruction-cache
invalidation waits for this context synchronization (`sync_request`), an
interrupt may be pending when an ERET could unmask it (`irq_hint`), ELR is
misaligned, or the SPSR is not EL0t/EL1t/EL1h with IL and SS clear. A data
abort the memory slow path finds is taken by its helper, and the memory stub
goes on at the vector. TLBIs, IC IVAU (at EL0 too; of the block's own page only
if no CPU ever translated code from it, `Smp::maybe_code`), and writes of TTBR0, TTBR1 and CNTKCTL are calls
through the memory stub, like the timer and GIC registers; anything that
retires the jump caches' context numbers sets the exit request, so the
dispatcher forgets chain keys before more code runs. A jump-cache miss calls
the helper too (with a null site), which finds an already translated block as
the dispatcher would, fills the entry and enters it; it exits only to
translate or for a fetch fault. A guarded chain's lookup that hits a block of
the CPU's own region goes there as well and the chain is patched at once: in
long runs of translated code a later lookup would otherwise overwrite the
record before the dispatcher saw it. (Chains in the shared code, which often
may not be patched yet, and chains into another region keep the record for
the dispatcher: calling the helper at every pass of an unpatchable chain cost
more than it saved.) The instruction-fetch translations the dispatcher and
the helper look blocks up with are kept per EL and half of the address space:
a context switch drops the lower half's only, and a TLBI of one address only
its page's entry, unless a block mapping larger than a page may cover it. EL0 jump-cache keys put a spread of the context number in bits 18..33,
which the index folds in, so a parent and its forked child, running the same
code at the same addresses, do not evict each other's entries at every
switch. `CRATE_JIT_FAST_EXC=0` turns the exception paths and lookups off,
`CRATE_JIT_FAST_TLBI=0` the maintenance and translation-register calls.

**CPUs.** Each guest CPU runs on its own host thread with its own code cache
(but see shared kernel code below), software TLBs and jump caches, which only
that thread touches. PSCI CPU_ON
hands a secondary its entry; CPU_OFF returns it to waiting. Another thread asks
a CPU back to its dispatcher with its exit request (a kick), and wakes it if it
sleeps in WFI on its condition variable: the interrupt controller's waker does
this for interrupts and SGIs, a per-machine alarm thread for timer deadlines,
and the stop hook for the machine stopping. WFE yields.

**Shared kernel code.** With more than one CPU, kernel (EL1) blocks are
translated once into one region that every CPU executes (`SharedCode`;
`CRATE_JIT_SHARED_CACHE=0` turns it off), instead of each CPU translating or
copying the same kernel code into its own cache. What made a block one CPU's
is kept out of the shared code: its exits branch to the shared region's own
stubs (which reach everything per CPU through the state register); a guarded
chain's key, which holds the CPU's jump-cache generation, is read from the
running CPU's own guard table (`CpuState::guard_table`, indexed by a slot the
block's literal names, written only by that CPU's dispatcher), not from the
code; and blocks that read MPIDR_EL1 (inlined), debug (single-instruction)
blocks, fetch-fault blocks and all EL0 code stay in each CPU's cache. The
concurrency rests on the architecture's rules for concurrent modification
and execution of instructions: a shared block is written once, under a lock,
at fresh addresses; the writer cleans and invalidates it to the point of
unification (DC CVAU, IC IVAU, which reach the inner-shareable domain) and
waits for that (DSB ISH) before publishing it. Another CPU reaches a new
block through its own dispatcher, which runs an ISB before guest code
whenever something was published since its last one, or through a chain in
shared code, which is patched only once every CPU that was in guest code at
publication has left it since (the generation words above), so its next
entry ran that ISB. A patch is one aligned 32-bit store of a B over a B,
which other CPUs may execute concurrently, each seeing one branch or the
other, both correct; a guarded chain's branch is patched at most once, so a
CPU's key for it always describes where it goes. Space is never reused while
another CPU may run it: dropped blocks' space stays until the region is full;
then every block is forgotten at once and a shared epoch moves, and new
blocks go to each CPU's own cache (as before, with the templates, which also
still serve all EL0 code) until every CPU that was in guest code has left
it. A CPU checks the epoch after it counts itself in guest code and, if it
moved, forgets its lookups and guard keys, empties its jump caches and finds
its block again, so none runs old code after the space is reused; chains
recorded while the old code ran are not patched, and no CPU's own code chains
into shared code. A region that fills again within 20 seconds of its reuse
is not emptied again (the kernel's code does not fit, and emptying would make
every CPU translate everything over and over): its blocks stay shared and new
ones go to each CPU's own cache. The CPU that issues an IC IVAU drops the page's
shared blocks (the others drop their own lookups of them as they apply it),
and a block translated from words read before such a drop is not shared, so
an old translation cannot become everyone's.

**Translations kept between runs** (`pcache`; `crate_config_set_jit_cache`,
`crate-run --jit-cache`, off without a path or with `CRATE_JIT_PCACHE=0`).
A block's translation depends only on its mode (EL, fast paths, private or
shared code), the offset of its PC in the page, the guest words it was
decoded from and the translator: `translate` takes no physical address, and
the code is already run at every virtual address its page is mapped at. So
blocks are kept, with the relocations templates use (and, for shared kernel
code, where each guarded chain names its guard slot, which a copy is given
afresh), under a hash of (mode, PC offset, the first guest words), and a
copy is placed instead of translating only when the guest words now at the
PC are word for word the ones it was made from. Identical code met again at
another physical page in the same run is placed from the in-memory entries
too. The file is untrusted input: it is authenticated with HMAC-SHA-256
(key from the app, or a random key in `PATH.key`), must carry the same
translator source hash, `CRATE_JIT_*` settings and stub layout, and every
length, offset, relocation target and slot site of an entry is checked
before use; a relocated branch that would not reach is refused and the block
translated. The file is read at start and rewritten at stop when at least a
32nd of it is new (`CRATE_JIT_PCACHE_SAVE=1`: always), keeping entries used
or made in the run and others for up to 8 rewrites, within
`CRATE_JIT_PCACHE_MB` (64). `CRATE_JIT_PCACHE_VERIFY=1` translates every
placed block again and panics if it differs.

To preserve startup work on process termination, the loader thread also
attempts a checkpoint 15 seconds after loading. It checks every 90 seconds
thereafter, requiring at least 4 MiB of additional recorded data per attempt.
`CRATE_JIT_PCACHE_CHECKPOINT` sets the first interval in seconds (later
checks use six times that; 0 restores stop-only saves). It pins an append-only
prefix of translation chunks, copies descriptors in batches of 256, and
sorts, authenticates and writes away from the vCPU locks. Each save derives
ages from the original file, not the last checkpoint. A nonblocking lock
on `PATH.lock` protects one reusable `PATH.tmp`; rename publishes only a
complete authenticated file. Process death before rename leaves the last
published file intact. Stop wakes and joins the worker before the usual
final save. This is a disposable translation cache, not VM state or a
power-loss durability guarantee.

**Maintenance across CPUs.** A CPU that invalidates something for the inner
shareable domain applies it to itself and posts it to the others' queues,
which each applies in its dispatcher before it runs guest code again. A TLB
invalidation must be finished everywhere before the issuer goes on, so every
CPU counts its entries to and exits from guest code in a generation word, odd
while inside; the issuer posts, then reads each generation, and kicks and
waits for any CPU that is inside (a sequentially consistent fence on each
side makes one of them see the other). It waits only for CPUs running the
address space a TLBI by ASID names, but tells them all, since any may hold its
code. A CPU's EL0 TLBs hold only the address space it runs, so a TLBI of
another's leaves them alone (a process exiting used to empty every CPU's), and
a TLBI of one address looks for the pieces of a block among the entries the
largest block it could be in may have, not every entry, once there are too many
to list: a boot's 140 thousand of them had been most of its work. An
instruction-cache invalidation neither kicks nor waits: another CPU is
only promised the new code after its own context synchronization, so it is
asked to look at its queue at its next ISB; and a page no CPU ever translated
code from (a shared bitmap) needs no message at all, which is the usual case
of a JIT writing new code.

A TLBI from translated code applies itself and, for the inner shareable
domain, posts and waits from inside the memory helper, still counted in
guest code. It marks its CPU parked meanwhile: a broadcast neither kicks nor
waits for a parked CPU (it runs no guest code), so two CPUs invalidating at
once do not wait for each other, and on unparking the CPU applies the TLB
operations posted to it meanwhile (a sequentially consistent fence on each
side, as for entering guest code) and leaves code operations queued for its
next context synchronization. Its generation stays odd throughout, so the
shared code's reuse, which waits for every CPU to leave guest code, still
waits for it.

**Entering and leaving.** A trampoline (`crate_jit_enter`) saves the host's
callee-saved registers, loads the guest state, makes SP the state block, and
jumps to the block. A block ends by storing the guest registers back and
returning an exit code that says why (a branch the jump cache missed, a system
register, a call, an exception, a wait).

**Executable memory** comes from `crate-host`: two mappings of the same pages,
one writable and one executable, so translating and patching never switch a
thread's W^X state. This is also the shape iOS needs. Nothing in crate-jit is
macOS-only. A machine can run all its CPUs in one region, an equal slice each
(`JitRegion::split`, `Jit::in_region`), which is how the C API runs them; the
shared kernel code takes one more slice of the same size. A CPU
uses at most 128 MiB of its region, the reach of the B and BL that take its
blocks to the stubs at the start, and empties its cache when that is full; a
block's room is checked before its branches are resolved. Code that runs once
or never — the memory slow paths and their literals, and the exits a chained
branch takes until it is patched — goes in a second, cold section of the
block. The region is used a MiB at a time: blocks fill a segment upwards from
its start and their cold sections fill it downwards from its end, so the code
that runs is packed together for the instruction cache while every
conditional branch (which reaches a MiB) goes straight to its block's cold
code. Footprint is most of what translated code costs: a profile of a compile
had 40% of its samples on the first instruction of a block, and 32 bytes of
padding after each block, never run, made it 17-23% slower. The code cache
records the ranges it writes, and the dispatcher makes them visible to
instruction fetch at once, with one set of barriers, right before translated
code runs again: a block's install and the chain patched to it used to be
three calls to `sys_icache_invalidate`, each with two DSBs and an ISB.

**On iOS** an app cannot make memory executable on its own; a debugger
attached to it can. Attaching one, and the convention by which it is asked to
prepare a region, belong to the app, so crate never claims a region there:
the app passes one in with `crate_config_set_jit_region`, and without one
`JitRegion::shared` fails. The app maps the region executable (private,
anonymous), has the debugger prepare it, then remaps the same pages
(copy = false) as the writable alias. The order matters: made the other way
round, a writable mapping with an executable alias that the debugger prepares,
the pages fault on execution. Every page is made resident when it is prepared,
so it counts against the app's memory limit from the start.

**The fast paths can be turned off** (`CRATE_JIT_SLOW=1`): every load and store
then calls the slow path, every branch returns to the dispatcher, and system
registers all exit — the plain translation, to tell a fast-path bug from any
other. `CRATE_JIT_STATS=1` counts exits by kind and by system register,
jump-cache lookups and misses, slow-path calls by reason and translations,
printed when a CPU stops.

**The CPU it offers.** An Armv8.0 CPU with the LSE atomics (which the kernel
patches its atomics to at boot), AES/PMULL, SHA1, SHA256, CRC32, RDM, the dot
product, LRCPC, JSCVT and FCMA (all of which the host runs as copies), 4, 16 and
64 KiB granules without LPA2, self-hosted debug, and no PAN, PAC, BTI, MTE or
SVE.

**Testing.** Random EL0 instruction streams — with forward branches, loops,
direct and indirect calls and indirect jumps, across a page boundary, every
load/store form the fast path rewrites, and pushes, pops and arithmetic on SP
— run natively (in a child process, caught at a
trailing BRK through the signal machine context) and translated with the fast
paths on and off, and the full register file and memory are compared
(`crates/crate-jit/tests/el0_random.rs`). Two variants name X18 (natively it is
X29) and run one translation through the MMU at two virtual addresses. The
arm64 kvm-unit-tests run on jit at 4 and 16 KiB and on hvf, single- and
multi-CPU (`tools/kvm-unit-tests.py`); `tools/el1-diff.sh` compares small EL1
programs on jit and hvf.

## The C API

`crate-ffi` implements `include/crate.h` over crate-virt's Rust API and builds
as a static library; `tools/xcframework.sh` packages it with the header and a
module map (Swift's `import CrateEngine`) as an XCFramework for iPhones,
Simulators and Macs on arm64, and a version tag publishes that as a release. The
app links libslirp itself: on iOS a `slirp.0.framework` it ships (Homebrew's
libslirp is a macOS library), on a Mac
Homebrew's, and the Hypervisor framework there.

A config is checked as it is built, each call failing on its own mistake. A
machine runs on a thread of its own (`crate-machine`), which reports RUNNING
and then STOPPED with the reason through the state callback; `wait` returns
once that report has returned. Console output reaches the app on the vCPU
thread that wrote it; input goes in through `crate_console_write`, which takes
what fits (the UART's 32-byte FIFO, the buffers a virtio console's driver
posted), and `input_ready` says when there is room again: when the UART's
FIFO empties, when the guest posts buffers. Pointers and enumerations from C
are checked, and a panic never crosses into C: a panic hook stops the machine
with CRATE_STOP_ERROR, so the other CPUs leave guest code rather than run on
without one. `CRATE_CPU_AUTO` probes hvf by making and dropping a VM.

A display's frames reach the app's callback while it says the display is
active, and its VNC servers (`crate_config_add_vnc`, a Unix socket or a TCP
port) while they have clients; the GPU reads frames back only while one of
them wants them. Input calls go straight to the keyboard and tablet devices.
virgl's libraries are the app's to ship: an iOS app embeds the frameworks,
which crate finds by their names.

`tools/crate-boot` is a C program that boots a guest through the API the way
an app does, optionally on executable memory it maps itself.

## Not yet

- Pause and resume, a power button and disk discard are in crate.h but return
  CRATE_ERR_UNSUPPORTED.
- No blob resources, so no zero-copy scanout: every frame shown is a GL
  readback and a copy to the app.
- The translator keeps no translations across launches and shares none
  between CPUs (a second compile translates almost nothing, so sharing would
  not speed it up); each CPU has a code region of at most 128 MiB (a slice of
  one region through the C API). The guest's 16 KiB pages still take four
  4 KiB TLB entries. Every access's TLB lookup is a load on the path to its
  data (loading the delta apart, which the CPU can predict, cost more than it
  gave).
- PL031 alarms never fire.
- No block I/O thread (one measured no faster: the host serves the reads
  from its cache), no virtio event-index or offloads, no PCIe.
- Loads and stores to MMIO that the CPU cannot describe (ISV clear) stop the
  machine; Linux's accessors never make them.
