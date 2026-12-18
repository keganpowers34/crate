// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The Apple-only pieces of the JIT's fastmem (iOS, macOS): guest RAM as a
//! named Mach memory entry that can be mapped any number of times
//! (`MemEntry`), window reservations and page mappings with `vm_map`
//! (`reserve`, `map_entry`), and faults caught by a Mach exception port of
//! the faulting thread (`Catcher`) or, without one, by a signal handler
//! (`signals`).
//!
//! Why per-thread exception ports: with a debugger attached (iOS JIT through
//! StikJIT keeps one attached), `EXC_BAD_ACCESS` goes to the debugger's task
//! exception port before it ever becomes a signal, so a signal handler never
//! sees it. A thread's own exception port comes before the task's. A fault
//! that is not ours is answered `KERN_FAILURE`, and the kernel then offers it
//! to the task port (the debugger) and the host's, as if we were not there.
//!
//! The behaviour is `EXCEPTION_STATE | MACH_EXCEPTION_CODES`: the message
//! carries the thread state and no port rights (nothing to leak or release,
//! and xnu counts it as identity-protected, which newer systems require of
//! third-party exception ports). Which CPU faulted is known from the port:
//! one port and one server thread per catching thread.
//!
//! Message layouts are MIG's for `mach_exception_raise_state` (xnu
//! osfmk/mach/mach_exc.defs, id 2406, reply 2506); thread state offsets were
//! checked against the iOS 18.5 and macOS 15 SDK headers with static asserts.
//! Everything here is `cfg(target_vendor = "apple")`; elsewhere the crate is
//! empty.

#![cfg(target_vendor = "apple")]

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};

pub type Port = u32;
pub type Kr = i32;

const KERN_SUCCESS: Kr = 0;
const KERN_FAILURE: Kr = 5;
const MIG_BAD_ID: Kr = -303;

const MACH_PORT_NULL: Port = 0;
const MACH_PORT_RIGHT_SEND: u32 = 0;
const MACH_PORT_RIGHT_RECEIVE: u32 = 1;
const MACH_MSG_TYPE_COPY_SEND: u32 = 19;
const MACH_MSG_TYPE_MAKE_SEND: u32 = 20;
const MACH_SEND_MSG: i32 = 1;
const MACH_RCV_MSG: i32 = 2;
const MACH_RCV_INTERRUPTED: Kr = 0x1000_4005;
const MACH_MSGH_BITS_COMPLEX: u32 = 0x8000_0000;

const EXC_BAD_ACCESS: i32 = 1;
const EXC_MASK_BAD_ACCESS: u32 = 1 << EXC_BAD_ACCESS;
const EXCEPTION_DEFAULT: i32 = 1;
const EXCEPTION_STATE: i32 = 2;
const MACH_EXCEPTION_CODES: i32 = 0x8000_0000_u32 as i32;
const THREAD_STATE_NONE: i32 = 13;
/// `mach_exception_raise_state`.
const RAISE_STATE_ID: i32 = 2406;
/// A message our own `Drop` sends a server thread: stop.
const QUIT_ID: i32 = 0x63_72_61_74; // "crat"

const VM_PROT_NONE: i32 = 0;
const VM_PROT_READ: i32 = 1;
const VM_PROT_WRITE: i32 = 2;
const VM_FLAGS_FIXED: i32 = 0;
const VM_FLAGS_ANYWHERE: i32 = 1;
const VM_FLAGS_OVERWRITE: i32 = 0x4000;
const VM_INHERIT_NONE: u32 = 2;
const MAP_MEM_NAMED_CREATE: i32 = 0x02_0000;

/// The thread state flavour of this architecture, its size in 32-bit words,
/// the byte offset of the PC in it, and the PC's offset in a signal's
/// `__darwin_mcontext64` (checked against the SDK headers).
#[cfg(target_arch = "aarch64")]
mod arch {
    pub const FLAVOR: i32 = 6; // ARM_THREAD_STATE64
    pub const STATE_WORDS: u32 = 68;
    pub const PC_OFF: usize = 256;
    pub const MCONTEXT_PC_OFF: usize = 272; // __es (16) + __ss.__pc (256)
}
#[cfg(target_arch = "x86_64")]
mod arch {
    pub const FLAVOR: i32 = 4; // x86_THREAD_STATE64
    pub const STATE_WORDS: u32 = 42;
    pub const PC_OFF: usize = 128;
    pub const MCONTEXT_PC_OFF: usize = 144; // __es (16) + __ss.__rip (128)
}
use arch::*;
/// `ucontext_t::uc_mcontext` (a pointer), both architectures.
const UC_MCONTEXT_OFF: usize = 48;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MsgHeader {
    bits: u32,
    size: u32,
    remote: Port,
    local: Port,
    voucher: Port,
    id: i32,
}

unsafe extern "C" {
    static mach_task_self_: Port;
    fn mach_thread_self() -> Port;
    fn mach_port_allocate(task: Port, right: u32, name: *mut Port) -> Kr;
    fn mach_port_insert_right(task: Port, name: Port, poly: Port, poly_poly: u32) -> Kr;
    fn mach_port_mod_refs(task: Port, name: Port, right: u32, delta: i32) -> Kr;
    fn mach_port_deallocate(task: Port, name: Port) -> Kr;
    fn thread_set_exception_ports(
        thread: Port,
        mask: u32,
        port: Port,
        behavior: i32,
        flavor: i32,
    ) -> Kr;
    fn mach_msg(
        msg: *mut MsgHeader,
        option: i32,
        send_size: u32,
        rcv_size: u32,
        rcv_name: Port,
        timeout: u32,
        notify: Port,
    ) -> Kr;
    fn mach_make_memory_entry_64(
        task: Port,
        size: *mut u64,
        offset: u64,
        permission: i32,
        handle: *mut Port,
        parent: Port,
    ) -> Kr;
    fn vm_map(
        task: Port,
        address: *mut usize,
        size: usize,
        mask: usize,
        flags: i32,
        object: Port,
        offset: usize,
        copy: i32,
        cur: i32,
        max: i32,
        inherit: u32,
    ) -> Kr;
    fn vm_deallocate(task: Port, address: usize, size: usize) -> Kr;
    fn vm_protect(task: Port, address: usize, size: usize, set_max: i32, prot: i32) -> Kr;
}

fn task() -> Port {
    // SAFETY: set by libsystem before any Rust code runs, never changed.
    unsafe { mach_task_self_ }
}

/// The host page size (16 KiB on iOS and Apple silicon Macs).
pub fn page_size() -> u64 {
    // SAFETY: sysconf has no preconditions.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as u64 }
}

// ------------------------------------------------------------------ VM

/// A named memory object of `size` bytes (guest RAM) and the send right that
/// names it. Every `vm_map` of it shares its pages.
pub struct MemEntry {
    pub port: Port,
    pub size: u64,
}

impl MemEntry {
    /// A new zero-filled object of `len` bytes (rounded up to a host page).
    pub fn new(len: u64) -> Result<MemEntry, Kr> {
        let mut size = len.div_ceil(page_size()) * page_size();
        let mut port = MACH_PORT_NULL;
        // SAFETY: plain out-parameters.
        let kr = unsafe {
            mach_make_memory_entry_64(
                task(),
                &mut size,
                0,
                MAP_MEM_NAMED_CREATE | VM_PROT_READ | VM_PROT_WRITE,
                &mut port,
                MACH_PORT_NULL,
            )
        };
        if kr != KERN_SUCCESS {
            return Err(kr);
        }
        Ok(MemEntry { port, size })
    }
}

impl Drop for MemEntry {
    fn drop(&mut self) {
        // SAFETY: our own send right; mappings keep the object alive.
        unsafe { mach_port_deallocate(task(), self.port) };
    }
}

/// Maps `len` bytes of the memory entry `entry` from `offset`, shared (not
/// copied): at `at` replacing whatever is there (`VM_FLAGS_OVERWRITE`, one
/// atomic step, as `MAP_FIXED`), or anywhere. Returns the address.
pub fn map_entry(
    entry: Port,
    offset: u64,
    len: u64,
    at: Option<u64>,
    writable: bool,
) -> Result<u64, Kr> {
    let mut addr = at.unwrap_or(0) as usize;
    let flags = match at {
        Some(_) => VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
        None => VM_FLAGS_ANYWHERE,
    };
    let cur = VM_PROT_READ | if writable { VM_PROT_WRITE } else { 0 };
    // SAFETY: a mapping of our own object at an address the caller owns (or
    // anywhere).
    let kr = unsafe {
        vm_map(
            task(),
            &mut addr,
            len as usize,
            0,
            flags,
            entry,
            offset as usize,
            0,
            cur,
            VM_PROT_READ | VM_PROT_WRITE,
            VM_INHERIT_NONE,
        )
    };
    if kr != KERN_SUCCESS {
        return Err(kr);
    }
    Ok(addr as u64)
}

/// Reserves `len` bytes with no access (and none ever allowed): at `at`,
/// replacing what is there in one atomic step, or anywhere.
pub fn reserve(at: Option<u64>, len: u64) -> Result<u64, Kr> {
    let mut addr = at.unwrap_or(0) as usize;
    let flags = match at {
        Some(_) => VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
        None => VM_FLAGS_ANYWHERE,
    };
    // SAFETY: an inaccessible anonymous mapping, at an address the caller
    // owns (or anywhere).
    let kr = unsafe {
        vm_map(
            task(),
            &mut addr,
            len as usize,
            0,
            flags,
            MACH_PORT_NULL,
            0,
            0,
            VM_PROT_NONE,
            VM_PROT_NONE,
            VM_INHERIT_NONE,
        )
    };
    if kr != KERN_SUCCESS {
        return Err(kr);
    }
    Ok(addr as u64)
}

/// Unmaps `len` bytes at `at`.
pub fn release(at: u64, len: u64) {
    // SAFETY: the caller's own mapping.
    unsafe { vm_deallocate(task(), at as usize, len as usize) };
}

/// Makes `len` bytes at `at` read-only.
pub fn make_read_only(at: u64, len: u64) -> bool {
    // SAFETY: the caller's own mapping.
    unsafe { vm_protect(task(), at as usize, len as usize, 0, VM_PROT_READ) == KERN_SUCCESS }
}

/// The largest reservation (to `max`, at 1 GiB resolution) this process
/// gets now: a binary search of reservations made and released at once.
pub fn largest_reservation(max: u64) -> u64 {
    let (mut lo, mut hi) = (0u64, max + 1);
    while hi - lo > 1 << 30 {
        let mid = lo + (hi - lo) / 2;
        match reserve(None, mid) {
            Ok(at) => {
                release(at, mid);
                lo = mid;
            }
            Err(_) => hi = mid,
        }
    }
    lo
}

/// Whether a debugger is attached (`P_TRACED`).
pub fn debugger_attached() -> bool {
    let mut info = [0u64; 648 / 8];
    let mut size: libc::size_t = 648;
    // CTL_KERN, KERN_PROC, KERN_PROC_PID, pid.
    // SAFETY: getpid has no preconditions.
    let mut mib = [1, 14, 1, unsafe { libc::getpid() }];
    // SAFETY: a kinfo_proc-sized buffer (648 bytes, checked against the SDK).
    let rc = unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            4,
            info.as_mut_ptr().cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    // kp_proc.p_flag at byte 32; P_TRACED = 0x800.
    rc == 0 && size >= 36 && (info[4] as u32) & 0x800 != 0
}

// ------------------------------------------------------------ exceptions

/// What a fault handler gets: its context, the faulting PC and address.
/// It returns where the thread resumes (the same PC to retry, or another),
/// or `None` if the fault is not its own.
pub type Handler = unsafe fn(ctx: *mut c_void, pc: u64, addr: u64) -> Option<u64>;

struct Shared {
    ctx: AtomicPtr<c_void>,
    handler: Handler,
    handled: AtomicU64,
    passed: AtomicU64,
}

/// A Mach exception port for `EXC_BAD_ACCESS` of the thread that installed
/// it, with a server thread that answers it.
pub struct Catcher {
    port: Port,
    thread: Port,
    shared: Arc<Shared>,
}

// SAFETY: ports are task-wide names; the shared state is atomics.
unsafe impl Send for Catcher {}

impl Catcher {
    /// Installs a catcher for the calling thread. Until `set_ctx` gives it a
    /// context, every fault is passed on.
    pub fn install(handler: Handler) -> Result<Catcher, String> {
        let t = task();
        let mut port = MACH_PORT_NULL;
        // SAFETY: plain out-parameter.
        let kr = unsafe { mach_port_allocate(t, MACH_PORT_RIGHT_RECEIVE, &mut port) };
        if kr != KERN_SUCCESS {
            return Err(format!("mach_port_allocate: {kr:#x}"));
        }
        // SAFETY: our own receive right.
        let kr = unsafe { mach_port_insert_right(t, port, port, MACH_MSG_TYPE_MAKE_SEND) };
        if kr != KERN_SUCCESS {
            // SAFETY: as above.
            unsafe { mach_port_mod_refs(t, port, MACH_PORT_RIGHT_RECEIVE, -1) };
            return Err(format!("mach_port_insert_right: {kr:#x}"));
        }
        let shared = Arc::new(Shared {
            ctx: AtomicPtr::new(std::ptr::null_mut()),
            handler,
            handled: AtomicU64::new(0),
            passed: AtomicU64::new(0),
        });
        let s = shared.clone();
        // The server first: a fault must never wait for a thread that is not
        // there yet.
        let spawned = std::thread::Builder::new()
            .name("crate-fastmem-exc".into())
            .stack_size(256 << 10)
            .spawn(move || serve(port, &s));
        if let Err(e) = spawned {
            // SAFETY: our own rights; no server reads the port.
            unsafe {
                mach_port_mod_refs(t, port, MACH_PORT_RIGHT_SEND, -1);
                mach_port_mod_refs(t, port, MACH_PORT_RIGHT_RECEIVE, -1);
            }
            return Err(format!("server thread: {e}"));
        }
        // SAFETY: a send right to the calling thread.
        let thread = unsafe { mach_thread_self() };
        // SAFETY: our own thread and port.
        let kr = unsafe {
            thread_set_exception_ports(
                thread,
                EXC_MASK_BAD_ACCESS,
                port,
                EXCEPTION_STATE | MACH_EXCEPTION_CODES,
                FLAVOR,
            )
        };
        let catcher = Catcher {
            port,
            thread,
            shared,
        };
        if kr != KERN_SUCCESS {
            drop(catcher); // stops the server
            return Err(format!("thread_set_exception_ports: {kr:#x}"));
        }
        Ok(catcher)
    }

    /// The context faults are handled with from now on (null: none, every
    /// fault is passed on).
    pub fn set_ctx(&self, ctx: *mut c_void) {
        self.shared.ctx.store(ctx, Ordering::Release);
    }

    /// Faults handled, and faults passed on.
    pub fn counts(&self) -> (u64, u64) {
        (
            self.shared.handled.load(Ordering::Relaxed),
            self.shared.passed.load(Ordering::Relaxed),
        )
    }
}

impl Drop for Catcher {
    fn drop(&mut self) {
        let t = task();
        // SAFETY: our own thread right and port. The thread may be exiting
        // (a TLS destructor): errors are of no consequence then.
        unsafe {
            thread_set_exception_ports(
                self.thread,
                EXC_MASK_BAD_ACCESS,
                MACH_PORT_NULL,
                EXCEPTION_DEFAULT,
                THREAD_STATE_NONE,
            );
            mach_port_deallocate(t, self.thread);
            // Only the server touches the receive right: it gets a quit
            // message and drops the right itself, so no other port can take
            // the name while it still receives on it.
            let mut quit = MsgHeader {
                bits: MACH_MSG_TYPE_COPY_SEND,
                size: std::mem::size_of::<MsgHeader>() as u32,
                remote: self.port,
                local: MACH_PORT_NULL,
                voucher: MACH_PORT_NULL,
                id: QUIT_ID,
            };
            mach_msg(
                &mut quit,
                MACH_SEND_MSG,
                quit.size,
                0,
                MACH_PORT_NULL,
                0,
                MACH_PORT_NULL,
            );
            mach_port_mod_refs(t, self.port, MACH_PORT_RIGHT_SEND, -1);
        }
    }
}

const BUF_WORDS: usize = 1024; // 8 KiB: header + codes + THREAD_STATE_MAX words + trailer

fn rd<T: Copy>(b: &[u8], off: usize) -> T {
    assert!(off + std::mem::size_of::<T>() <= b.len());
    // SAFETY: in bounds (checked); any bit pattern is a valid T here.
    unsafe { std::ptr::read_unaligned(b.as_ptr().add(off).cast()) }
}

fn wr<T: Copy>(b: &mut [u8], off: usize, v: T) {
    assert!(off + std::mem::size_of::<T>() <= b.len());
    // SAFETY: in bounds (checked).
    unsafe { std::ptr::write_unaligned(b.as_mut_ptr().add(off).cast(), v) }
}

fn serve(port: Port, shared: &Shared) {
    let mut rbuf = vec![0u64; BUF_WORDS];
    let mut sbuf = vec![0u64; BUF_WORDS];
    loop {
        let hdr = rbuf.as_mut_ptr().cast::<MsgHeader>();
        // SAFETY: a buffer of BUF_WORDS words for the message.
        let kr = unsafe {
            mach_msg(
                hdr,
                MACH_RCV_MSG,
                0,
                (BUF_WORDS * 8) as u32,
                port,
                0,
                MACH_PORT_NULL,
            )
        };
        if kr == MACH_RCV_INTERRUPTED {
            continue;
        }
        if kr != KERN_SUCCESS {
            return; // the port is gone
        }
        // SAFETY: the buffer holds a received message now.
        let (rb, sb) = unsafe {
            (
                std::slice::from_raw_parts(rbuf.as_ptr().cast::<u8>(), BUF_WORDS * 8),
                std::slice::from_raw_parts_mut(sbuf.as_mut_ptr().cast::<u8>(), BUF_WORDS * 8),
            )
        };
        let req: MsgHeader = rd(rb, 0);
        if req.id == QUIT_ID {
            // SAFETY: our receive right; nobody receives on it after us.
            unsafe { mach_port_mod_refs(task(), port, MACH_PORT_RIGHT_RECEIVE, -1) };
            return;
        }
        if req.remote == MACH_PORT_NULL {
            continue; // nothing to answer
        }
        let size = answer(rb, sb, shared);
        // SAFETY: a reply of `size` bytes in the send buffer.
        unsafe {
            mach_msg(
                sbuf.as_mut_ptr().cast(),
                MACH_SEND_MSG,
                size,
                0,
                MACH_PORT_NULL,
                0,
                MACH_PORT_NULL,
            )
        };
    }
}

/// The reply to the request in `rb`, written to `sb`; returns its size.
fn answer(rb: &[u8], sb: &mut [u8], shared: &Shared) -> u32 {
    let req: MsgHeader = rd(rb, 0);
    let size = (req.size as usize).min(rb.len());
    wr(
        sb,
        0,
        MsgHeader {
            bits: req.bits & 0x1f, // MACH_MSGH_BITS(REMOTE(bits), 0)
            size: 36,
            remote: req.remote,
            local: MACH_PORT_NULL,
            voucher: MACH_PORT_NULL,
            id: req.id.wrapping_add(100),
        },
    );
    let ndr: u64 = if size >= 32 { rd(rb, 24) } else { 0 };
    wr(sb, 24, ndr);
    let fail = |sb: &mut [u8], code: Kr| {
        wr(sb, 32, code);
        36
    };
    if req.id != RAISE_STATE_ID || req.bits & MACH_MSGH_BITS_COMPLEX != 0 || size < 48 {
        return fail(sb, MIG_BAD_ID);
    }
    let exception: i32 = rd(rb, 32);
    let ncodes = rd::<u32>(rb, 36) as usize;
    if ncodes > 2 || 48 + 8 * ncodes > size {
        return fail(sb, MIG_BAD_ID);
    }
    let flavor: i32 = rd(rb, 40 + 8 * ncodes);
    let words: u32 = rd(rb, 44 + 8 * ncodes);
    let state = 48 + 8 * ncodes;
    if words > 1296 || state + 4 * words as usize > size {
        return fail(sb, MIG_BAD_ID);
    }
    let ctx = shared.ctx.load(Ordering::Acquire);
    if exception != EXC_BAD_ACCESS
        || ncodes < 2
        || flavor != FLAVOR
        || words != STATE_WORDS
        || ctx.is_null()
    {
        shared.passed.fetch_add(1, Ordering::Relaxed);
        return fail(sb, KERN_FAILURE);
    }
    let addr: i64 = rd(rb, 48);
    let pc: u64 = rd(rb, state + PC_OFF);
    // SAFETY: the context the installer set; its thread is suspended in
    // the fault until we answer.
    let to = unsafe { (shared.handler)(ctx, pc, addr as u64) };
    let Some(to) = to else {
        shared.passed.fetch_add(1, Ordering::Relaxed);
        return fail(sb, KERN_FAILURE);
    };
    let n = 4 * words as usize;
    sb[44..44 + n].copy_from_slice(&rb[state..state + n]);
    wr(sb, 44 + PC_OFF, to);
    wr(sb, 32, KERN_SUCCESS);
    wr(sb, 36, flavor);
    wr(sb, 40, words);
    let total = (44 + n) as u32;
    wr(sb, 4, total);
    shared.handled.fetch_add(1, Ordering::Relaxed);
    total
}

// --------------------------------------------------------------- signals

/// The signal fallback (no thread exception port): `SIGSEGV`/`SIGBUS` on a
/// thread that set a handler and context go to them; any other is chained
/// to the handler that was there before (the crash it is).
pub mod signals {
    use super::*;
    use std::sync::Once;

    thread_local! {
        static HANDLER: Cell<Option<Handler>> = const { Cell::new(None) };
        static CTX: Cell<*mut c_void> = const { Cell::new(std::ptr::null_mut()) };
        static ALT_STACK: Cell<bool> = const { Cell::new(false) };
    }

    // SAFETY: all-zero is a valid sigaction (SIG_DFL, no flags).
    static mut PREV: [libc::sigaction; 2] = unsafe { std::mem::zeroed() };
    static INSTALL: Once = Once::new();
    const ALT_SIZE: usize = 256 << 10;

    /// Installs the process-wide handler (once).
    pub fn install() {
        INSTALL.call_once(|| {
            // SAFETY: PREV is written once, here, before the handler runs.
            unsafe {
                let mut act: libc::sigaction = std::mem::zeroed();
                act.sa_sigaction = on_signal as *const () as usize;
                act.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
                libc::sigemptyset(&mut act.sa_mask);
                let prev = &raw mut PREV;
                libc::sigaction(libc::SIGSEGV, &act, &mut (*prev)[0]);
                libc::sigaction(libc::SIGBUS, &act, &mut (*prev)[1]);
            }
        });
    }

    /// The calling thread's handler and context (null: none). The thread
    /// gets an alternate signal stack the first time: its code may run with
    /// SP pointing at something that is not a stack.
    pub fn set_thread(handler: Option<Handler>, ctx: *mut c_void) {
        if !ctx.is_null() && !ALT_STACK.with(Cell::get) {
            // SAFETY: a fresh private mapping kept for the thread's life.
            unsafe {
                let p = libc::mmap(
                    std::ptr::null_mut(),
                    ALT_SIZE,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                );
                if p != libc::MAP_FAILED {
                    let st = libc::stack_t {
                        ss_sp: p,
                        ss_flags: 0,
                        ss_size: ALT_SIZE,
                    };
                    libc::sigaltstack(&st, std::ptr::null_mut());
                }
            }
            ALT_STACK.with(|a| a.set(true));
        }
        HANDLER.with(|h| h.set(handler));
        CTX.with(|c| c.set(ctx));
    }

    extern "C" fn on_signal(sig: libc::c_int, info: *mut libc::siginfo_t, uc: *mut c_void) {
        let (h, ctx) = (HANDLER.with(Cell::get), CTX.with(Cell::get));
        if let (Some(h), false) = (h, ctx.is_null()) {
            // SAFETY: the kernel's siginfo and ucontext; the PC sits at a
            // fixed offset of the machine context (checked against the SDK).
            unsafe {
                let mc = *(uc as *const u8).add(UC_MCONTEXT_OFF).cast::<*mut u8>();
                let pc = mc.add(MCONTEXT_PC_OFF).cast::<u64>();
                let addr = (*info).si_addr as u64;
                if let Some(to) = h(ctx, *pc, addr) {
                    *pc = to;
                    return;
                }
            }
        }
        let i = (sig == libc::SIGBUS) as usize;
        // SAFETY: PREV was set before this handler was installed.
        unsafe {
            let prev = (&raw const PREV).read()[i];
            if prev.sa_sigaction == libc::SIG_DFL || prev.sa_sigaction == libc::SIG_IGN {
                libc::signal(sig, libc::SIG_DFL);
            } else if prev.sa_flags & libc::SA_SIGINFO != 0 {
                let f: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut c_void) =
                    std::mem::transmute(prev.sa_sigaction);
                f(sig, info, uc);
            } else {
                let f: extern "C" fn(libc::c_int) = std::mem::transmute(prev.sa_sigaction);
                f(sig);
            }
        }
    }
}

// ------------------------------------------------------------ self-test

#[cfg(target_arch = "aarch64")]
std::arch::global_asm!(
    ".text",
    ".p2align 2",
    ".globl _crate_mach_probe_load",
    ".globl _crate_mach_probe_site",
    ".globl _crate_mach_probe_recover",
    "_crate_mach_probe_load:",
    "_crate_mach_probe_site:",
    "ldr x0, [x0]",
    "ret",
    "_crate_mach_probe_recover:",
    "mov x0, #0xbad",
    "ret",
);

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    ".text",
    ".globl _crate_mach_probe_load",
    ".globl _crate_mach_probe_site",
    ".globl _crate_mach_probe_recover",
    "_crate_mach_probe_load:",
    "_crate_mach_probe_site:",
    "movq (%rdi), %rax",
    "ret",
    "_crate_mach_probe_recover:",
    "movl $0xbad, %eax",
    "ret",
    options(att_syntax)
);

unsafe extern "C" {
    fn crate_mach_probe_load(addr: u64) -> u64;
    static crate_mach_probe_site: u8;
    static crate_mach_probe_recover: u8;
}

const RECOVERED: u64 = 0xbad;
const MAPPED: u64 = 0x600d;
const STUCK: u64 = 0x5eed;

struct Test {
    base: u64,
    page: u64,
    /// 0: send the load to its recovery path; 1: map the page and retry.
    mode: AtomicU32,
    calls: AtomicU32,
}

fn map_scratch(at: u64, page: u64, value: u64) -> bool {
    let mut addr = at as usize;
    // SAFETY: our own reservation, replaced by an anonymous page.
    let kr = unsafe {
        vm_map(
            task(),
            &mut addr,
            page as usize,
            0,
            VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
            MACH_PORT_NULL,
            0,
            0,
            VM_PROT_READ | VM_PROT_WRITE,
            VM_PROT_READ | VM_PROT_WRITE,
            VM_INHERIT_NONE,
        )
    };
    if kr != KERN_SUCCESS {
        return false;
    }
    // SAFETY: just mapped, writable.
    unsafe { std::ptr::write_volatile(at as *mut u64, value) };
    true
}

unsafe fn test_handler(ctx: *mut c_void, pc: u64, addr: u64) -> Option<u64> {
    // SAFETY: the self-test's context, alive while it runs.
    let t = unsafe { &*(ctx as *const Test) };
    let site = &raw const crate_mach_probe_site as u64;
    if pc != site || addr.wrapping_sub(t.base) >= 2 * t.page {
        return None;
    }
    let page = addr & !(t.page - 1);
    if t.calls.fetch_add(1, Ordering::Relaxed) >= 4 {
        // The new PC (or the mapping) did not take: let the load succeed,
        // so the test ends and reports it.
        return map_scratch(page, t.page, STUCK).then_some(pc);
    }
    match t.mode.load(Ordering::Relaxed) {
        0 => Some(&raw const crate_mach_probe_recover as u64),
        _ => map_scratch(page, t.page, MAPPED).then_some(pc),
    }
}

/// How fault delivery behaved in `self_test`: microseconds for a fault sent
/// to another PC, and for a fault that mapped a page and retried.
#[derive(Clone, Copy, Debug)]
pub struct Delivery {
    pub redirect_us: f64,
    pub map_us: f64,
}

/// Proves fault delivery on a fresh thread before anything relies on it: a
/// load from a reserved page faults, the handler (through a Mach exception
/// port with `mach`, else the signal handler) first moves the PC to a
/// recovery path, then maps the page and retries. Any deviation is an error.
/// If delivery does not reach us at all, the fault goes where it would
/// without us: with a debugger attached, to the debugger.
pub fn self_test(mach: bool) -> Result<Delivery, String> {
    std::thread::Builder::new()
        .name("crate-fastmem-test".into())
        .spawn(move || self_test_here(mach))
        .map_err(|e| format!("test thread: {e}"))?
        .join()
        .map_err(|_| "test thread panicked".to_string())?
}

fn self_test_here(mach: bool) -> Result<Delivery, String> {
    let page = page_size();
    let base = reserve(None, 2 * page).map_err(|kr| format!("reserving a test page: {kr:#x}"))?;
    let test = Test {
        base,
        page,
        mode: AtomicU32::new(0),
        calls: AtomicU32::new(0),
    };
    let ctx = &test as *const Test as *mut c_void;
    let catcher = if mach {
        let c = Catcher::install(test_handler)?;
        c.set_ctx(ctx);
        Some(c)
    } else {
        signals::install();
        signals::set_thread(Some(test_handler), ctx);
        None
    };
    let run = |addr: u64| {
        let t = std::time::Instant::now();
        // SAFETY: the probe loads one word; a fault there is handled above.
        let v = unsafe { crate_mach_probe_load(addr) };
        (v, t.elapsed().as_secs_f64() * 1e6)
    };
    let (v1, t1) = run(base);
    let c1 = test.calls.swap(0, Ordering::Relaxed);
    test.mode.store(1, Ordering::Relaxed);
    let (v2, t2) = run(base + page);
    let c2 = test.calls.load(Ordering::Relaxed);
    match catcher {
        Some(c) => drop(c),
        None => signals::set_thread(None, std::ptr::null_mut()),
    }
    release(base, 2 * page);
    let how = if mach { "exception port" } else { "signal" };
    if v1 != RECOVERED || c1 != 1 {
        return Err(format!(
            "{how}: a fault sent to another PC returned {v1:#x} after {c1} faults (PC change ignored?)"
        ));
    }
    let v2 = v2 & 0xffff;
    if v2 != MAPPED || c2 != 1 {
        return Err(format!(
            "{how}: a fault that mapped its page returned {v2:#x} after {c2} faults"
        ));
    }
    Ok(Delivery {
        redirect_us: t1,
        map_us: t2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_memory_entry_maps_twice_and_shares_its_pages() {
        let page = page_size();
        let e = MemEntry::new(4 * page).unwrap();
        let a = map_entry(e.port, 0, 4 * page, None, true).unwrap();
        // A window: reserved, then one page of the entry replaces a piece.
        let w = reserve(None, 16 * page).unwrap();
        assert_eq!(
            map_entry(e.port, 2 * page, page, Some(w + 5 * page), true).unwrap(),
            w + 5 * page
        );
        // SAFETY: both mapped, writable.
        unsafe {
            std::ptr::write_volatile((a + 2 * page + 16) as *mut u64, 0x1234);
            assert_eq!(
                std::ptr::read_volatile((w + 5 * page + 16) as *const u64),
                0x1234
            );
            std::ptr::write_volatile((w + 5 * page + 24) as *mut u64, 0x5678);
            assert_eq!(
                std::ptr::read_volatile((a + 2 * page + 24) as *const u64),
                0x5678
            );
        }
        // Read-only mapping, then reserved again (atomically, no gap).
        assert_eq!(
            map_entry(e.port, 3 * page, page, Some(w + 6 * page), false).unwrap(),
            w + 6 * page
        );
        assert!(make_read_only(w + 5 * page, page));
        assert_eq!(reserve(Some(w + 5 * page), 2 * page).unwrap(), w + 5 * page);
        release(w, 16 * page);
        release(a, 4 * page);
    }

    #[test]
    fn self_test_with_an_exception_port() {
        let d = self_test(true).unwrap();
        eprintln!("mach: {d:?}");
    }

    #[test]
    fn self_test_with_signals() {
        let d = self_test(false).unwrap();
        eprintln!("signals: {d:?}");
    }

    #[test]
    fn a_fault_that_is_not_ours_is_passed_on() {
        // A catcher whose handler declines: the fault must reach the signal
        // handler (the next in line without a debugger).
        unsafe fn decline(_: *mut c_void, _: u64, _: u64) -> Option<u64> {
            None
        }
        let r = std::thread::spawn(|| {
            let page = page_size();
            let base = reserve(None, 2 * page).unwrap();
            let test = Test {
                base,
                page,
                mode: AtomicU32::new(0),
                calls: AtomicU32::new(0),
            };
            let c = Catcher::install(decline).unwrap();
            c.set_ctx(1 as *mut c_void);
            signals::install();
            signals::set_thread(Some(test_handler), &test as *const Test as *mut c_void);
            // SAFETY: handled by the signal path.
            let v = unsafe { crate_mach_probe_load(base) };
            let counts = c.counts();
            drop(c);
            signals::set_thread(None, std::ptr::null_mut());
            release(base, 2 * page);
            (v, counts)
        })
        .join()
        .unwrap();
        assert_eq!(r.0, RECOVERED);
        assert_eq!(r.1, (0, 1));
    }

    #[test]
    fn many_catchers_come_and_go() {
        for _ in 0..50 {
            std::thread::spawn(|| {
                let c = Catcher::install(test_handler).unwrap();
                drop(c);
            })
            .join()
            .unwrap();
        }
        self_test(true).unwrap();
    }

    #[test]
    fn the_largest_reservation_is_large() {
        let b = largest_reservation(1 << 40);
        eprintln!("largest reservation: {} GiB", b >> 30);
        assert!(b >= 1 << 30);
    }

    #[test]
    fn a_debugger_is_seen() {
        eprintln!("debugger attached: {}", debugger_attached());
    }

    fn footprint() -> u64 {
        unsafe extern "C" {
            fn task_info(task: Port, flavor: i32, info: *mut i32, count: *mut u32) -> Kr;
        }
        let mut info = [0u64; 64];
        let mut count = 128u32;
        // SAFETY: TASK_VM_INFO (22) into a buffer of `count` words.
        let kr = unsafe { task_info(task(), 22, info.as_mut_ptr().cast(), &mut count) };
        assert_eq!(kr, 0);
        info[18] // phys_footprint
    }

    /// Run by hand: how a memory entry's pages count in the footprint, and
    /// what a window sees after MADV_FREE_REUSABLE on the main mapping.
    #[test]
    #[ignore]
    fn memory_entry_footprint() {
        let len = 256u64 << 20;
        let f0 = footprint();
        let e = MemEntry::new(len).unwrap();
        let a = map_entry(e.port, 0, len, None, true).unwrap();
        for off in (0..len).step_by(4096) {
            // SAFETY: mapped, writable.
            unsafe { std::ptr::write_volatile((a + off) as *mut u64, off | 1) };
        }
        let f1 = footprint();
        let page = page_size();
        let w = reserve(None, 1 << 30).unwrap();
        map_entry(e.port, 0, 64 * page, Some(w), true).unwrap();
        // SAFETY: our own mapping.
        let rc = unsafe { libc::madvise(a as *mut c_void, len as usize, libc::MADV_FREE_REUSABLE) };
        let f2 = footprint();
        // SAFETY: mapped.
        let (seen_w, seen_a) = unsafe {
            (
                std::ptr::read_volatile((w + 8 * page) as *const u64),
                std::ptr::read_volatile((a + 8 * page) as *const u64),
            )
        };
        eprintln!(
            "footprint MiB: before {}, touched entry {}, after FREE_REUSABLE (rc {rc}) {}; window/main read {:#x}/{:#x} (wrote {:#x})",
            f0 >> 20,
            f1 >> 20,
            f2 >> 20,
            seen_w,
            seen_a,
            (8 * page) | 1
        );
        release(w, 1 << 30);
        release(a, len);
    }
}
