// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Diagnosis only (`CRATE_JIT_TIMELINE=path`): what each CPU's engine did
//! and when, in ticks of the counter the guest reads too (CNTVCT_EL0), so a
//! guest program's slow stretch can be matched with it. Records of 24 bytes
//! (start u64, value u64, ticks u32, kind u16, cpu u16), one file a CPU.

use std::cell::UnsafeCell;
use std::sync::OnceLock;

#[derive(Clone, Copy)]
#[repr(u16)]
pub enum K {
    Translate = 1,
    Fault = 2,
    Map = 3,
    Unmap = 4,
    Clear = 5,
    Wait = 6,
    FlushAll = 7,
    Forget = 8,
    Promote = 9,
    Rest = 10,
    Wake = 11,
    Space = 12,
    Thread = 13,
    Retire = 14,
    Remote = 15,
    Irq = 16,
    Sleep = 17,
    Reval = 18,
    Tlbi = 19,
    Reset = 20,
    Overflow = 21,
    Freq = 22,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ev {
    start: u64,
    value: u64,
    ticks: u32,
    kind: u16,
    cpu: u16,
}

struct Log {
    evs: Vec<Ev>,
    cpu: u16,
    thread: u64,
}

thread_local! {
    static LOG: UnsafeCell<Log> = const { UnsafeCell::new(Log { evs: Vec::new(), cpu: 0, thread: 0 }) };
}

fn path() -> Option<&'static str> {
    static P: OnceLock<Option<String>> = OnceLock::new();
    P.get_or_init(|| std::env::var("CRATE_JIT_TIMELINE").ok().filter(|p| !p.is_empty()))
        .as_deref()
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| path().is_some())
}

#[inline]
fn counter() -> u64 {
    let v: u64;
    // SAFETY: reads the counter.
    unsafe { std::arch::asm!("isb", "mrs {}, cntvct_el0", out(reg) v, options(nomem, nostack)) };
    v
}

/// Now, or 0 when off.
pub fn now() -> u64 {
    if on() { counter() } else { 0 }
}

/// Something of `kind` that began at `start` (`now`) ends.
pub fn ev(kind: K, start: u64, value: u64) {
    if !on() {
        return;
    }
    let end = counter();
    let start = if start == 0 { end } else { start };
    LOG.with(|l| {
        // SAFETY: this thread's own; the fault handler, which may interrupt
        // translated code but never this function, uses it too.
        let l = unsafe { &mut *l.get() };
        if l.evs.capacity() == 0 {
            l.evs.reserve(4 << 20);
        }
        if l.evs.len() < 4 << 20 {
            let cpu = l.cpu;
            l.evs.push(Ev { start, value, ticks: (end - start).min(u32::MAX as u64) as u32, kind: kind as u16, cpu });
        }
    });
}

/// The guest thread that runs (its TPIDR_EL0), logged when it changes.
pub fn thread(tpidr: u64) {
    if !on() {
        return;
    }
    let changed = LOG.with(|l| {
        // SAFETY: as in `ev`.
        let l = unsafe { &mut *l.get() };
        std::mem::replace(&mut l.thread, tpidr) != tpidr
    });
    if changed {
        ev(K::Thread, 0, tpidr);
    }
}

pub fn begin(cpu: usize) {
    if !on() {
        return;
    }
    LOG.with(|l| {
        // SAFETY: as in `ev`.
        unsafe { (*l.get()).cpu = cpu as u16 }
    });
    let f: u64;
    // SAFETY: reads the counter's frequency.
    unsafe { std::arch::asm!("mrs {}, cntfrq_el0", out(reg) f, options(nomem, nostack)) };
    ev(K::Freq, 0, f);
}

pub fn end(cpu: usize) {
    let Some(p) = path() else { return };
    LOG.with(|l| {
        // SAFETY: as in `ev`.
        let l = unsafe { &*l.get() };
        // SAFETY: plain records without padding.
        let b = unsafe { std::slice::from_raw_parts(l.evs.as_ptr().cast::<u8>(), std::mem::size_of_val(&l.evs[..])) };
        let _ = std::fs::write(format!("{p}.{cpu}"), b);
    });
}
