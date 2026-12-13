// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The machine model every part of crate shares: guest memory, CPUs, buses and
//! interrupts, and the traits that machines, devices, CPU backends and host
//! backends implement. Nothing here knows which guest runs.

pub mod block;
pub mod board;
pub mod bus;
pub mod cpu;
pub mod display;
pub mod error;
pub mod gpu;
pub mod irq;
pub mod log;
pub mod memory;
pub mod net;
pub mod psci;
pub mod run;
pub mod window;

pub use error::{Error, Result};

/// Runs `f` where a panic must not unwind: in an `extern "C"` function
/// (translated code's helpers, libslirp's and virglrenderer's callbacks),
/// unwinding out aborts the whole process. A panic is logged (the panic
/// hook has printed it) and gives `None`, so the caller can stop the
/// machine with an error instead.
pub fn catch_panic<R>(what: &str, f: impl FnOnce() -> R) -> Option<R> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => Some(r),
        Err(_) => {
            crate::error!("panic in {what}; carrying on without it");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn catch_panic_returns_the_value_or_none_on_a_panic() {
        assert_eq!(super::catch_panic("a test", || 7), Some(7));
        assert_eq!(
            super::catch_panic("a test", || -> u32 { panic!("a device bug") }),
            None
        );
    }
}
