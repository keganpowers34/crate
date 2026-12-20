// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The translator, the CPU backend for hosts without a hypervisor. Guest code
//! is translated a block at a time: most instructions are copied into host
//! code as they are, and those that touch the machine (loads and stores,
//! branches, system registers, exceptions) are rewritten.

pub mod asm;
pub mod backend;
pub mod cache;
pub mod decode;
pub mod emit;
mod fastmem;
mod mem;
pub mod mmu;
pub mod pcache;
pub mod sha256;
pub mod smp;
pub mod state;
pub mod translate;

/// Fastmem for the next machine, and what it found (see `fastmem`).
pub use fastmem::{
    LAZY_DEFAULT as FASTMEM_LAZY_DEFAULT, configure as fastmem_configure, set_lazy as fastmem_set_lazy,
    status as fastmem_status,
};
