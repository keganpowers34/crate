// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A USB/IP server: it hands USB devices to a Linux guest, which attaches them
//! with its own vhci_hcd driver, so no controller has to be emulated.
//!
//! The app owns the devices. It adds one to the [`Server`] when it is plugged
//! in and removes it when it is unplugged; the server speaks the protocol
//! (Documentation/usb/usbip_protocol.rst in Linux) on a loopback TCP port,
//! which a guest behind crate's user-mode network reaches at 10.0.2.2, and
//! turns the guest's requests into [`Request`]s for the device.
//!
//! Both ends are untrusted. The guest may send anything, so every length is
//! checked and bounded before memory is taken for it, and what a client can
//! have in flight is limited. A device may answer with anything, so its data
//! never exceeds what was asked for and its descriptors are parsed with bounds.
//!
//! Layers: [`wire`] (the protocol's bytes), [`descriptor`], [`server`]
//! (connections, transfers in flight, unlinks), [`pipes`] (what a host USB
//! stack that can only abort a whole pipe needs on top) and [`ffi`] (the C API,
//! `include/crate_usbip.h`).

pub mod descriptor;
pub mod device;
#[cfg(feature = "fake")]
pub mod fake;
pub mod ffi;
pub mod pipes;
pub mod server;
pub mod wire;

pub use device::{Buffer, Completion, Device, DeviceInfo, Interface, Request, Speed, Status};
pub use pipes::{Pipe, PipeDone, Pipes};
pub use server::{Event, Server};

use std::sync::{Mutex, MutexGuard};

/// Locks `m` even if a thread panicked holding it: the state is kept valid
/// between statements, and one bad transfer must not take the server down.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
