// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The network behind a network device: Ethernet frames in and out.

use std::sync::Arc;

/// The MTU of plain Ethernet, which every backend takes and makes.
pub const ETHERNET_MTU: u16 = 1500;

/// Where a backend delivers frames for the guest. Called on the backend's own
/// thread; a device that has nowhere to put a frame drops it, as a NIC with a
/// full ring does.
pub trait FrameSink: Send + Sync {
    fn deliver(&self, frame: &[u8]);
    /// The backend has delivered everything it has for now. A device may
    /// hold back its interrupt between deliveries until this, if the
    /// backend's [`NetBackend::flushes`] says it calls it.
    fn flush(&self) {}
    /// Whether the device would rather the backend stopped making frames for
    /// the guest for now (its receive buffers are full and frames are
    /// waiting). The backend hears from [`NetBackend::rx_ready`] when that
    /// may have changed; it need not listen, the device then drops what
    /// does not fit.
    fn congested(&self) -> bool {
        false
    }
}

pub trait NetBackend: Send + Sync {
    /// Starts delivering frames to `sink`. Called once, when the device is
    /// built.
    fn start(&self, sink: Arc<dyn FrameSink>);
    /// A frame from the guest. Must not block for long: it runs on a vCPU.
    fn send(&self, frame: &[u8]);
    /// The largest IP packet (MTU) the backend takes from the guest and
    /// sends it. The device tells the guest this one when it is bigger than
    /// Ethernet's.
    fn mtu(&self) -> u16 {
        ETHERNET_MTU
    }
    /// Whether the backend calls [`FrameSink::flush`] after each burst of
    /// deliveries.
    fn flushes(&self) -> bool {
        false
    }
    /// The guest gave the device receive buffers: a backend that paused for
    /// [`FrameSink::congested`] may go on.
    fn rx_ready(&self) {}
}
