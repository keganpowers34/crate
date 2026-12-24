// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What the server needs to know about a USB device and what it asks of one.

use std::sync::Arc;

use crate::descriptor;

/// The speeds, with the numbers USB/IP (and Linux) give them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Speed {
    Low = 1,
    Full = 2,
    High = 3,
    Super = 5,
    SuperPlus = 6,
}

impl Speed {
    pub fn from_number(n: u32) -> Option<Speed> {
        Some(match n {
            1 => Speed::Low,
            2 => Speed::Full,
            3 => Speed::High,
            5 => Speed::Super,
            6 => Speed::SuperPlus,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Interface {
    pub class: u8,
    pub subclass: u8,
    pub protocol: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    /// "BUS-PORT", which the client imports the device by. The server sets it.
    pub busid: String,
    pub bus: u16,
    /// Different every time a device is plugged in. The server sets it.
    pub number: u16,
    pub speed: Speed,
    pub vendor: u16,
    pub product: u16,
    pub release: u16,
    pub class: u8,
    pub subclass: u8,
    pub protocol: u8,
    pub configuration: u8,
    pub configurations: u8,
    pub interfaces: Vec<Interface>,
}

impl DeviceInfo {
    /// From the device's own descriptors: 18 bytes of device descriptor and a
    /// whole configuration (its header, interfaces and endpoints).
    pub fn from_descriptors(
        device: &[u8],
        configuration: &[u8],
        speed: Speed,
    ) -> Result<DeviceInfo, &'static str> {
        let d = descriptor::device(device)?;
        let c = descriptor::configuration(configuration)?;
        Ok(DeviceInfo {
            busid: String::new(),
            bus: 0,
            number: 0,
            speed,
            vendor: d.vendor,
            product: d.product,
            release: d.release,
            class: d.class,
            subclass: d.subclass,
            protocol: d.protocol,
            configuration: c.value,
            configurations: d.configurations,
            interfaces: c.interfaces,
        })
    }

    /// How a transfer names the device: `(bus << 16) | number`.
    pub fn devid(&self) -> u32 {
        u32::from(self.bus) << 16 | u32::from(self.number)
    }
}

/// How a transfer ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    /// Ended by a cancel (or an abort of its pipe).
    Cancelled,
    /// The endpoint answered with STALL.
    Stall,
    /// The device is gone.
    Gone,
    Timeout,
    /// The device sent more than fits.
    Overflow,
    NoMemory,
    Invalid,
    /// There is no such endpoint, or the host stack won't do this.
    Unsupported,
    /// Any other failure on the bus.
    Io,
}

impl Status {
    /// As Linux's USB drivers expect it (Documentation/driver-api/usb/error-codes.rst).
    pub fn errno(self) -> i32 {
        match self {
            Status::Ok => 0,
            Status::Cancelled => -104,  // ECONNRESET
            Status::Stall => -32,       // EPIPE
            Status::Gone => -108,       // ESHUTDOWN
            Status::Timeout => -110,    // ETIMEDOUT
            Status::Overflow => -75,    // EOVERFLOW
            Status::NoMemory => -12,    // ENOMEM
            Status::Invalid => -22,     // EINVAL
            Status::Unsupported => -38, // ENOSYS
            Status::Io => -71,          // EPROTO
        }
    }
}

/// A read that got less than asked for though the guest forbade it: EREMOTEIO.
pub(crate) const SHORT_READ: i32 = -121;

/// Data on its way to the device; cheap to clone.
#[derive(Clone, Debug, Default)]
pub struct Buffer {
    bytes: Arc<Vec<u8>>,
    start: usize,
    end: usize,
}

impl Buffer {
    pub fn new(bytes: Vec<u8>) -> Buffer {
        let end = bytes.len();
        Buffer { bytes: Arc::new(bytes), start: 0, end }
    }

    /// Up to `len` bytes from `at`, without copying.
    pub fn slice(&self, at: usize, len: usize) -> Buffer {
        let start = (self.start + at).min(self.end);
        let end = start.saturating_add(len).min(self.end);
        Buffer { bytes: self.bytes.clone(), start, end }
    }
}

impl std::ops::Deref for Buffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes[self.start..self.end]
    }
}

/// What the guest wants done. Endpoint numbers are addresses: bit 7 is set for
/// one the device sends on.
#[derive(Clone, Debug)]
pub enum Request {
    /// Any control transfer but the three below, which a host's USB stack has
    /// to do itself to keep its own state right. For a read, `length` is how
    /// much may come back; for a write, `data` is as long as the setup says.
    Control { setup: [u8; 8], data: Buffer, length: usize },
    SetConfiguration { value: u8 },
    SetInterface { interface: u8, alternate: u8 },
    ClearHalt { endpoint: u8 },
    /// Bulk or interrupt.
    Read { endpoint: u8, length: usize },
    /// Bulk or interrupt. With `zero_packet`, data that fills its last packet
    /// is followed by an empty one.
    Write { endpoint: u8, data: Buffer, zero_packet: bool },
}

impl Request {
    /// The pipe it goes through: 0 for the control endpoint, else the address.
    pub fn pipe(&self) -> u8 {
        match self {
            Request::Read { endpoint, .. } | Request::Write { endpoint, .. } => *endpoint,
            _ => 0,
        }
    }

    /// The data the guest may get back.
    pub fn read_length(&self) -> usize {
        match self {
            Request::Control { length, .. } | Request::Read { length, .. } => *length,
            _ => 0,
        }
    }
}

/// Ends one transfer, exactly once: dropping it without a result ends it with
/// [`Status::Gone`].
pub struct Completion(Option<Finish>);

type Finish = Box<dyn FnOnce(Status, usize, Vec<u8>) + Send>;

impl Completion {
    pub fn new(f: impl FnOnce(Status, usize, Vec<u8>) + Send + 'static) -> Completion {
        Completion(Some(Box::new(f)))
    }

    /// A read's end, with what it got.
    pub fn read(self, status: Status, data: Vec<u8>) {
        self.finish(status, data.len(), data);
    }

    /// A write's end, with how much was taken.
    pub fn wrote(self, status: Status, actual: usize) {
        self.finish(status, actual, Vec::new());
    }

    pub fn finish(mut self, status: Status, actual: usize, data: Vec<u8>) {
        if let Some(f) = self.0.take() {
            f(status, actual, data);
        }
    }
}

impl Drop for Completion {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f(Status::Gone, 0, Vec::new());
        }
    }
}

/// A device the server can hand out. Its methods must not block for long:
/// they are called from the thread that reads the guest's requests.
pub trait Device: Send + Sync + 'static {
    /// Starts a transfer. Transfers on one endpoint are to be done in the order
    /// they are submitted. `done` may be called from any thread, also from
    /// within this call.
    fn submit(&self, id: u64, request: Request, done: Completion);

    /// Ends the transfer `id` early, if it is still going on. It must still be
    /// completed: with [`Status::Cancelled`], or as what it was if it was done
    /// before the cancel took effect.
    fn cancel(&self, id: u64);

    /// A client imported the device.
    fn attached(&self) {}

    /// The client is gone and none of its transfers is left.
    fn detached(&self) {}
}
