// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The C API, declared in `include/crate_usbip.h`.
//!
//! Every pointer is checked, enumerations arrive as plain integers and are
//! checked too, and no panic crosses into C.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::device::{DeviceInfo, Request, Speed, Status};
use crate::pipes::{DEPTH, Pipe, PipeDone, Pipes};
use crate::server::{Event, Server};
use crate::{descriptor, lock};

/// `crate_usbip_kind`.
const CONTROL: u32 = 0;
const SET_CONFIGURATION: u32 = 1;
const SET_INTERFACE: u32 = 2;
const CLEAR_HALT: u32 = 3;
const READ: u32 = 4;
const WRITE: u32 = 5;

/// `crate_usbip_event`.
const LISTENING: u32 = 0;
const LISTEN_FAILED: u32 = 1;
const ATTACHED: u32 = 2;
const DETACHED: u32 = 3;

/// `crate_usbip_transfer`.
#[repr(C)]
pub struct Transfer {
    pub id: u64,
    pub device: u32,
    pub kind: u32,
    pub slot: u32,
    pub length: u32,
    pub data: *const u8,
    pub setup: [u8; 8],
    pub pipe: u8,
    pub value: u8,
    pub interface: u8,
}

/// `crate_usbip_callbacks`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Callbacks {
    size: usize,
    context: *mut c_void,
    max_length: u32,
    start: Option<unsafe extern "C" fn(*mut c_void, *const Transfer)>,
    abort: Option<unsafe extern "C" fn(*mut c_void, u32, u8)>,
    event: Option<unsafe extern "C" fn(*mut c_void, u32, u32)>,
}

impl Callbacks {
    pub fn new(
        context: *mut c_void,
        max_length: u32,
        start: unsafe extern "C" fn(*mut c_void, *const Transfer),
        abort: unsafe extern "C" fn(*mut c_void, u32, u8),
        event: unsafe extern "C" fn(*mut c_void, u32, u32),
    ) -> Callbacks {
        Callbacks {
            size: size_of::<Callbacks>(),
            context,
            max_length,
            start: Some(start),
            abort: Some(abort),
            event: Some(event),
        }
    }
}

// SAFETY: the header asks for a context and functions that any thread can use.
unsafe impl Send for Callbacks {}
// SAFETY: as above.
unsafe impl Sync for Callbacks {}

/// `crate_usbip_server`.
pub struct Handle {
    server: Server,
    shared: Arc<Shared>,
}

struct Shared {
    callbacks: Callbacks,
    table: Mutex<Table>,
    last_id: AtomicU64,
}

#[derive(Default)]
struct Table {
    /// Transfers the app has been given and not yet completed.
    started: HashMap<u64, (u32, PipeDone)>,
    /// Devices the app still has. The transfers of others end here.
    plugged: HashSet<u32>,
}

impl Shared {
    /// Forgets a device, or all of them, and ends what the app has of it.
    fn unplug(&self, device: Option<u32>) {
        let mut table = lock(&self.table);
        table.plugged.retain(|d| device.is_some_and(|x| x != *d));
        let ids: Vec<u64> = table
            .started
            .iter()
            .filter(|(_, t)| device.is_none_or(|x| x == t.0))
            .map(|(id, _)| *id)
            .collect();
        let gone: Vec<_> = ids.iter().filter_map(|id| table.started.remove(id)).collect();
        drop(table);
        // Each ends as gone, which starts the next one, which start() ends.
        drop(gone);
    }
}

struct Remote {
    shared: Arc<Shared>,
    /// The number the server gave the device, set before anyone can import it.
    number: Arc<AtomicU32>,
    packets: Vec<(u8, u16)>,
}

impl Pipe for Remote {
    fn max_length(&self) -> usize {
        self.shared.callbacks.max_length as usize
    }

    fn packet(&self, pipe: u8) -> usize {
        self.packets.iter().find(|p| p.0 == pipe).map_or(0, |p| usize::from(p.1))
    }

    fn start(&self, slot: usize, request: Request, done: PipeDone) {
        let device = self.number.load(Ordering::Acquire);
        let mut t = Transfer {
            id: self.shared.last_id.fetch_add(1, Ordering::Relaxed) + 1,
            device,
            kind: CONTROL,
            slot: slot as u32,
            length: request.read_length() as u32,
            data: std::ptr::null(),
            setup: [0; 8],
            pipe: request.pipe(),
            value: 0,
            interface: 0,
        };
        // Lives until the callback has returned.
        let bytes = match request {
            Request::Control { setup, data, .. } => {
                t.setup = setup;
                Some(data)
            }
            Request::SetConfiguration { value } => {
                (t.kind, t.value) = (SET_CONFIGURATION, value);
                None
            }
            Request::SetInterface { interface, alternate } => {
                (t.kind, t.interface, t.value) = (SET_INTERFACE, interface, alternate);
                None
            }
            Request::ClearHalt { endpoint } => {
                (t.kind, t.value) = (CLEAR_HALT, endpoint);
                None
            }
            Request::Read { .. } => {
                t.kind = READ;
                None
            }
            Request::Write { data, .. } => {
                t.kind = WRITE;
                Some(data)
            }
        };
        if let Some(bytes) = &bytes
            && !bytes.is_empty()
        {
            t.data = bytes.as_ptr();
            t.length = bytes.len() as u32;
        }
        {
            let mut table = lock(&self.shared.table);
            if !table.plugged.contains(&device) {
                drop(table);
                drop(done);
                return;
            }
            table.started.insert(t.id, (device, done));
        }
        if let Some(start) = self.shared.callbacks.start {
            // SAFETY: the transfer and its data live until the call returns.
            unsafe { start(self.shared.callbacks.context, &t) };
        }
    }

    fn abort(&self, pipe: u8) {
        if let Some(abort) = self.shared.callbacks.abort {
            // SAFETY: a callback of the app's with its own context.
            unsafe { abort(self.shared.callbacks.context, self.number.load(Ordering::Acquire), pipe) };
        }
    }
}

fn guard<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

/// Copies `message` with its final zero into the caller's buffer, cut to fit.
///
/// # Safety
/// `error` is null or points to `size` writable bytes.
unsafe fn explain(error: *mut c_char, size: usize, message: &str) {
    if error.is_null() || size == 0 {
        return;
    }
    let n = message.len().min(size - 1);
    // SAFETY: n + 1 <= size bytes are writable, as the caller promises.
    unsafe {
        std::ptr::copy_nonoverlapping(message.as_ptr().cast(), error, n);
        *error.add(n) = 0;
    }
}

/// # Safety
/// As `include/crate_usbip.h` says.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crate_usbip_server_new(
    callbacks: *const Callbacks,
    port: u16,
    error: *mut c_char,
    error_size: usize,
) -> *mut Handle {
    guard(std::ptr::null_mut(), || {
        // SAFETY: null or a valid size field, which comes first.
        let size = unsafe { callbacks.cast::<usize>().as_ref() };
        if size.is_none_or(|s| *s < size_of::<Callbacks>()) {
            // SAFETY: the caller's buffer.
            unsafe { explain(error, error_size, "callbacks are missing or from an older header") };
            return std::ptr::null_mut();
        }
        // SAFETY: at least as large as this library's Callbacks, as checked.
        let callbacks = unsafe { *callbacks };
        if callbacks.start.is_none() || callbacks.abort.is_none() || callbacks.max_length < 1024 {
            // SAFETY: the caller's buffer.
            unsafe { explain(error, error_size, "start, abort and max_length (at least 1024) are needed") };
            return std::ptr::null_mut();
        }
        let shared = Arc::new(Shared { callbacks, table: Mutex::default(), last_id: AtomicU64::new(0) });
        let server = Server::new(port, move |event| {
            // Taken whole, so that the closure is Send as Callbacks is.
            let callbacks = &{ callbacks };
            let (kind, value) = match event {
                Event::Listening(port) => (LISTENING, u32::from(port)),
                Event::ListenFailed(_) => (LISTEN_FAILED, 0),
                Event::Attached(n) => (ATTACHED, u32::from(n)),
                Event::Detached(n) => (DETACHED, u32::from(n)),
            };
            if let Some(f) = callbacks.event {
                // SAFETY: a callback of the app's with its own context.
                unsafe { f(callbacks.context, kind, value) };
            }
        });
        match server {
            Ok(server) => Box::into_raw(Box::new(Handle { server, shared })),
            Err(e) => {
                // SAFETY: the caller's buffer.
                unsafe { explain(error, error_size, &e.to_string()) };
                std::ptr::null_mut()
            }
        }
    })
}

/// # Safety
/// `server` is null or from `crate_usbip_server_new` and not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crate_usbip_server_free(server: *mut Handle) {
    if server.is_null() {
        return;
    }
    // SAFETY: it came from Box::into_raw, once.
    let handle = unsafe { Box::from_raw(server) };
    guard((), || {
        // What the app hasn't completed ends as gone, or the server would wait
        // for it.
        handle.shared.unplug(None);
        drop(handle);
    });
}

/// # Safety
/// `server` is null or a live server.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crate_usbip_server_port(server: *const Handle) -> u16 {
    // SAFETY: null or live, as the caller promises.
    unsafe { server.as_ref() }.map_or(0, |h| h.server.port())
}

/// # Safety
/// The descriptors are readable for their lengths; `busid` is null or has room
/// for 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crate_usbip_server_add(
    server: *mut Handle,
    speed: u32,
    device: *const u8,
    device_length: usize,
    configuration: *const u8,
    configuration_length: usize,
    busid: *mut c_char,
) -> c_int {
    guard(-1, || {
        // SAFETY: null or live, as the caller promises.
        let (Some(h), Some(speed)) = (unsafe { server.as_ref() }, Speed::from_number(speed)) else { return -1 };
        if device.is_null() || configuration.is_null() || device_length > 1 << 16 || configuration_length > 1 << 16 {
            return -1;
        }
        // SAFETY: not null, and readable for these lengths, as the caller promises.
        let (d, c) = unsafe {
            (
                std::slice::from_raw_parts(device, device_length),
                std::slice::from_raw_parts(configuration, configuration_length),
            )
        };
        let Ok(info) = DeviceInfo::from_descriptors(d, c, speed) else { return -1 };
        let packets = descriptor::configuration(c).map(|c| c.endpoints).unwrap_or_default();
        let number = Arc::new(AtomicU32::new(0));
        let remote = Remote { shared: h.shared.clone(), number: number.clone(), packets };
        let added = h.server.add_with(info, Arc::new(Pipes::new(remote)), |n| {
            number.store(u32::from(n), Ordering::Release);
            lock(&h.shared.table).plugged.insert(u32::from(n));
        });
        let Ok(n) = added else { return -1 };
        if !busid.is_null() {
            // SAFETY: room for 32 bytes, as the caller promises.
            unsafe { explain(busid, crate::wire::BUSID, &format!("1-{n}")) };
        }
        c_int::from(n)
    })
}

/// # Safety
/// `server` is null or a live server.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crate_usbip_server_remove(server: *mut Handle, device: u32) {
    guard((), || {
        // SAFETY: null or live, as the caller promises.
        let Some(h) = (unsafe { server.as_ref() }) else { return };
        if let Ok(n) = u16::try_from(device) {
            h.server.remove(n);
        }
        h.shared.unplug(Some(device));
    })
}

/// # Safety
/// `server` is null or a live server.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crate_usbip_server_disconnect(server: *mut Handle, device: u32) {
    guard((), || {
        // SAFETY: null or live, as the caller promises.
        if let (Some(h), Ok(n)) = (unsafe { server.as_ref() }, u16::try_from(device)) {
            h.server.disconnect(n);
        }
    })
}

/// # Safety
/// `server` is null or a live server; `data` is null or readable for `actual`
/// bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn crate_usbip_server_complete(
    server: *mut Handle,
    id: u64,
    status: u32,
    data: *const u8,
    actual: u32,
) {
    guard((), || {
        // SAFETY: null or live, as the caller promises.
        let Some(h) = (unsafe { server.as_ref() }) else { return };
        let Some((_, done)) = lock(&h.shared.table).started.remove(&id) else { return };
        let status = match status {
            0 => Status::Ok,
            1 => Status::Cancelled,
            2 => Status::Stall,
            3 => Status::Gone,
            4 => Status::Timeout,
            5 => Status::Overflow,
            6 => Status::NoMemory,
            7 => Status::Invalid,
            8 => Status::Unsupported,
            _ => Status::Io,
        };
        let actual = (actual as usize).min(crate::server::MAX_TRANSFER);
        let bytes = if data.is_null() {
            Vec::new()
        } else {
            // SAFETY: readable for `actual` bytes, as the caller promises.
            unsafe { std::slice::from_raw_parts(data, actual) }.to_vec()
        };
        done.finish(status, actual, bytes);
    })
}

/// How many transfers of one pipe the app has at a time.
#[unsafe(no_mangle)]
pub extern "C" fn crate_usbip_slots() -> u32 {
    DEPTH as u32
}

/// What a status means, for logs.
#[unsafe(no_mangle)]
pub extern "C" fn crate_usbip_status_name(status: u32) -> *const c_char {
    const NAMES: [&CStr; 10] = [
        c"ok", c"cancelled", c"stall", c"gone", c"timeout", c"overflow", c"no memory", c"invalid",
        c"unsupported", c"I/O error",
    ];
    NAMES[(status as usize).min(9)].as_ptr()
}
