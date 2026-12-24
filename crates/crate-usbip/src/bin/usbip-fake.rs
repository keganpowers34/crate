// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Serves emulated USB devices over USB/IP, for testing a guest.
//!
//!     usbip-fake [--port N] [--rate BYTES] [--max-length N] [--rust-api] DEVICE...
//!
//! DEVICE: ch340, ftdi, cp210x, pl2303, acm, disk. The devices go through the C
//! API, as an app's do, unless `--rust-api` is given. The port after N takes
//! commands, one a line: `plug DEVICE`, `unplug NUMBER` (0: all), `list`,
//! `quit`; each is answered with one line.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_void};
use std::io::{BufRead, BufReader, Write};
use std::net::{Ipv4Addr, TcpListener};
use std::sync::{Arc, Mutex, OnceLock};

use crate_usbip::fake::{Chip, Disk, Fake, Serial};
use crate_usbip::ffi::{self, Callbacks, Handle, Transfer};
use crate_usbip::{Buffer, Completion, Pipe, Pipes, Request, Server};

struct Options {
    rate: Option<u32>,
    max_length: usize,
}

fn make(name: &str, serial: u32, o: &Options) -> Option<Fake> {
    if name == "disk" {
        return Some(Fake::new(Disk::new(16 << 20), o.max_length));
    }
    let chip = Chip::parse(name)?;
    Some(Fake::new(Serial::new(chip, &format!("CRATE{serial:04}"), o.rate), o.max_length))
}

trait Hub: Send + Sync {
    fn plug(&self, fake: Arc<Fake>) -> Result<u16, String>;
    fn unplug(&self, number: u16);
}

struct Direct(Server);

struct Shared(Arc<Fake>);

impl Pipe for Shared {
    fn max_length(&self) -> usize {
        self.0.max_length()
    }
    fn packet(&self, pipe: u8) -> usize {
        self.0.packet(pipe)
    }
    fn start(&self, slot: usize, request: Request, done: Completion) {
        self.0.start(slot, request, done);
    }
    fn abort(&self, pipe: u8) {
        self.0.abort(pipe);
    }
}

impl Hub for Direct {
    fn plug(&self, fake: Arc<Fake>) -> Result<u16, String> {
        let info = fake.descriptors().info();
        self.0.add(info, Arc::new(Pipes::new(Shared(fake)))).map_err(String::from)
    }
    fn unplug(&self, number: u16) {
        self.0.remove(number);
    }
}

/// What an app does with the C API, in Rust.
struct App {
    handle: OnceLock<usize>,
    fakes: Mutex<BTreeMap<u32, Arc<Fake>>>,
}

impl App {
    fn handle(&self) -> *mut Handle {
        *self.handle.get().expect("no device before the server") as *mut Handle
    }
}

unsafe extern "C" fn start(context: *mut c_void, t: *const Transfer) {
    // SAFETY: the context is the leaked App; the transfer lives for the call.
    let (app, t) = unsafe { (&*context.cast::<App>(), &*t) };
    let data = if t.data.is_null() {
        Vec::new()
    } else {
        // SAFETY: `length` bytes, as the header says.
        unsafe { std::slice::from_raw_parts(t.data, t.length as usize) }.to_vec()
    };
    let request = match t.kind {
        0 if t.setup[0] & 0x80 != 0 => {
            Request::Control { setup: t.setup, data: Buffer::default(), length: t.length as usize }
        }
        0 => Request::Control { setup: t.setup, data: Buffer::new(data), length: 0 },
        1 => Request::SetConfiguration { value: t.value },
        2 => Request::SetInterface { interface: t.interface, alternate: t.value },
        3 => Request::ClearHalt { endpoint: t.value },
        4 => Request::Read { endpoint: t.pipe, length: t.length as usize },
        _ => Request::Write { endpoint: t.pipe, data: Buffer::new(data), zero_packet: false },
    };
    let (id, handle) = (t.id, app.handle() as usize);
    let done = Completion::new(move |status, actual, data| {
        let bytes = if data.is_empty() { std::ptr::null() } else { data.as_ptr() };
        // SAFETY: the server lives as long as the process; the data outlives the call.
        unsafe { ffi::crate_usbip_server_complete(handle as *mut Handle, id, status as u32, bytes, actual as u32) };
    });
    let fake = app.fakes.lock().unwrap().get(&t.device).cloned();
    match fake {
        Some(fake) => fake.start(t.slot as usize, request, done),
        None => drop(done),
    }
}

unsafe extern "C" fn abort(context: *mut c_void, device: u32, pipe: u8) {
    // SAFETY: the context is the leaked App.
    let app = unsafe { &*context.cast::<App>() };
    let fake = app.fakes.lock().unwrap().get(&device).cloned();
    if let Some(fake) = fake {
        fake.abort(pipe);
    }
}

unsafe extern "C" fn event(_: *mut c_void, event: u32, value: u32) {
    eprintln!("usbip-fake: event {event} {value}");
}

impl Hub for &'static App {
    fn plug(&self, fake: Arc<Fake>) -> Result<u16, String> {
        let d = fake.descriptors().clone();
        // Held, so that no transfer comes before the fake is in the table.
        let mut fakes = self.fakes.lock().unwrap();
        // SAFETY: the slices are valid for their lengths.
        let n = unsafe {
            ffi::crate_usbip_server_add(
                self.handle(),
                d.speed as u32,
                d.device.as_ptr(),
                d.device.len(),
                d.configuration.as_ptr(),
                d.configuration.len(),
                std::ptr::null_mut(),
            )
        };
        let n = u16::try_from(n).map_err(|_| "refused".to_string())?;
        fakes.insert(u32::from(n), fake);
        Ok(n)
    }
    fn unplug(&self, number: u16) {
        let fake = self.fakes.lock().unwrap().remove(&u32::from(number));
        if let Some(fake) = fake {
            fake.pull();
        }
        // SAFETY: the server lives as long as the process.
        unsafe { ffi::crate_usbip_server_remove(self.handle(), u32::from(number)) };
    }
}

fn main() {
    let mut port = crate_usbip::wire::PORT;
    let mut options = Options { rate: None, max_length: 64 << 10 };
    let (mut names, mut direct) = (Vec::new(), false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut number = || args.next().and_then(|v| v.parse::<u32>().ok()).expect("a number");
        match a.as_str() {
            "--port" => port = number() as u16,
            "--rate" => options.rate = Some(number()),
            "--max-length" => options.max_length = number() as usize,
            "--rust-api" => direct = true,
            _ => names.push(a),
        }
    }
    let hub: Box<dyn Hub> = if direct {
        Box::new(Direct(Server::new(port, |e| eprintln!("usbip-fake: {e:?}")).expect("listening")))
    } else {
        let app: &'static App = Box::leak(Box::new(App { handle: OnceLock::new(), fakes: Mutex::default() }));
        let callbacks = Callbacks::new(std::ptr::from_ref(app).cast_mut().cast(), options.max_length as u32, start, abort, event);
        let mut error = [0 as c_char; 200];
        // SAFETY: valid callbacks and buffer.
        let handle = unsafe { ffi::crate_usbip_server_new(&callbacks, port, error.as_mut_ptr(), error.len()) };
        // SAFETY: filled in by the call, or still zeros.
        assert!(!handle.is_null(), "{:?}", unsafe { CStr::from_ptr(error.as_ptr()) });
        app.handle.set(handle as usize).unwrap();
        Box::new(app)
    };
    let mut plugged: BTreeMap<u16, (String, Arc<Fake>)> = BTreeMap::new();
    let mut serial = 0;
    let mut command = |line: &str| -> String {
        let mut words = line.split_whitespace();
        match (words.next(), words.next()) {
            (Some("plug"), Some(name)) => {
                serial += 1;
                let Some(fake) = make(name, serial, &options) else { return "error: no such device".into() };
                let fake = Arc::new(fake);
                match hub.plug(fake.clone()) {
                    Ok(n) => {
                        plugged.insert(n, (name.into(), fake));
                        format!("ok {n}")
                    }
                    Err(e) => format!("error: {e}"),
                }
            }
            (Some("unplug"), Some(n)) => {
                let n: u16 = n.parse().unwrap_or(0);
                let numbers: Vec<u16> = plugged.keys().copied().filter(|k| n == 0 || *k == n).collect();
                for n in &numbers {
                    if let Some((_, fake)) = plugged.remove(n) {
                        fake.pull();
                    }
                    hub.unplug(*n);
                }
                format!("ok {}", numbers.len())
            }
            (Some("list"), _) => {
                let list: Vec<String> = plugged
                    .iter()
                    .map(|(n, (name, fake))| {
                        let (done, aborted) = fake.counts();
                        format!("{n}={name}:{done}:{aborted}")
                    })
                    .collect();
                format!("ok {}", list.join(" "))
            }
            (Some("quit"), _) => std::process::exit(0),
            _ => "error: what?".into(),
        }
    };
    for name in &names {
        eprintln!("usbip-fake: {name}: {}", command(&format!("plug {name}")));
    }
    let control = TcpListener::bind((Ipv4Addr::LOCALHOST, port + 1)).expect("listening for commands");
    for stream in control.incoming().flatten() {
        let mut out = stream.try_clone().expect("a socket's copy");
        for line in BufReader::new(stream).lines().map_while(Result::ok) {
            let answer = command(&line);
            eprintln!("usbip-fake: {line}: {answer}");
            if out.write_all(format!("{answer}\n").as_bytes()).is_err() {
                break;
            }
        }
    }
}
