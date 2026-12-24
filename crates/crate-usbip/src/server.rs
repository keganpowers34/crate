// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Connections, the devices they can import, and the transfers they have in
//! flight.
//!
//! One thread listens. Each connection has a thread that reads the client's
//! commands and, once it imported a device, one that writes the replies, which
//! completions put in its queue from whatever thread the device calls them on.
//!
//! What a client can make the server hold is bounded: [`MAX_CONNECTIONS`],
//! and per connection [`MAX_IN_FLIGHT`] transfers of together
//! [`MAX_IN_FLIGHT_BYTES`] (counted from the request until the reply is
//! written) and [`MAX_QUEUED`] unwritten replies. What is over a limit but can
//! be skipped is answered with an error; what can't be made sense of ends the
//! connection, which the guest sees as an unplugged device.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{self, BufReader, Read, Write};
use std::net::{Ipv4Addr, Shutdown, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::device::{Buffer, Completion, Device, DeviceInfo, Request, SHORT_READ, Status};
use crate::lock;
use crate::wire::{self, Command, Submit};

pub const MAX_CONNECTIONS: usize = 16;
pub const MAX_DEVICES: usize = 32;
pub const MAX_IN_FLIGHT: usize = 1024;
pub const MAX_TRANSFER: usize = 4 << 20;
pub const MAX_IN_FLIGHT_BYTES: usize = 32 << 20;
pub const MAX_QUEUED: usize = 4096;
/// The longest write that is read and thrown away to keep the connection.
const MAX_SKIP: usize = 64 << 20;
const MAX_ISO_PACKETS: i32 = 1024;
/// How long a client may take to say what it wants.
const HANDSHAKE: Duration = Duration::from_secs(10);
/// How long a client that waits for a change goes without an answer.
const CHANGE: Duration = Duration::from_secs(60);
/// How long a device may take to end a transfer it was told to end; after that
/// the guest is told it has ended.
const CANCEL: Duration = Duration::from_secs(5);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Listening(u16),
    /// The port could not be had; the server keeps trying.
    ListenFailed(String),
    Attached(u16),
    Detached(u16),
}

pub struct Server {
    inner: Arc<Inner>,
    thread: Option<JoinHandle<()>>,
    port: u16,
}

struct Inner {
    state: Mutex<State>,
    /// A connection ended, or the devices changed.
    changed: Condvar,
    stop: AtomicBool,
    wake: UnixStream,
    observer: Box<dyn Fn(Event) + Send + Sync>,
}

#[derive(Default)]
struct State {
    devices: BTreeMap<u16, Entry>,
    last_number: u16,
    connections: HashMap<u64, TcpStream>,
    last_connection: u64,
    /// Goes up when there is something new to import.
    changes: u32,
}

struct Entry {
    info: DeviceInfo,
    device: Arc<dyn Device>,
    claimed: Option<u64>,
}

impl Server {
    /// Listens on 127.0.0.1 at `port`, 0 for any free one. There is no way to
    /// listen elsewhere: the protocol has no authentication, so whoever can
    /// connect can use the devices.
    pub fn new(port: u16, observer: impl Fn(Event) + Send + Sync + 'static) -> io::Result<Server> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
        listener.set_nonblocking(true)?;
        let port = listener.local_addr()?.port();
        let (wake, woken) = UnixStream::pair()?;
        let inner = Arc::new(Inner {
            state: Mutex::default(),
            changed: Condvar::new(),
            stop: AtomicBool::new(false),
            wake,
            observer: Box::new(observer),
        });
        let thread = std::thread::Builder::new().name("usbip-listen".into()).spawn({
            let inner = inner.clone();
            move || listen(&inner, listener, port, &woken)
        })?;
        Ok(Server { inner, thread: Some(thread), port })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    /// Plugs a device in and returns the number it got (never one in use, and
    /// not the last one, so a client can tell a replug from the same device).
    pub fn add(&self, info: DeviceInfo, device: Arc<dyn Device>) -> Result<u16, &'static str> {
        self.add_with(info, device, |_| {})
    }

    /// As [`add`](Self::add), telling `numbered` the number before any client
    /// can import the device.
    pub fn add_with(
        &self,
        mut info: DeviceInfo,
        device: Arc<dyn Device>,
        numbered: impl FnOnce(u16),
    ) -> Result<u16, &'static str> {
        let mut state = lock(&self.inner.state);
        if state.devices.len() >= MAX_DEVICES {
            return Err("too many devices");
        }
        let mut number = state.last_number;
        loop {
            number = number.checked_add(1).unwrap_or(1);
            if !state.devices.contains_key(&number) {
                break;
            }
        }
        state.last_number = number;
        numbered(number);
        info.bus = 1;
        info.number = number;
        info.busid = format!("1-{number}");
        info.interfaces.truncate(crate::descriptor::MAX_INTERFACES);
        state.devices.insert(number, Entry { info, device, claimed: None });
        state.changes = state.changes.wrapping_add(1);
        drop(state);
        self.inner.changed.notify_all();
        Ok(number)
    }

    /// Unplugs a device. A client that has it is disconnected.
    pub fn remove(&self, number: u16) -> bool {
        let mut state = lock(&self.inner.state);
        let Some(entry) = state.devices.remove(&number) else { return false };
        if let Some(stream) = entry.claimed.and_then(|c| state.connections.get(&c)) {
            let _ = stream.shutdown(Shutdown::Both);
        }
        true
    }

    /// Takes a device back from the client that has it, which can import it again.
    pub fn disconnect(&self, number: u16) -> bool {
        let state = lock(&self.inner.state);
        let claimed = state.devices.get(&number).and_then(|e| e.claimed);
        let Some(stream) = claimed.and_then(|c| state.connections.get(&c)) else { return false };
        stream.shutdown(Shutdown::Both).is_ok()
    }

    pub fn devices(&self) -> Vec<(DeviceInfo, bool)> {
        let state = lock(&self.inner.state);
        state.devices.values().map(|e| (e.info.clone(), e.claimed.is_some())).collect()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        {
            // Under the lock, so that no waiter misses it.
            let _state = lock(&self.inner.state);
            self.inner.stop.store(true, Ordering::SeqCst);
        }
        self.inner.changed.notify_all();
        let _ = (&self.inner.wake).write_all(&[1]);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        let mut state = lock(&self.inner.state);
        for stream in state.connections.values() {
            let _ = stream.shutdown(Shutdown::Both);
        }
        let deadline = Instant::now() + 2 * CANCEL;
        while !state.connections.is_empty() {
            let Some(left) = deadline.checked_duration_since(Instant::now()) else { break };
            state = match self.inner.changed.wait_timeout(state, left) {
                Ok((s, _)) => s,
                Err(e) => e.into_inner().0,
            };
        }
    }
}

/// Accepts connections until told to stop. iOS takes a suspended app's
/// listening socket away, so when it fails it is made again.
fn listen(inner: &Arc<Inner>, first: TcpListener, port: u16, woken: &UnixStream) {
    let mut listener = Some(first);
    let mut pause = 0;
    (inner.observer)(Event::Listening(port));
    while !inner.stop.load(Ordering::SeqCst) {
        let Some(l) = &listener else {
            match TcpListener::bind((Ipv4Addr::LOCALHOST, port)) {
                Ok(l) if l.set_nonblocking(true).is_ok() => {
                    listener = Some(l);
                    (inner.observer)(Event::Listening(port));
                }
                Ok(_) => {}
                Err(e) => {
                    if pause == 0 {
                        (inner.observer)(Event::ListenFailed(e.to_string()));
                    }
                    pause = (pause * 2).clamp(200, 5000);
                    wait(None, woken, pause);
                }
            }
            continue;
        };
        if !wait(Some(l), woken, -1) {
            listener = None;
            continue;
        }
        match l.accept() {
            Ok((stream, _)) => {
                pause = 0;
                start(inner, stream);
            }
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted) => {}
            Err(_) => {
                // Out of descriptors, or the socket is dead: either way later.
                wait(None, woken, 200);
                listener = None;
            }
        }
    }
}

/// Waits for a connection, a wakeup or `timeout` milliseconds (-1: forever).
/// False if the listening socket is broken.
fn wait(listener: Option<&TcpListener>, woken: &UnixStream, timeout: i32) -> bool {
    let mut fds = [
        libc::pollfd { fd: woken.as_raw_fd(), events: libc::POLLIN, revents: 0 },
        libc::pollfd {
            fd: listener.map_or(-1, |l| l.as_raw_fd()),
            events: libc::POLLIN,
            revents: 0,
        },
    ];
    // SAFETY: fds is an array of two pollfds, and poll ignores negative descriptors.
    unsafe { libc::poll(fds.as_mut_ptr(), 2, timeout) };
    fds[1].revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) == 0
}

fn start(inner: &Arc<Inner>, stream: TcpStream) {
    let Ok(copy) = stream.try_clone() else { return };
    let id = {
        let mut state = lock(&inner.state);
        if state.connections.len() >= MAX_CONNECTIONS || inner.stop.load(Ordering::SeqCst) {
            return;
        }
        state.last_connection += 1;
        let id = state.last_connection;
        state.connections.insert(id, copy);
        id
    };
    let run = {
        let inner = inner.clone();
        move || {
            let _ = catch_unwind(AssertUnwindSafe(|| serve(&inner, &stream, id)));
            let _ = stream.shutdown(Shutdown::Both);
            end(&inner, id);
        }
    };
    if std::thread::Builder::new().name("usbip-client".into()).spawn(run).is_err() {
        end(inner, id);
    }
}

fn end(inner: &Inner, id: u64) {
    let mut state = lock(&inner.state);
    state.connections.remove(&id);
    let mut freed = false;
    for entry in state.devices.values_mut() {
        if entry.claimed == Some(id) {
            entry.claimed = None;
            freed = true;
        }
    }
    if freed {
        state.changes = state.changes.wrapping_add(1);
    }
    drop(state);
    inner.changed.notify_all();
}

fn serve(inner: &Arc<Inner>, stream: &TcpStream, id: u64) -> io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(HANDSHAKE))?;
    stream.set_write_timeout(Some(HANDSHAKE))?;
    let mut header = [0; wire::OP_HEADER];
    (&mut &*stream).read_exact(&mut header)?;
    let op = wire::Op::parse(&header);
    if op.version != wire::VERSION {
        return Ok(());
    }
    match op.code {
        wire::OP_REQ_DEVLIST => {
            let devices: Vec<_> = {
                let state = lock(&inner.state);
                state.devices.values().map(|e| e.info.clone()).collect()
            };
            (&mut &*stream).write_all(&wire::device_list(&devices))
        }
        wire::OP_REQ_IMPORT => {
            let mut busid = [0; wire::BUSID];
            (&mut &*stream).read_exact(&mut busid)?;
            let claimed = wire::busid(&busid).and_then(|busid| {
                let mut state = lock(&inner.state);
                let entry = state.devices.values_mut().find(|e| e.info.busid == busid)?;
                if entry.claimed.is_some() {
                    return None;
                }
                entry.claimed = Some(id);
                Some((entry.info.clone(), entry.device.clone()))
            });
            let Some((info, device)) = claimed else {
                return (&mut &*stream).write_all(&wire::op_reply(wire::OP_REP_IMPORT, 1));
            };
            let mut reply = wire::op_reply(wire::OP_REP_IMPORT, 0);
            wire::device(&mut reply, &info);
            (&mut &*stream).write_all(&reply)?;
            stream.set_read_timeout(None)?;
            stream.set_write_timeout(None)?;
            (inner.observer)(Event::Attached(info.number));
            device.attached();
            let result = transfers(stream, &info, &device);
            device.detached();
            (inner.observer)(Event::Detached(info.number));
            result
        }
        wire::OP_REQ_CHANGE => {
            let mut known = [0; 4];
            (&mut &*stream).read_exact(&mut known)?;
            let deadline = Instant::now() + CHANGE;
            let mut state = lock(&inner.state);
            while state.changes == u32::from_be_bytes(known) && !inner.stop.load(Ordering::SeqCst) {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else { break };
                state = match inner.changed.wait_timeout(state, left) {
                    Ok((s, _)) => s,
                    Err(e) => e.into_inner().0,
                };
            }
            let changes = state.changes;
            drop(state);
            let mut reply = wire::op_reply(wire::OP_REP_CHANGE, 0);
            reply.extend(changes.to_be_bytes());
            (&mut &*stream).write_all(&reply)
        }
        _ => Ok(()),
    }
}

// --------------------------------------------------------------- transfers

struct Link {
    state: Mutex<LinkState>,
    /// Something changed: replies to write, room for more, a transfer's end.
    changed: Condvar,
}

#[derive(Default)]
struct LinkState {
    /// Replies to write, each with the bytes that are free again once it is.
    replies: VecDeque<(Vec<u8>, usize)>,
    transfers: HashMap<u32, Transfer>,
    unlinking: usize,
    /// Completions the device still owes.
    owed: usize,
    bytes: usize,
    closed: bool,
}

static LAST_ID: AtomicU64 = AtomicU64::new(0);

struct Transfer {
    id: u64,
    read: bool,
    length: usize,
    short_not_ok: bool,
    /// The unlink that waits for its end: its number and when it stops waiting.
    unlink: Option<(u32, Instant)>,
}

impl Link {
    fn wait<'a>(
        &self,
        state: std::sync::MutexGuard<'a, LinkState>,
        limit: Option<Duration>,
    ) -> std::sync::MutexGuard<'a, LinkState> {
        match limit {
            None => self.changed.wait(state).unwrap_or_else(|e| e.into_inner()),
            Some(limit) => match self.changed.wait_timeout(state, limit) {
                Ok((s, _)) => s,
                Err(e) => e.into_inner().0,
            },
        }
    }

    fn reply(&self, bytes: Vec<u8>) {
        let mut state = lock(&self.state);
        if !state.closed {
            state.replies.push_back((bytes, 0));
        }
        drop(state);
        self.changed.notify_all();
    }

    fn complete(&self, seq: u32, id: u64, status: Status, actual: usize, mut data: Vec<u8>) {
        let mut state = lock(&self.state);
        state.owed -= 1;
        // Not there: given up on, or the connection ended.
        if state.transfers.get(&seq).is_some_and(|t| t.id == id)
            && let Some(t) = state.transfers.remove(&seq)
        {
            state.unlinking -= usize::from(t.unlink.is_some());
            let mut errno = status.errno();
            if data.len() > t.length {
                data.truncate(t.length);
                if status == Status::Ok {
                    errno = Status::Overflow.errno();
                }
            }
            let actual = if t.read { data.len() } else { actual.min(t.length) };
            if errno == 0 && t.read && t.short_not_ok && actual < t.length {
                errno = SHORT_READ;
            }
            if !t.read {
                data.clear();
            }
            let submitted = wire::ret_submit(seq, errno, actual as u32, &data, 0);
            if state.closed {
                state.bytes -= t.length;
            } else {
                match t.unlink {
                    Some((unlink, _)) if status == Status::Cancelled => {
                        state.replies.push_back((wire::ret_unlink(unlink, errno), t.length));
                    }
                    // It was done before it could be ended: the guest gets the
                    // result, then hears that there was nothing left to unlink.
                    Some((unlink, _)) => {
                        state.replies.push_back((submitted, t.length));
                        state.replies.push_back((wire::ret_unlink(unlink, 0), 0));
                    }
                    None => state.replies.push_back((submitted, t.length)),
                }
            }
        }
        drop(state);
        self.changed.notify_all();
    }

    /// Answers unlinks whose transfer the device won't end, and returns how
    /// long the next one has.
    fn expire(&self, state: &mut LinkState) -> Option<Duration> {
        if state.unlinking == 0 {
            return None;
        }
        let now = Instant::now();
        let mut next: Option<Duration> = None;
        let mut late = Vec::new();
        for (seq, t) in &state.transfers {
            if let Some((unlink, deadline)) = t.unlink {
                match deadline.checked_duration_since(now) {
                    Some(left) if !left.is_zero() => {
                        next = Some(next.map_or(left, |n| n.min(left)));
                    }
                    _ => late.push((*seq, unlink)),
                }
            }
        }
        for (seq, unlink) in late {
            if let Some(t) = state.transfers.remove(&seq) {
                state.unlinking -= 1;
                let errno = Status::Cancelled.errno();
                state.replies.push_back((wire::ret_unlink(unlink, errno), t.length));
            }
        }
        next
    }

    fn write(&self, stream: &TcpStream) {
        let mut state = lock(&self.state);
        loop {
            let next = self.expire(&mut state);
            if state.closed {
                return;
            }
            if state.replies.is_empty() {
                state = self.wait(state, next);
                continue;
            }
            let replies = std::mem::take(&mut state.replies);
            drop(state);
            let mut freed = 0;
            let mut small = Vec::new();
            let mut ok = true;
            for (bytes, size) in &replies {
                freed += size;
                // Small replies go out together; big ones aren't copied.
                if small.len() + bytes.len() <= 16 << 10 {
                    small.extend(bytes);
                    continue;
                }
                ok = ok && (&mut &*stream).write_all(&small).is_ok();
                small.clear();
                ok = ok && (&mut &*stream).write_all(bytes).is_ok();
            }
            ok = ok && (small.is_empty() || (&mut &*stream).write_all(&small).is_ok());
            state = lock(&self.state);
            state.bytes -= freed;
            if !ok {
                state.closed = true;
                let _ = stream.shutdown(Shutdown::Both);
            }
            self.changed.notify_all();
        }
    }
}

fn transfers(stream: &TcpStream, info: &DeviceInfo, device: &Arc<dyn Device>) -> io::Result<()> {
    let link = Arc::new(Link { state: Mutex::default(), changed: Condvar::new() });
    let writer = std::thread::Builder::new().name("usbip-reply".into()).spawn({
        let (link, stream) = (link.clone(), stream.try_clone()?);
        move || {
            if catch_unwind(AssertUnwindSafe(|| link.write(&stream))).is_err() {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
    })?;
    let result = catch_unwind(AssertUnwindSafe(|| commands(stream, info.devid(), device, &link)));
    // Nothing of this client's may still be going on when the next one comes.
    let ids: Vec<u64> = {
        let mut state = lock(&link.state);
        state.closed = true;
        state.replies.clear();
        state.transfers.values().map(|t| t.id).collect()
    };
    link.changed.notify_all();
    for id in ids {
        device.cancel(id);
    }
    let deadline = Instant::now() + CANCEL;
    let mut state = lock(&link.state);
    while state.owed > 0 {
        let Some(left) = deadline.checked_duration_since(Instant::now()) else { break };
        state = link.wait(state, Some(left));
    }
    drop(state);
    let _ = stream.shutdown(Shutdown::Both);
    let _ = writer.join();
    result.unwrap_or_else(|_| Err(io::ErrorKind::Other.into()))
}

fn commands(stream: &TcpStream, devid: u32, device: &Arc<dyn Device>, link: &Arc<Link>) -> io::Result<()> {
    let mut input = BufReader::with_capacity(64 << 10, stream);
    let lost = || io::Error::from(io::ErrorKind::InvalidData);
    loop {
        let mut header = [0; wire::HEADER];
        input.read_exact(&mut header)?;
        let mut state = lock(&link.state);
        while state.replies.len() >= MAX_QUEUED && !state.closed {
            state = link.wait(state, None);
        }
        if state.closed {
            return Ok(());
        }
        drop(state);
        match Command::parse(&header).ok_or_else(lost)? {
            Command::Unlink { devid: d, .. } if d != devid => return Err(lost()),
            Command::Submit(Submit { devid: d, .. }) if d != devid => return Err(lost()),
            Command::Unlink { seq, target, .. } => {
                let mut state = lock(&link.state);
                let id = match state.transfers.get_mut(&target) {
                    Some(t) if t.unlink.is_none() => {
                        t.unlink = Some((seq, Instant::now() + CANCEL));
                        Some(t.id)
                    }
                    _ => None,
                };
                state.unlinking += usize::from(id.is_some());
                drop(state);
                match id {
                    Some(id) => {
                        link.changed.notify_all();
                        device.cancel(id);
                    }
                    None => link.reply(wire::ret_unlink(seq, 0)),
                }
            }
            Command::Submit(s) => submit(&mut input, &s, device, link)?,
        }
    }
}

fn submit(input: &mut impl Read, s: &Submit, device: &Arc<dyn Device>, link: &Arc<Link>) -> io::Result<()> {
    let lost = || io::Error::from(io::ErrorKind::InvalidData);
    let length = usize::try_from(s.length).map_err(|_| lost())?;
    if s.packets > MAX_ISO_PACKETS || s.packets < -1 {
        return Err(lost());
    }
    let packets = s.packets.max(0) as u32;
    // Room for it is taken before its data is read.
    let taken = {
        let mut state = lock(&link.state);
        if state.transfers.contains_key(&s.seq) {
            return Err(lost());
        }
        if packets > 0 {
            Err(Status::Unsupported)
        } else if s.endpoint > 15 {
            Err(Status::Invalid)
        } else if length > MAX_TRANSFER
            || state.transfers.len() >= MAX_IN_FLIGHT
            || state.bytes + length > MAX_IN_FLIGHT_BYTES
        {
            Err(Status::NoMemory)
        } else {
            state.bytes += length;
            // Not reused by the next client, in case a device never ends one.
            Ok(LAST_ID.fetch_add(1, Ordering::Relaxed) + 1)
        }
    };
    let on_the_wire = if s.dir_in { 0 } else { length };
    let mut data = Vec::new();
    if taken.is_ok() {
        data.resize(on_the_wire, 0);
        input.read_exact(&mut data)?;
    } else {
        skip(input, on_the_wire)?;
    }
    skip(input, packets as usize * wire::ISO_PACKET)?;
    let refuse = |status: Status| link.reply(wire::ret_submit(s.seq, status.errno(), 0, &[], packets));
    let id = match taken {
        Ok(id) => id,
        Err(status) => {
            refuse(status);
            return Ok(());
        }
    };
    let request = match request(s, length, data) {
        Ok(request) => request,
        Err(status) => {
            lock(&link.state).bytes -= length;
            refuse(status);
            return Ok(());
        }
    };
    {
        let mut state = lock(&link.state);
        state.owed += 1;
        let short_not_ok = s.flags & wire::SHORT_NOT_OK != 0;
        state.transfers.insert(s.seq, Transfer { id, read: s.dir_in, length, short_not_ok, unlink: None });
    }
    let (seq, link) = (s.seq, link.clone());
    let done = Completion::new(move |status, actual, data| link.complete(seq, id, status, actual, data));
    device.submit(id, request, done);
    Ok(())
}

fn skip(input: &mut impl Read, n: usize) -> io::Result<()> {
    if n > MAX_SKIP {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let copied = io::copy(&mut input.take(n as u64), &mut io::sink())?;
    if copied < n as u64 { Err(io::ErrorKind::UnexpectedEof.into()) } else { Ok(()) }
}

/// What the guest asks for. A control transfer's setup says once more which
/// way the data goes and how much there is, and must agree with the header:
/// the device goes by the setup, the buffers by the header.
fn request(s: &Submit, length: usize, mut data: Vec<u8>) -> Result<Request, Status> {
    let endpoint = s.endpoint as u8;
    if endpoint != 0 {
        return Ok(if s.dir_in {
            Request::Read { endpoint: endpoint | 0x80, length }
        } else {
            let zero_packet = s.flags & wire::ZERO_PACKET != 0 && !data.is_empty();
            Request::Write { endpoint, data: Buffer::new(data), zero_packet }
        });
    }
    let value = u16::from_le_bytes([s.setup[2], s.setup[3]]);
    let index = u16::from_le_bytes([s.setup[4], s.setup[5]]);
    let setup_length = usize::from(u16::from_le_bytes([s.setup[6], s.setup[7]]));
    let reads = s.setup[0] & 0x80 != 0;
    if setup_length > 0 && (reads != s.dir_in || (!reads && setup_length > data.len())) {
        return Err(Status::Invalid);
    }
    let byte = |v: u16| u8::try_from(v).map_err(|_| Status::Invalid);
    match (s.setup[0], s.setup[1]) {
        // SET_ADDRESS: the address is the host controller's business.
        (0x00, 0x05) => Err(Status::Invalid),
        (0x00, 0x09) => Ok(Request::SetConfiguration { value: byte(value)? }),
        (0x01, 0x0b) => Ok(Request::SetInterface { interface: byte(index)?, alternate: byte(value)? }),
        (0x02, 0x01) if value == 0 => {
            let endpoint = byte(index)?;
            if endpoint & 0x70 != 0 {
                return Err(Status::Invalid);
            }
            Ok(Request::ClearHalt { endpoint })
        }
        _ => {
            data.truncate(setup_length);
            let length = if reads { setup_length.min(length) } else { 0 };
            Ok(Request::Control { setup: s.setup, data: Buffer::new(data), length })
        }
    }
}
