// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Transfers for a host USB stack that is simpler than Linux's.
//!
//! A guest cancels one transfer. USBDriverKit can only abort everything a pipe
//! has queued (`IOUSBHostPipe::Abort`), and moves its data through buffers of a
//! fixed size. [`Pipes`] makes a [`Device`] of such a [`Pipe`] backend: when a
//! transfer is cancelled that has been started, the pipe is aborted, and the
//! transfers that were caught in it but not cancelled are started again where
//! they stopped, in their order, before any newer ones. A cancelled read that
//! already got something ends as a short read, so nothing the device sent is
//! lost. Transfers longer than a buffer go in pieces, and a pipe that is doing
//! one of those does nothing else, since any piece may turn out to be the last.
//!
//! Only a few transfers of a pipe are started at a time, so that a buffer can
//! be set aside for each and most cancels find a transfer that hasn't started.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use crate::device::{Completion, Device, Request, Status};
use crate::lock;

/// Transfers a pipe has started at most.
pub const DEPTH: usize = 4;

/// Ends one started transfer; as [`Completion`], dropping it says the device
/// is gone.
pub type PipeDone = Completion;

pub trait Pipe: Send + Sync + 'static {
    /// The longest read or write that is started; a multiple of any packet size.
    fn max_length(&self) -> usize;

    /// The packet size of a pipe, which says if a write fills its last packet;
    /// 0 if it isn't known, and then no empty packet is sent.
    fn packet(&self, pipe: u8) -> usize;

    /// Starts a transfer in one of its pipe's [`DEPTH`] slots. `zero_packet` is
    /// never set here: the empty packet comes as a write of its own.
    fn start(&self, slot: usize, request: Request, done: PipeDone);

    /// Ends every transfer started on the pipe (0: control transfers), with
    /// [`Status::Cancelled`]. They may complete after this returns, but it
    /// must not end anything that is started after it returned.
    fn abort(&self, pipe: u8);

    fn attached(&self) {}
    fn detached(&self) {}
}

pub struct Pipes<P: Pipe>(Arc<Shared<P>>);

struct Shared<P> {
    backend: P,
    state: Mutex<HashMap<u8, State>>,
}

#[derive(Default)]
struct State {
    waiting: VecDeque<Job>,
    started: Vec<Started>,
    /// A thread is starting jobs; it goes on until there is nothing to start.
    starting: bool,
    /// Calls to `abort` that haven't returned.
    aborts: usize,
    /// Abort as soon as the job that is just being started has been.
    abort_next: bool,
}

struct Job {
    id: u64,
    request: Request,
    done: Completion,
    /// What earlier pieces read or how much they wrote.
    got: Vec<u8>,
    written: usize,
    /// Only the empty packet is left.
    tail: bool,
}

struct Started {
    slot: usize,
    job: Job,
    /// How long the piece that is going on is.
    length: usize,
    cancelled: bool,
    /// It was going on when the pipe was aborted, so if it ends as cancelled
    /// that need not mean the guest wanted it to.
    aborted: bool,
}

enum Next {
    Start(usize, Request),
    Abort,
    Nothing,
}

impl Job {
    /// Needs the pipe for itself: control transfers, which are done one by one
    /// anyway and must never be done twice, and those of several pieces.
    fn alone(&self, max: usize) -> bool {
        match &self.request {
            Request::Read { length, .. } => *length > max,
            Request::Write { data, zero_packet, .. } => *zero_packet || data.len() > max,
            _ => true,
        }
    }

    fn piece(&self, max: usize) -> Request {
        match &self.request {
            Request::Read { endpoint, length } => {
                Request::Read { endpoint: *endpoint, length: (length - self.got.len()).min(max) }
            }
            Request::Write { endpoint, data, .. } => {
                let data = data.slice(self.written, if self.tail { 0 } else { max });
                Request::Write { endpoint: *endpoint, data, zero_packet: false }
            }
            other => other.clone(),
        }
    }

    /// Data comes from the device.
    fn reads(&self) -> bool {
        match &self.request {
            Request::Write { .. } => false,
            Request::Control { setup, .. } => setup[0] & 0x80 != 0,
            _ => true,
        }
    }

    fn finish(self, status: Status) {
        match self.reads() {
            false => self.done.wrote(status, self.written),
            true => self.done.read(status, self.got),
        }
    }
}

fn piece_length(request: &Request) -> usize {
    match request {
        Request::Write { data, .. } => data.len(),
        Request::Control { data, length, .. } => data.len().max(*length),
        other => other.read_length(),
    }
}

impl State {
    fn next(&mut self, max: usize) -> Next {
        if self.starting {
            return Next::Nothing;
        }
        if std::mem::take(&mut self.abort_next) && !self.started.is_empty() {
            return self.abort();
        }
        if self.aborts > 0
            || self.started.len() >= DEPTH
            || self.started.iter().any(|s| s.aborted || s.job.alone(max))
        {
            return Next::Nothing;
        }
        match self.waiting.front() {
            Some(job) if self.started.is_empty() || !job.alone(max) => {}
            _ => return Next::Nothing,
        }
        let Some(job) = self.waiting.pop_front() else { return Next::Nothing };
        let slot = (0..DEPTH).find(|n| self.started.iter().all(|s| s.slot != *n)).unwrap_or(0);
        let request = job.piece(max);
        let length = piece_length(&request);
        self.started.push(Started { slot, job, length, cancelled: false, aborted: false });
        self.starting = true;
        Next::Start(slot, request)
    }

    fn abort(&mut self) -> Next {
        for s in &mut self.started {
            s.aborted = true;
        }
        self.aborts += 1;
        Next::Abort
    }
}

impl<P: Pipe> Pipes<P> {
    pub fn new(backend: P) -> Pipes<P> {
        Pipes(Arc::new(Shared { backend, state: Mutex::default() }))
    }

    pub fn backend(&self) -> &P {
        &self.0.backend
    }
}

impl<P: Pipe> Shared<P> {
    /// Starts what can be started. The backend is called without the lock, and
    /// by one thread at a time per pipe, so its transfers stay in order.
    fn run(self: &Arc<Self>, pipe: u8) {
        loop {
            let next = lock(&self.state).entry(pipe).or_default().next(self.backend.max_length());
            match next {
                Next::Nothing => return,
                Next::Abort => self.abort(pipe),
                Next::Start(slot, request) => {
                    let this = self.clone();
                    let done = Completion::new(move |status, actual, data| {
                        this.done(pipe, slot, status, actual, data);
                    });
                    self.backend.start(slot, request, done);
                    lock(&self.state).entry(pipe).or_default().starting = false;
                }
            }
        }
    }

    fn abort(&self, pipe: u8) {
        self.backend.abort(pipe);
        lock(&self.state).entry(pipe).or_default().aborts -= 1;
    }

    fn done(self: &Arc<Self>, pipe: u8, slot: usize, status: Status, actual: usize, data: Vec<u8>) {
        let mut guard = lock(&self.state);
        let state = guard.entry(pipe).or_default();
        let Some(at) = state.started.iter().position(|s| s.slot == slot) else { return };
        // Not swap_remove: what goes back to the queue does so in its order.
        let Started { mut job, length, cancelled, aborted, .. } = state.started.remove(at);
        let reads = job.reads();
        let mut overflow = false;
        if reads {
            overflow = data.len() > length;
            job.got.extend(&data[..data.len().min(length)]);
        } else {
            job.written += actual.min(length);
        }
        let full = if reads { data.len() >= length } else { actual >= length };
        let left = match &job.request {
            Request::Read { length, .. } => length - job.got.len(),
            Request::Write { data, .. } => data.len() - job.written,
            _ => 0,
        };
        let tail_left = matches!(job.request, Request::Write { zero_packet: true, .. }) && !job.tail;
        let plain = matches!(job.request, Request::Read { .. } | Request::Write { .. });
        let status = if status == Status::Ok && overflow { Status::Overflow } else { status };
        let again = match status {
            // Caught in an abort that was meant for another one.
            Status::Cancelled if aborted && !cancelled && plain => left > 0 || job.tail || tail_left,
            // One piece of several.
            Status::Ok if plain && full && !cancelled => left > 0 || tail_left,
            _ => false,
        };
        let mut finished = None;
        if again {
            job.tail = job.tail || (left == 0 && tail_left);
            // Behind the ones before it that were caught as well.
            let place = state.waiting.iter().take_while(|w| w.id < job.id).count();
            state.waiting.insert(place, job);
        } else {
            let status = match status {
                Status::Cancelled if plain && !job.got.is_empty() => Status::Ok,
                Status::Cancelled if aborted && !cancelled && plain => Status::Ok,
                Status::Ok if cancelled && !reads && left > 0 => Status::Cancelled,
                s => s,
            };
            finished = Some((job, status));
        }
        drop(guard);
        if let Some((job, status)) = finished {
            job.finish(status);
        }
        self.run(pipe);
    }
}

impl<P: Pipe> Device for Pipes<P> {
    fn submit(&self, id: u64, mut request: Request, done: Completion) {
        let pipe = request.pipe();
        if let Request::Write { data, zero_packet, .. } = &mut request {
            let packet = self.0.backend.packet(pipe);
            *zero_packet = *zero_packet && packet > 0 && data.len() % packet == 0;
        }
        let job = Job { id, request, done, got: Vec::new(), written: 0, tail: false };
        lock(&self.0.state).entry(pipe).or_default().waiting.push_back(job);
        self.0.run(pipe);
    }

    fn cancel(&self, id: u64) {
        let mut guard = lock(&self.0.state);
        let mut found = None;
        for (&pipe, state) in guard.iter_mut() {
            if let Some(at) = state.waiting.iter().position(|j| j.id == id) {
                if let Some(job) = state.waiting.remove(at) {
                    drop(guard);
                    let some = !job.got.is_empty();
                    job.finish(if some { Status::Ok } else { Status::Cancelled });
                    self.0.run(pipe);
                }
                return;
            }
            if let Some(s) = state.started.iter_mut().find(|s| s.job.id == id) {
                if std::mem::replace(&mut s.cancelled, true) || s.aborted {
                    return;
                }
                found = Some(pipe);
                if state.starting {
                    // The backend may not have it yet, and would miss it.
                    state.abort_next = true;
                    return;
                }
                state.abort();
                break;
            }
        }
        drop(guard);
        if let Some(pipe) = found {
            self.0.abort(pipe);
            self.0.run(pipe);
        }
    }

    fn attached(&self) {
        self.0.backend.attached();
    }

    fn detached(&self) {
        self.0.backend.detached();
    }
}
