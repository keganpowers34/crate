// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Emulated USB devices, for testing the server and a guest's drivers without
//! hardware: serial adapters whose output comes back as input, and a small
//! disk. They answer what the device's class or chip documents and accept the
//! rest, and behave as a host's USB stack would present them: reads that wait,
//! packets, stalls, and an abort that ends everything a pipe has queued.

mod disk;
mod serial;

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::device::{DeviceInfo, Request, Speed, Status};
use crate::lock;
use crate::pipes::{Pipe, PipeDone};

pub use disk::Disk;
pub use serial::{Chip, Serial};

/// What a device does with a packet.
pub enum Answer {
    Data(Vec<u8>),
    /// Nothing yet: the transfer waits.
    Nak,
    Stall,
}

/// A device behind its descriptors. Everything runs on the device's thread.
pub trait Model: Send + 'static {
    fn descriptors(&self) -> Descriptors;
    /// Class and vendor requests. None stalls.
    fn control(&mut self, setup: [u8; 8], data: &[u8]) -> Option<Vec<u8>>;
    /// The next packet of an endpoint the device sends on.
    fn packet(&mut self, endpoint: u8, size: usize, now: Instant) -> Answer;
    /// Data for an endpoint it receives on; how much of it, None for a stall.
    fn write(&mut self, endpoint: u8, data: &[u8], now: Instant) -> Option<usize>;
    fn clear_halt(&mut self, _endpoint: u8) {}
    /// How long until it may have something without being asked.
    fn next(&self, now: Instant) -> Option<Duration>;
}

#[derive(Clone, Debug)]
pub struct Descriptors {
    pub device: Vec<u8>,
    pub configuration: Vec<u8>,
    pub strings: Vec<String>,
    pub speed: Speed,
}

impl Descriptors {
    pub fn info(&self) -> DeviceInfo {
        DeviceInfo::from_descriptors(&self.device, &self.configuration, self.speed)
            .expect("an emulated device's own descriptors")
    }

    /// Builds the configuration from interface, endpoint and class descriptors.
    fn new(
        ids: (u16, u16, u16),
        class: [u8; 3],
        packet0: u8,
        interfaces: u8,
        rest: &[&[u8]],
        speed: Speed,
        strings: [String; 3],
    ) -> Descriptors {
        let mut device = vec![18, 1, 0x10, 0x01];
        if speed == Speed::High {
            device[2..4].copy_from_slice(&[0x00, 0x02]);
        }
        device.extend(class);
        device.push(packet0);
        for id in [ids.0, ids.1, ids.2] {
            device.extend(id.to_le_bytes());
        }
        device.extend([1, 2, 3, 1]);
        let mut configuration = vec![9, 2, 0, 0, interfaces, 1, 0, 0x80, 50];
        for d in rest {
            configuration.extend(*d);
        }
        let total = configuration.len() as u16;
        configuration[2..4].copy_from_slice(&total.to_le_bytes());
        Descriptors { device, configuration, strings: strings.into(), speed }
    }
}

/// A transfer the "bus" has.
struct Job {
    request: Request,
    done: PipeDone,
    got: Vec<u8>,
    written: usize,
}

struct Bus {
    queues: HashMap<u8, VecDeque<Job>>,
    configuration: u8,
    gone: bool,
    transfers: u64,
    aborted: u64,
}

struct Shared {
    bus: Mutex<Bus>,
    wake: Condvar,
    descriptors: Descriptors,
    packets: HashMap<u8, usize>,
}

/// A plugged-in emulated device. Dropping the last handle unplugs it.
pub struct Fake {
    shared: Arc<Shared>,
    max_length: usize,
}

impl Fake {
    pub fn new(model: impl Model, max_length: usize) -> Fake {
        let descriptors = model.descriptors();
        let parsed = crate::descriptor::configuration(&descriptors.configuration)
            .expect("an emulated device's own descriptors");
        let packets = parsed.endpoints.iter().map(|e| (e.0, usize::from(e.1))).collect();
        let shared = Arc::new(Shared {
            bus: Mutex::new(Bus { queues: HashMap::new(), configuration: 0, gone: false, transfers: 0, aborted: 0 }),
            wake: Condvar::new(),
            descriptors,
            packets,
        });
        let weak = Arc::downgrade(&shared);
        std::thread::Builder::new()
            .name("fake-usb".into())
            .spawn(move || run(weak, model))
            .expect("spawning an emulated device");
        Fake { shared, max_length }
    }

    pub fn descriptors(&self) -> &Descriptors {
        &self.shared.descriptors
    }

    /// Transfers done, and transfers that an abort ended.
    pub fn counts(&self) -> (u64, u64) {
        let bus = lock(&self.shared.bus);
        (bus.transfers, bus.aborted)
    }

    /// Pulls the device: everything it still has fails.
    pub fn pull(&self) {
        let mut bus = lock(&self.shared.bus);
        bus.gone = true;
        let queues = std::mem::take(&mut bus.queues);
        drop(bus);
        self.shared.wake.notify_all();
        drop(queues);
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        self.pull();
    }
}

impl Pipe for Fake {
    fn max_length(&self) -> usize {
        self.max_length
    }

    fn packet(&self, pipe: u8) -> usize {
        self.shared.packets.get(&pipe).copied().unwrap_or(0)
    }

    fn start(&self, _slot: usize, request: Request, done: PipeDone) {
        let pipe = request.pipe();
        if pipe != 0 && !self.shared.packets.contains_key(&pipe) {
            done.wrote(Status::Unsupported, 0);
            return;
        }
        let mut bus = lock(&self.shared.bus);
        if bus.gone {
            drop(bus);
            drop(done);
            return;
        }
        bus.queues.entry(pipe).or_default().push_back(Job { request, done, got: Vec::new(), written: 0 });
        drop(bus);
        self.shared.wake.notify_all();
    }

    fn abort(&self, pipe: u8) {
        let mut bus = lock(&self.shared.bus);
        let jobs = bus.queues.remove(&pipe).unwrap_or_default();
        bus.aborted += jobs.len() as u64;
        drop(bus);
        for job in jobs {
            end(job, Status::Cancelled);
        }
    }
}

fn end(job: Job, status: Status) {
    let actual = job.got.len().max(job.written);
    job.done.finish(status, actual, job.got);
}

fn run(shared: Weak<Shared>, mut model: impl Model) {
    let mut finished = Vec::new();
    loop {
        let Some(shared) = shared.upgrade() else { return };
        let now = Instant::now();
        let mut bus = lock(&shared.bus);
        if bus.gone {
            return;
        }
        let mut progress = false;
        let pipes: Vec<u8> = bus.queues.iter().filter(|q| !q.1.is_empty()).map(|q| *q.0).collect();
        for pipe in pipes {
            let packet = shared.packets.get(&pipe).copied().unwrap_or(64);
            let configured = &mut bus.configuration;
            let mut configuration = *configured;
            let Some(job) = bus.queues.get_mut(&pipe).and_then(|q| q.front_mut()) else { continue };
            let status = service(&mut model, &shared.descriptors, &mut configuration, job, packet, now);
            bus.configuration = configuration;
            if let Some(status) = status {
                if let Some(job) = bus.queues.get_mut(&pipe).and_then(|q| q.pop_front()) {
                    finished.push((job, status));
                }
                bus.transfers += 1;
                progress = true;
            }
        }
        if progress {
            drop(bus);
            for (job, status) in finished.drain(..) {
                end(job, status);
            }
            continue;
        }
        // The model's own time, and now and then a look if anyone is left.
        let limit = model.next(now).unwrap_or(Duration::from_secs(1)).max(Duration::from_micros(200));
        drop(shared.wake.wait_timeout(bus, limit));
    }
}

/// Moves one transfer on. Some when it is over.
fn service(
    model: &mut impl Model,
    descriptors: &Descriptors,
    configuration: &mut u8,
    job: &mut Job,
    packet: usize,
    now: Instant,
) -> Option<Status> {
    match &job.request {
        Request::SetConfiguration { value } => {
            *configuration = *value;
            Some(Status::Ok)
        }
        Request::SetInterface { alternate, .. } => {
            Some(if *alternate == 0 { Status::Ok } else { Status::Stall })
        }
        Request::ClearHalt { endpoint } => {
            model.clear_halt(*endpoint);
            Some(Status::Ok)
        }
        Request::Control { setup, data, length } => {
            let answer = standard(descriptors, *configuration, *setup)
                .unwrap_or_else(|| model.control(*setup, data));
            let Some(mut answer) = answer else { return Some(Status::Stall) };
            answer.truncate(*length);
            job.got = answer;
            job.written = data.len();
            Some(Status::Ok)
        }
        Request::Read { endpoint, length } => loop {
            if job.got.len() >= *length {
                return Some(if job.got.len() > *length { Status::Overflow } else { Status::Ok });
            }
            match model.packet(*endpoint, packet, now) {
                Answer::Nak => return None,
                Answer::Stall => return Some(Status::Stall),
                Answer::Data(data) => {
                    let short = data.len() < packet;
                    job.got.extend(data);
                    if short && job.got.len() <= *length {
                        return Some(Status::Ok);
                    }
                }
            }
        },
        Request::Write { endpoint, data, .. } => {
            match model.write(*endpoint, &data[job.written..], now) {
                None => return Some(Status::Stall),
                Some(n) => job.written += n,
            }
            (job.written >= data.len()).then_some(Status::Ok)
        }
    }
}

/// The requests every device has to know. None: it isn't one of them.
fn standard(d: &Descriptors, configuration: u8, setup: [u8; 8]) -> Option<Option<Vec<u8>>> {
    if setup[0] & 0x60 != 0 {
        return None;
    }
    Some(match (setup[1], setup[3], setup[2]) {
        (6, 1, _) => Some(d.device.clone()),
        (6, 2, 0) => Some(d.configuration.clone()),
        (6, 3, 0) => Some(vec![4, 3, 0x09, 0x04]),
        (6, 3, n) => d.strings.get(usize::from(n) - 1).map(|s| {
            let mut v = vec![0, 3];
            v.extend(s.encode_utf16().flat_map(u16::to_le_bytes));
            v[0] = v.len() as u8;
            v
        }),
        (0, ..) => Some(vec![0, 0]),
        (8, ..) => Some(vec![configuration]),
        (1 | 3, ..) => Some(Vec::new()),
        _ => None,
    })
}
