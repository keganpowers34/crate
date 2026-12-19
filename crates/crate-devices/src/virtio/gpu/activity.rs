// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The host grants GPU access to the whole process. Register before creating
//! a renderer and remain registered until its destructor has finished.

use super::Shared;
use std::sync::atomic::Ordering;
use std::sync::{Arc, LazyLock, Mutex, Weak};
use std::time::{Duration, Instant};

pub static HOST_GRAPHICS: LazyLock<HostGraphics> = LazyLock::new(HostGraphics::default);

#[derive(Default)]
pub struct HostGraphics(Mutex<Registry>);

#[derive(Default)]
struct Registry {
    request: Request,
    displays: Vec<Weak<Shared>>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Request {
    generation: u64,
    pub(super) park_by: Option<Instant>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum TransitionError {
    Timeout,
    Superseded,
    Renderer(String),
}

impl HostGraphics {
    pub(super) fn register(&self, display: &Arc<Shared>) {
        let mut registry = self.0.lock().unwrap();
        display.request(registry.request);
        registry.displays.retain(|d| d.strong_count() != 0);
        registry.displays.push(Arc::downgrade(display));
    }

    /// Broadcast first, then wait using one deadline for all displays.
    /// Foregrounding only wakes the workers, even if a driver is still
    /// draining. A newer foreground request cancels old background waiters.
    pub fn set_foreground(
        &self,
        foreground: bool,
        timeout: Duration,
    ) -> Result<(), TransitionError> {
        let deadline = Instant::now() + timeout;
        let (request, displays) = {
            let mut registry = self.0.lock().unwrap();
            if registry.request.park_by.is_none() != foreground {
                registry.request.generation += 1;
                registry.request.park_by = (!foreground).then_some(deadline);
            }
            let request = registry.request;
            let displays: Vec<_> = registry.displays.iter().filter_map(Weak::upgrade).collect();
            for display in &displays {
                display.request(request);
            }
            (request, displays)
        };
        if !foreground {
            for display in displays {
                display.wait_until_parked(request, deadline)?;
            }
        }
        Ok(())
    }
}

impl Shared {
    fn request(&self, request: Request) {
        let mut w = self.work.lock().unwrap();
        w.activity = request;
        self.parking
            .store(request.park_by.is_some(), Ordering::Release);
        self.wake.notify_one();
        self.activity_changed.notify_all();
    }

    fn wait_until_parked(
        &self,
        request: Request,
        deadline: Instant,
    ) -> Result<(), TransitionError> {
        let mut w = self.work.lock().unwrap();
        loop {
            if w.activity.generation != request.generation {
                return Err(TransitionError::Superseded);
            }
            if w.gone {
                return Ok(());
            }
            if let Some(result) = &w.parked {
                return result.clone().map_err(TransitionError::Renderer);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(TransitionError::Timeout);
            }
            w = self.activity_changed.wait_timeout(w, remaining).unwrap().0;
        }
    }

    pub(super) fn begin_creation(&self) {
        let w = self.work.lock().unwrap();
        let mut w = self
            .wake
            .wait_while(w, |w| w.activity.park_by.is_some())
            .unwrap();
        w.parked = None;
    }
}

/// Wake waiters even if a renderer unwinds while being created or destroyed.
pub(super) struct WorkerLifetime(pub(super) Arc<Shared>);

impl Drop for WorkerLifetime {
    fn drop(&mut self) {
        let mut w = self.0.work.lock().unwrap_or_else(|e| e.into_inner());
        w.gone = true;
        self.0.reset_done.notify_all();
        self.0.activity_changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtio::gpu::{Gpu, GpuConfig};
    use crate_core::display::{DisplaySink, Frame, Mode};

    struct Sink;
    impl DisplaySink for Sink {
        fn active(&self) -> bool {
            false
        }
        fn frame(&self, _: &Frame) {}
    }

    #[test]
    fn new_displays_inherit_background_before_the_driver_is_created() {
        let host = HostGraphics::default();
        host.set_foreground(false, Duration::ZERO).unwrap();
        let created = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            let created = &created;
            let host = &host;
            let make = s.spawn(|| {
                let gpu = Gpu::with_activity(
                    GpuConfig {
                        modes: vec![Mode::new(640, 480)],
                        sink: Arc::new(Sink),
                        renderer: None,
                        window: None,
                    },
                    host,
                )
                .unwrap();
                created.store(true, Ordering::Release);
                gpu
            });
            let until = Instant::now() + Duration::from_secs(3);
            while host.0.lock().unwrap().displays.is_empty() && Instant::now() < until {
                std::thread::yield_now();
            }
            let registered = !host.0.lock().unwrap().displays.is_empty();
            let pending = !created.load(Ordering::Acquire);
            let ack = host.set_foreground(false, Duration::ZERO);
            host.set_foreground(true, Duration::ZERO).unwrap();
            drop(make.join().unwrap());
            assert!(registered && pending && ack.is_ok());
        });
    }
}
