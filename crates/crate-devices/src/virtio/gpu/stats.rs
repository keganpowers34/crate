// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The GPU thread's own timing, logged about every 5 s while the guest draws
//! (`CRATE_GPU_STATS=0` turns it off): what each frame costs crate before the
//! app sees it, so a log shared after scrolling a page says where the time
//! went. One line per window, nothing while the display is idle.

use std::time::{Duration, Instant};

/// How often a line is written, at most.
pub const WINDOW: Duration = Duration::from_secs(5);
/// Samples kept per kind and window; more are counted but not timed.
const CAP: usize = 20_000;

/// Durations in microseconds, for an average and a 99th percentile.
#[derive(Default)]
pub struct Times {
    us: Vec<u32>,
    count: u64,
    total_us: u64,
}

impl Times {
    pub fn add(&mut self, d: Duration) {
        let us = d.as_micros().min(u32::MAX as u128) as u32;
        self.count += 1;
        self.total_us += us as u64;
        if self.us.len() < CAP {
            self.us.push(us);
        }
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    /// "avg 1.20 p99 4.10 ms", or "-" with none.
    pub fn summary(&mut self) -> String {
        if self.count == 0 {
            return "-".into();
        }
        self.us.sort_unstable();
        let p99 = self.us[(self.us.len() * 99 / 100).min(self.us.len() - 1)];
        format!(
            "avg {:.2} p99 {:.2} ms",
            self.total_us as f64 / self.count as f64 / 1000.0,
            p99 as f64 / 1000.0
        )
    }
}

pub struct GpuStats {
    started: Instant,
    /// RESOURCE_FLUSHes the guest sent, and frames handed to the sink (a
    /// flush, a cursor move, a refresh).
    pub flushes: u64,
    pub cursor_frames: u64,
    /// The scanout read back from the renderer (glReadPixels) or copied from
    /// a 2D resource or blob, per flush.
    pub read: Times,
    pub read_bytes: u64,
    /// The sink's frame callback: the app's copy.
    pub sink: Times,
    /// SUBMIT_3D command buffers handed to the renderer.
    pub submit: Times,
    /// Cursor moves the guest sent; several in one go make one frame.
    pub cursor_moves: u64,
    /// The thread busy with commands, of the window's wall time.
    pub busy: Duration,
}

impl Default for GpuStats {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuStats {
    pub fn new() -> Self {
        GpuStats {
            started: Instant::now(),
            flushes: 0,
            cursor_frames: 0,
            read: Times::default(),
            read_bytes: 0,
            sink: Times::default(),
            submit: Times::default(),
            cursor_moves: 0,
            busy: Duration::ZERO,
        }
    }

    /// Whether `CRATE_GPU_STATS` leaves the stats on (the default).
    pub fn enabled() -> bool {
        std::env::var("CRATE_GPU_STATS").map_or(true, |v| v != "0")
    }

    /// The line for the window so far, once it is `WINDOW` old, starting a
    /// new one; None before that, or when nothing was drawn.
    pub fn take_line(&mut self, now: Instant) -> Option<String> {
        let elapsed = now.saturating_duration_since(self.started);
        if elapsed < WINDOW {
            return None;
        }
        let mut done = std::mem::take(self);
        if done.sink.count() == 0 && done.flushes == 0 && done.submit.count() == 0 {
            return None;
        }
        let secs = elapsed.as_secs_f64();
        let frames = done.sink.count();
        let per_flush = if done.read.count() > 0 {
            done.read_bytes as f64 / done.read.count() as f64 / 1e6
        } else {
            0.0
        };
        Some(format!(
            "virtio-gpu: {secs:.1} s: {} flushes, {frames} frames ({:.1}/s, {} cursor-only from {} moves); \
             readback {} {per_flush:.2} MB/flush; app copy {}; {} submits {}; GPU thread busy {:.0}%",
            done.flushes,
            frames as f64 / secs,
            done.cursor_frames,
            done.cursor_moves,
            done.read.summary(),
            done.sink.summary(),
            done.submit.count(),
            done.submit.summary(),
            100.0 * done.busy.as_secs_f64() / secs,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarises_a_window() {
        let mut s = GpuStats::new();
        let t0 = s.started;
        assert_eq!(
            s.take_line(t0 + WINDOW),
            None,
            "nothing drawn, nothing said"
        );
        let mut s = GpuStats::new();
        let t0 = s.started;
        s.flushes = 3;
        for ms in [1, 2, 9] {
            s.read.add(Duration::from_millis(ms));
            s.sink.add(Duration::from_micros(100));
        }
        s.read_bytes = 3_000_000;
        s.busy = Duration::from_millis(500);
        assert_eq!(s.take_line(t0 + Duration::from_secs(1)), None, "too soon");
        let line = s.take_line(t0 + WINDOW).unwrap();
        assert!(line.contains("3 flushes, 3 frames"), "{line}");
        assert!(
            line.contains("readback avg 4.00 p99 9.00 ms 1.00 MB/flush"),
            "{line}"
        );
        assert!(line.contains("app copy avg 0.10 p99 0.10 ms"), "{line}");
        assert!(line.contains("busy 10%"), "{line}");
        assert_eq!(s.flushes, 0, "a new window");
    }
}
