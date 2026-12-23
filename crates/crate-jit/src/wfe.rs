// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A CPU's waits for an event (WFE). Each WFE leaves translated code; the
//! dispatcher yields and runs the guest's loop again. With
//! `CRATE_JIT_WFE_ADAPTIVE=1` a CPU that has spun like that on one unchanged
//! exclusive location for `SPIN_US` parks in short timed sleeps instead
//! (nothing wakes a CPU when another stores to the location, so a sleep is
//! at most `PARK_US`). `CRATE_JIT_STATS=1` counts the waits by length.

use std::collections::HashMap;

/// How long a wait spins before it parks, and one sleep's length.
const SPIN_US: u64 = 500;
const PARK_US: u64 = 20;
/// A CPU that comes back to a WFE this long after it went on from the last
/// one ran something else in between: that is another wait, even at the same
/// place for the same value (a lock taken, let go and waited for again).
const GAP_US: u64 = 50;

/// What a wait is for: the guest PC, and the reserved location and what it
/// held.
pub type Key = (u64, u64, u64, u64);

struct Wait {
    key: Key,
    since: u64,
    resumed: u64,
}

impl Wait {
    fn goes_on(&self, key: &Key, now: u64, gap: u64) -> bool {
        self.key == *key && now.saturating_sub(self.resumed) < gap
    }
}

pub struct Waits {
    adaptive: bool,
    /// Counter ticks per second.
    hz: u64,
    spin: Option<Wait>,
    stats: Option<Box<Stats>>,
}

impl Waits {
    pub fn new(adaptive: bool, stats: bool, hz: u64) -> Self {
        Waits {
            adaptive,
            hz,
            spin: None,
            stats: stats.then(Box::default),
        }
    }

    pub fn from_env(stats: bool) -> Self {
        let on = std::env::var("CRATE_JIT_WFE_ADAPTIVE").as_deref() == Ok("1");
        Self::new(on, stats, crate_host::jit::counter::frequency())
    }

    /// The CPU did something other than wait: the next wait spins first.
    pub fn end(&mut self) {
        self.spin = None;
    }

    /// Whether `exit` needs the time (and `resumed` a call).
    pub fn wanted(&self) -> bool {
        self.adaptive || self.stats.is_some()
    }

    /// The guest waits for an event, for `key` if it holds a reservation:
    /// until when to sleep, or `None` to yield and look again.
    pub fn exit(&mut self, key: Option<Key>, el: usize, now: u64) -> Option<u64> {
        let gap = self.hz * GAP_US / 1_000_000;
        if let Some(s) = &mut self.stats {
            s.exit(key, el, now, gap, self.hz);
        }
        if !self.adaptive {
            return None;
        }
        let Some(key) = key else {
            self.spin = None;
            return None;
        };
        match &self.spin {
            Some(w) if w.goes_on(&key, now, gap) => (now.saturating_sub(w.since)
                >= self.hz * SPIN_US / 1_000_000)
                .then(|| now + self.hz * PARK_US / 1_000_000),
            _ => {
                self.spin = Some(Wait {
                    key,
                    since: now,
                    resumed: now,
                });
                None
            }
        }
    }

    /// The CPU goes on to look again, having slept or yielded.
    pub fn resumed(&mut self, now: u64, parked: bool) {
        if let Some(w) = &mut self.spin {
            w.resumed = now;
        }
        if let Some(s) = &mut self.stats {
            s.parks += parked as u64;
            if let Some((w, _)) = &mut s.current {
                w.resumed = now;
            }
        }
    }

    /// The counts so far (`CRATE_JIT_STATS=1`).
    pub fn report(&self, cpu: usize) -> Option<String> {
        self.stats.as_ref().map(|s| s.report(cpu, self.hz))
    }
}

/// Upper ends of the length classes, in microseconds.
const ENDS: [u64; 7] = [10, 50, 100, 500, 1000, 5000, u64::MAX];

#[derive(Default)]
struct Stats {
    current: Option<(Wait, usize)>,
    /// Waits and their ticks by kind (EL0 and EL1 on a reservation, WFE
    /// without one) and length.
    waits: [[(u64, u64); ENDS.len()]; 3],
    /// Waits of `SPIN_US` or more by guest PC: how many, and their ticks.
    long: HashMap<u64, (u64, u64)>,
    exits: u64,
    parks: u64,
}

impl Stats {
    fn exit(&mut self, key: Option<Key>, el: usize, now: u64, gap: u64, hz: u64) {
        self.exits += 1;
        let kind = if key.is_some() { el.min(1) } else { 2 };
        let key = key.unwrap_or((0, 0, 0, 0));
        if let Some((w, k)) = &self.current
            && *k == kind
            && w.goes_on(&key, now, gap)
        {
            return;
        }
        let old = self.current.replace((
            Wait {
                key,
                since: now,
                resumed: now,
            },
            kind,
        ));
        if let Some((w, k)) = old {
            Self::count(&mut self.waits, &mut self.long, &w, k, hz);
        }
    }

    fn count(
        waits: &mut [[(u64, u64); ENDS.len()]; 3],
        long: &mut HashMap<u64, (u64, u64)>,
        w: &Wait,
        kind: usize,
        hz: u64,
    ) {
        let ticks = w.resumed - w.since;
        let us = ticks * 1_000_000 / hz.max(1);
        let class = ENDS.iter().position(|&e| us < e).unwrap_or(ENDS.len() - 1);
        let c = &mut waits[kind][class];
        *c = (c.0 + 1, c.1 + ticks);
        if us >= SPIN_US {
            let l = long.entry(w.key.0).or_default();
            *l = (l.0 + 1, l.1 + ticks);
        }
    }

    fn report(&self, cpu: usize, hz: u64) -> String {
        let (mut waits, mut long) = (self.waits, self.long.clone());
        if let Some((w, k)) = &self.current {
            Self::count(&mut waits, &mut long, w, *k, hz);
        }
        let us = |ticks: u64| ticks as u128 * 1_000_000 / hz.max(1) as u128;
        let list = |row: &[(u64, u64); ENDS.len()]| {
            let v: Vec<_> = row.iter().map(|&(n, t)| format!("{n}/{}", us(t))).collect();
            v.join(",")
        };
        let mut top: Vec<_> = long.into_iter().collect();
        top.sort_by_key(|&(_, (_, t))| std::cmp::Reverse(t));
        let top: Vec<_> = top
            .iter()
            .take(6)
            .map(|(pc, (n, t))| format!("{pc:#x}:{n}/{}", us(*t)))
            .collect();
        format!(
            "crate: cpu{cpu} wfe-waits now_us={} exits={} parks={} (waits/us in <10,<50,<100,<500,<1000,<5000,more us) \
             el0={} el1={} plain={} long=[{}]",
            us(crate_host::jit::counter::now()),
            self.exits,
            self.parks,
            list(&waits[0]),
            list(&waits[1]),
            list(&waits[2]),
            top.join(" ")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: Key = (0x1000, 0x8000, 1, 0);

    /// 1 MHz: a tick is a microsecond.
    fn waits() -> Waits {
        Waits::new(true, true, 1_000_000)
    }

    #[test]
    fn parks_only_after_spinning_on_one_unchanged_location() {
        let mut w = waits();
        for t in 0..500 {
            assert_eq!(w.exit(Some(K), 1, t), None);
            w.resumed(t, false);
        }
        assert_eq!(w.exit(Some(K), 1, 500), Some(520));
        w.resumed(560, true);
        assert_eq!(w.exit(Some(K), 1, 561), Some(581));
        w.resumed(600, true);
        // Another value there: a new wait.
        assert_eq!(w.exit(Some((K.0, K.1, 2, 0)), 1, 601), None);
        // No reservation (the kernel's delay loop): never parks.
        for t in 700..2000 {
            assert_eq!(w.exit(None, 1, t), None);
            w.resumed(t, false);
        }
    }

    #[test]
    fn a_wait_after_other_work_spins_again() {
        let mut w = waits();
        w.exit(Some(K), 1, 0);
        w.resumed(1, false);
        // The same lock, held by the same owner value, 3 ms later.
        assert_eq!(w.exit(Some(K), 1, 3000), None);
        w.resumed(3000, false);
        // An interrupt or a kick in between does the same.
        for t in 3001..3600 {
            w.exit(Some(K), 1, t);
            w.resumed(t, false);
        }
        assert!(w.exit(Some(K), 1, 3600).is_some());
        w.end();
        assert_eq!(w.exit(Some(K), 1, 3601), None);
    }

    #[test]
    fn counts_waits_by_length() {
        let mut w = waits();
        for t in 0..700 {
            w.exit(Some(K), 1, t);
            w.resumed(t, false);
        }
        w.exit(Some(K), 0, 5000);
        w.resumed(5005, false);
        w.exit(None, 1, 9000);
        w.resumed(9020, false);
        let r = w.report(2).unwrap();
        assert!(r.contains("el0=1/5,0/0,0/0,0/0,0/0,0/0,0/0"), "{r}");
        assert!(r.contains("el1=0/0,0/0,0/0,0/0,1/699,0/0,0/0"), "{r}");
        assert!(r.contains("plain=0/0,1/20,"), "{r}");
        assert!(r.contains("long=[0x1000:1/699]"), "{r}");
    }
}
