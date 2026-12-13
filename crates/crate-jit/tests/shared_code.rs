// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Several CPUs running the same shared kernel code (`SharedCode`) at once,
//! on their own threads, while they translate it, patch its chains, and
//! drop and translate its pages again: every run must compute the same
//! result.

use std::sync::Arc;

use crate_core::memory::{GuestMemory, HeapRam, RamBlock};
use crate_jit::backend::{CodeCache, Cpu, SharedCode, Stop};

const RAM: u64 = 0x4000_0000;
const LOOPS: u64 = 300;

/// Page A: x1 = LOOPS; loop { x0 += 1; bl B; x1 -= 1 } ; brk #1
/// Page B: x0 += 2; b C.   Page C: x2 += 1; ret.
fn program(mem: &GuestMemory) {
    let a = [
        0xd280_0001 | (LOOPS as u32) << 5, // movz x1, #LOOPS
        0x9100_0400,                       // add x0, x0, #1
        0x9400_03fe,                       // bl RAM+0x1000
        0xd100_0421,                       // sub x1, x1, #1
        0xb5ff_ffa1,                       // cbnz x1, -12
        0xd420_0020,                       // brk #1
    ];
    let b = [0x9100_0800, 0x1400_03ff]; // add x0, x0, #2 ; b RAM+0x2000
    let c = [0x9100_0442, 0xd65f_03c0]; // add x2, x2, #1 ; ret
    for (page, words) in [(0u64, &a[..]), (0x1000, &b[..]), (0x2000, &c[..])] {
        for (i, w) in words.iter().enumerate() {
            mem.write_u32(RAM + page + 4 * i as u64, *w).unwrap();
        }
    }
}

#[test]
fn cpus_racing_through_shared_code_all_compute_the_same() {
    let block: Arc<dyn RamBlock> = Arc::new(HeapRam::new(0x10000).unwrap());
    let mem = Arc::new(GuestMemory::new(vec![(RAM, block)]).unwrap());
    program(&mem);
    let code = SharedCode::standalone(1 << 20, true).unwrap();
    let threads: Vec<_> = (0..4)
        .map(|t| {
            let mem = mem.clone();
            let code = code.clone();
            std::thread::spawn(move || {
                let mut cpu = Cpu::new(mem);
                let mut cache = CodeCache::new(1 << 20).unwrap();
                cache.share_code(code.clone());
                let rounds = std::env::var("CRATE_STRESS_ROUNDS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(60u64);
                for round in 0..rounds {
                    cpu.state.x[0] = 0;
                    cpu.state.x[2] = 0;
                    cpu.state.pc = RAM;
                    cpu.state.pstate = 0b0101; // EL1h, MMU off
                    assert_eq!(
                        cpu.run(&mut cache),
                        Stop::Brk(1),
                        "thread {t} round {round}"
                    );
                    assert_eq!(cpu.state.x[0], 3 * LOOPS, "thread {t} round {round}");
                    assert_eq!(cpu.state.x[2], LOOPS, "thread {t} round {round}");
                    // Now and then a page's code is invalidated, as by an IC
                    // IVAU this CPU issued: the others still run the old
                    // blocks while this one translates the page anew.
                    if (round + t) % 7 == 3 {
                        let pa = RAM + ((round + t) % 3) * 0x1000;
                        code.invalidate_page(pa);
                        cache.invalidate_page(pa);
                    }
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    let (_, blocks) = code.usage();
    assert!(blocks > 0);
    assert!(code.made.load(std::sync::atomic::Ordering::Relaxed) >= 3);
    // Chains were patched into the code the others were running.
    assert!(code.chains.load(std::sync::atomic::Ordering::Relaxed) > 0);
}
