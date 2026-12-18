// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Hashes the translator's sources, so a cache of translations kept from an
//! earlier run (`pcache`) is used only by the same translator.

use std::hash::Hasher;

fn main() {
    let dir = std::path::Path::new("src");
    println!("cargo:rerun-if-changed=src");
    let mut names: Vec<_> = std::fs::read_dir(dir)
        .expect("src")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "rs"))
        .collect();
    names.sort();
    // Two FNV-1a hashes with different bases: 128 bits.
    let mut a = Fnv(0xcbf2_9ce4_8422_2325);
    let mut b = Fnv(0x6c62_272e_07bb_0142);
    for p in names {
        let text = std::fs::read(&p).expect("source");
        for h in [&mut a, &mut b] {
            h.write(p.file_name().unwrap().as_encoded_bytes());
            h.write(&[0]);
            h.write(&text);
            h.write(&[0xff]);
        }
    }
    println!(
        "cargo:rustc-env=CRATE_JIT_SRC_HASH={:016x}{:016x}",
        a.finish(),
        b.finish()
    );
}

struct Fnv(u64);

impl Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &x in bytes {
            self.0 = (self.0 ^ x as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
}
