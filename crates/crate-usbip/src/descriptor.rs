// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reads USB descriptors. A device writes them, so nothing in them is trusted:
//! lengths are checked, and what doesn't add up is an error or is left out.

use crate::device::Interface;

/// More interfaces than any real device has; USB/IP has one byte for the count.
pub const MAX_INTERFACES: usize = 32;

const DEVICE: u8 = 1;
const CONFIGURATION: u8 = 2;
const INTERFACE: u8 = 4;
const ENDPOINT: u8 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceDescriptor {
    pub vendor: u16,
    pub product: u16,
    pub release: u16,
    pub class: u8,
    pub subclass: u8,
    pub protocol: u8,
    pub configurations: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Configuration {
    pub value: u8,
    /// Each interface once, as its first alternate setting describes it.
    pub interfaces: Vec<Interface>,
    /// Address and packet size of each endpoint, as it is first described.
    pub endpoints: Vec<(u8, u16)>,
}

pub fn device(b: &[u8]) -> Result<DeviceDescriptor, &'static str> {
    if b.len() < 18 || b[0] < 18 || b[1] != DEVICE {
        return Err("not a device descriptor");
    }
    let u16le = |at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
    Ok(DeviceDescriptor {
        vendor: u16le(8),
        product: u16le(10),
        release: u16le(12),
        class: b[4],
        subclass: b[5],
        protocol: b[6],
        configurations: b[17],
    })
}

pub fn configuration(b: &[u8]) -> Result<Configuration, &'static str> {
    if b.len() < 9 || b[0] < 9 || b[1] != CONFIGURATION {
        return Err("not a configuration descriptor");
    }
    let total = usize::from(u16::from_le_bytes([b[2], b[3]])).min(b.len());
    let mut interfaces = Vec::new();
    let mut endpoints: Vec<(u8, u16)> = Vec::new();
    let mut seen = [false; 256];
    let mut at = usize::from(b[0]);
    while at + 2 <= total {
        let len = usize::from(b[at]);
        if len < 2 || at + len > total {
            break;
        }
        let d = &b[at..at + len];
        if d[1] == INTERFACE && len >= 9 && !seen[usize::from(d[2])] {
            seen[usize::from(d[2])] = true;
            if interfaces.len() < MAX_INTERFACES {
                interfaces.push(Interface { class: d[5], subclass: d[6], protocol: d[7] });
            }
        }
        if d[1] == ENDPOINT && len >= 7 && d[2] & 0x70 == 0 && !endpoints.iter().any(|e| e.0 == d[2]) {
            endpoints.push((d[2], u16::from_le_bytes([d[4], d[5]]) & 0x7ff));
        }
        at += len;
    }
    Ok(Configuration { value: b[5], interfaces, endpoints })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_an_interface_once_and_survives_nonsense() {
        let mut c = vec![9, 2, 0, 0, 2, 1, 0, 0x80, 50];
        c.extend([9, 4, 0, 0, 1, 0xff, 1, 2, 0]);
        c.extend([7, 5, 0x82, 2, 64, 0, 0]);
        c.extend([9, 4, 0, 1, 1, 0xff, 9, 9, 0]);
        c.extend([9, 4, 1, 0, 0, 3, 0, 0, 0]);
        c[2] = c.len() as u8;
        let parsed = configuration(&c).unwrap();
        assert_eq!(parsed.value, 1);
        assert_eq!(parsed.interfaces.len(), 2);
        assert_eq!(parsed.endpoints, [(0x82, 64)]);
        assert_eq!(parsed.interfaces[0], Interface { class: 0xff, subclass: 1, protocol: 2 });
        // A descriptor of length 0, one that runs past the end, a total that lies.
        for (at, v) in [(9, 0), (9, 255), (2, 255), (3, 255)] {
            let mut bad = c.clone();
            bad[at] = v;
            let _ = configuration(&bad).unwrap();
        }
        for n in 0..c.len() {
            let _ = configuration(&c[..n]);
            let _ = device(&c[..n]);
        }
    }
}
