// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The bytes of USB/IP v1.1.1, from the protocol's documentation
//! (Documentation/usb/usbip_protocol.rst). Everything is big endian except a
//! control transfer's setup packet, which stays as USB has it.

use crate::device::DeviceInfo;

pub const VERSION: u16 = 0x0111;
/// The port IANA assigned to USB/IP.
pub const PORT: u16 = 3240;

pub const OP_REQ_IMPORT: u16 = 0x8003;
pub const OP_REP_IMPORT: u16 = 0x0003;
pub const OP_REQ_DEVLIST: u16 = 0x8005;
pub const OP_REP_DEVLIST: u16 = 0x0005;

/// Not part of USB/IP: waits until the devices have changed. The request ends
/// with the change number the client knows (4 bytes, 0 at first), the reply
/// with the current one. It spares a guest's helper asking for the list again
/// and again; a server that doesn't know it hangs up, as for any other code.
pub const OP_REQ_CHANGE: u16 = 0x80ca;
pub const OP_REP_CHANGE: u16 = 0x00ca;

pub const CMD_SUBMIT: u32 = 1;
pub const CMD_UNLINK: u32 = 2;
pub const RET_SUBMIT: u32 = 3;
pub const RET_UNLINK: u32 = 4;

pub const OP_HEADER: usize = 8;
pub const BUSID: usize = 32;
pub const PATH: usize = 256;
/// A device in a reply: path, busid and its numbers.
pub const DEVICE: usize = 312;
/// The header of every command and reply once a device is imported.
pub const HEADER: usize = 48;
/// One packet of an isochronous transfer: offset, length, actual length, status.
pub const ISO_PACKET: usize = 16;

/// The guest takes a short read as an error.
pub const SHORT_NOT_OK: u32 = 0x0001;
/// A bulk write that fills its last packet ends with an empty one.
pub const ZERO_PACKET: u32 = 0x0040;

fn be16(b: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([b[at], b[at + 1]])
}

fn be32(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// What starts a connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Op {
    pub version: u16,
    pub code: u16,
}

impl Op {
    pub fn parse(b: &[u8; OP_HEADER]) -> Op {
        Op { version: be16(b, 0), code: be16(b, 2) }
    }
}

pub fn op_reply(code: u16, status: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity(OP_HEADER);
    v.extend(VERSION.to_be_bytes());
    v.extend(code.to_be_bytes());
    v.extend(status.to_be_bytes());
    v
}

/// The busid of an import request, if it is one a server could have given out.
pub fn busid(b: &[u8; BUSID]) -> Option<&str> {
    let end = b.iter().position(|&c| c == 0)?;
    std::str::from_utf8(&b[..end]).ok().filter(|s| !s.is_empty())
}

fn fixed(out: &mut Vec<u8>, s: &str, size: usize) {
    let bytes = &s.as_bytes()[..s.len().min(size - 1)];
    out.extend(bytes);
    out.resize(out.len() + size - bytes.len(), 0);
}

/// The 312 bytes that describe a device in both replies.
pub fn device(out: &mut Vec<u8>, d: &DeviceInfo) {
    fixed(out, &format!("/crate/usb/{}", d.busid), PATH);
    fixed(out, &d.busid, BUSID);
    out.extend(u32::from(d.bus).to_be_bytes());
    out.extend(u32::from(d.number).to_be_bytes());
    out.extend((d.speed as u32).to_be_bytes());
    out.extend(d.vendor.to_be_bytes());
    out.extend(d.product.to_be_bytes());
    out.extend(d.release.to_be_bytes());
    out.extend([d.class, d.subclass, d.protocol]);
    out.extend([d.configuration, d.configurations, d.interfaces.len() as u8]);
}

pub fn device_list(devices: &[DeviceInfo]) -> Vec<u8> {
    let mut v = op_reply(OP_REP_DEVLIST, 0);
    v.extend((devices.len() as u32).to_be_bytes());
    for d in devices {
        device(&mut v, d);
        for i in &d.interfaces {
            v.extend([i.class, i.subclass, i.protocol, 0]);
        }
    }
    v
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Submit {
    pub seq: u32,
    pub devid: u32,
    pub dir_in: bool,
    pub endpoint: u32,
    pub flags: u32,
    pub length: i32,
    /// 0 or -1 unless the transfer is isochronous.
    pub packets: i32,
    pub setup: [u8; 8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Submit(Submit),
    Unlink { seq: u32, devid: u32, target: u32 },
}

impl Command {
    /// None for a command there is no such thing as: the stream is lost then,
    /// since what follows a header depends on what it is.
    pub fn parse(b: &[u8; HEADER]) -> Option<Command> {
        let seq = be32(b, 4);
        let devid = be32(b, 8);
        match be32(b, 0) {
            CMD_SUBMIT => {
                let dir_in = match be32(b, 12) {
                    0 => false,
                    1 => true,
                    _ => return None,
                };
                let mut setup = [0; 8];
                setup.copy_from_slice(&b[40..48]);
                Some(Command::Submit(Submit {
                    seq,
                    devid,
                    dir_in,
                    endpoint: be32(b, 16),
                    flags: be32(b, 20),
                    length: be32(b, 24) as i32,
                    packets: be32(b, 32) as i32,
                    setup,
                }))
            }
            CMD_UNLINK => Some(Command::Unlink { seq, devid, target: be32(b, 20) }),
            _ => None,
        }
    }
}

fn header(command: u32, seq: u32, status: i32) -> Vec<u8> {
    let mut v = Vec::with_capacity(HEADER);
    v.extend(command.to_be_bytes());
    v.extend(seq.to_be_bytes());
    v.extend([0; 12]);
    v.extend(status.to_be_bytes());
    v
}

/// The reply to a transfer. `data` is what a read got. For an isochronous
/// transfer, `failed_packets` says how many packets it had, all of which are
/// reported as failed with `status` (the server does none so far).
pub fn ret_submit(seq: u32, status: i32, actual: u32, data: &[u8], failed_packets: u32) -> Vec<u8> {
    let mut v = header(RET_SUBMIT, seq, status);
    v.reserve(HEADER - v.len() + data.len() + failed_packets as usize * ISO_PACKET);
    v.extend(actual.to_be_bytes());
    v.extend(0u32.to_be_bytes());
    let packets = if failed_packets > 0 { failed_packets } else { u32::MAX };
    v.extend(packets.to_be_bytes());
    v.extend(failed_packets.to_be_bytes());
    v.extend([0; 8]);
    v.extend(data);
    for _ in 0..failed_packets {
        v.extend([0; 12]);
        v.extend(status.to_be_bytes());
    }
    v
}

pub fn ret_unlink(seq: u32, status: i32) -> Vec<u8> {
    let mut v = header(RET_UNLINK, seq, status);
    v.resize(HEADER, 0);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(w: [u32; 12]) -> [u8; HEADER] {
        let mut b = [0; HEADER];
        for (i, x) in w.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&x.to_be_bytes());
        }
        b
    }

    /// The captures the protocol's documentation ends with.
    #[test]
    fn parses_the_documented_captures() {
        let read = words([1, 0xd05, 0x1000f, 1, 1, 0x200, 0x40, u32::MAX, 0, 4, 0, 0]);
        let Some(Command::Submit(s)) = Command::parse(&read) else { panic!() };
        assert!(s.dir_in);
        assert_eq!((s.seq, s.devid, s.endpoint, s.length), (0xd05, 0x1000f, 1, 0x40));
        let write = words([1, 0xd06, 0x1000f, 0, 1, 0, 0x40, u32::MAX, 0, 4, 0, 0]);
        let Some(Command::Submit(s)) = Command::parse(&write) else { panic!() };
        assert!(!s.dir_in);
        assert_eq!(Command::parse(&words([3; 12])), None);
        assert_eq!(Command::parse(&words([1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0])), None);
        assert_eq!(
            Command::parse(&words([2, 9, 0x1000f, 0, 0, 7, 0, 0, 0, 0, 0, 0])),
            Some(Command::Unlink { seq: 9, devid: 0x1000f, target: 7 })
        );
    }

    #[test]
    fn replies_have_the_documented_layout() {
        let r = ret_submit(0xd06, 0, 0x40, &[], 0);
        assert_eq!(r, words([3, 0xd06, 0, 0, 0, 0, 0x40, 0, u32::MAX, 0, 0, 0]));
        let r = ret_unlink(5, -104);
        assert_eq!(r, words([4, 5, 0, 0, 0, (-104i32) as u32, 0, 0, 0, 0, 0, 0]));
        let r = ret_submit(1, -38, 0, &[], 3);
        assert_eq!(r.len(), HEADER + 3 * ISO_PACKET);
        assert_eq!(be32(&r, 32), 3);
    }

    #[test]
    fn a_busid_must_end() {
        assert_eq!(busid(&[b'1'; BUSID]), None);
        assert_eq!(busid(&[0; BUSID]), None);
        let mut b = [0; BUSID];
        b[..3].copy_from_slice(b"1-2");
        assert_eq!(busid(&b), Some("1-2"));
        b[..3].copy_from_slice(&[0xff, 0xfe, 0xfd]);
        assert_eq!(busid(&b), None);
    }
}
