#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The guest's side for mock.c: test.py ./mock"""
import os
import random
import socket
import struct
import subprocess
import sys
import threading
import time

p = subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
lines = []
threading.Thread(target=lambda: [lines.append(l.rstrip()) for l in p.stdout], daemon=True).start()


def tell(line, wait_for):
    start = len(lines)
    p.stdin.write(line + "\n")
    p.stdin.flush()
    end = time.time() + 5
    while not any(wait_for in l for l in lines[start:]):
        assert time.time() < end, f"{line}: no {wait_for!r} in {lines[start:]}"
        time.sleep(0.01)


def read(s, n):
    b = b""
    while len(b) < n:
        got = s.recv(n - len(b))
        if not got:
            raise EOFError
        b += got
    return b


class Device:
    def __init__(self, number):
        for _ in range(100):
            self.s = socket.create_connection(("127.0.0.1", 13240), timeout=10)
            self.s.sendall(struct.pack(">HHI32s", 0x0111, 0x8003, 0, b"1-%d" % number))
            if struct.unpack(">HHI", read(self.s, 8))[2] == 0:
                break
            time.sleep(0.05)
        d = read(self.s, 312)
        self.devid = struct.unpack(">II", d[288:296])
        assert struct.unpack(">I", d[296:300])[0] == 2, "full speed is 2 in USB/IP"
        self.seq, self.reads = 0, set()

    def submit(self, ep, data=None, length=0, setup=b""):
        self.seq += 1
        into = data is None
        length = length if into else len(data)
        self.s.sendall(struct.pack(">IIIIIIiiii8s", 1, self.seq, self.devid[0] << 16 | self.devid[1], into, ep, 0, length, 0, -1, 0, setup) + (data or b""))
        if into:
            self.reads.add(self.seq)
        return self.seq

    def unlink(self, seq):
        self.seq += 1
        self.s.sendall(struct.pack(">IIIIII24x", 2, self.seq, self.devid[0] << 16 | self.devid[1], 0, 0, seq))
        return self.seq

    def reply(self):
        command, seq, _, _, _, status, actual = struct.unpack(">IIIIIii", read(self.s, 48)[:28])
        return command, seq, status, read(self.s, actual) if command == 3 and seq in self.reads else actual

    def control(self, setup, data=None):
        n = self.submit(0, data, struct.unpack("<H", setup[6:])[0], setup)
        r = self.reply()
        assert r[:2] == (3, n), r
        return r[2:]


tell("plug", "plugged in")
tell("show", "endpoint 82: bulk in, 64 bytes")
assert "ID 0483:5740, version 2.00, class ef, full speed" in lines and "Product: Mock" in lines, lines
d = Device(1)
status, desc = d.control(bytes([0x80, 6, 0, 1, 0, 0, 18, 0]))
assert status == 0 and desc[:2] == b"\x12\x01" and len(desc) == 18
assert d.control(bytes([0, 9, 1, 0, 0, 0, 0, 0]), b"")[0] == 0
assert d.control(bytes([0x21, 0x20, 0, 0, 0, 0, 7, 0]), bytes(7)) == (0, 7)
assert d.control(bytes([0xC0, 1, 0, 0, 0, 0, 4, 0]))[0] == -32, "a stall is EPIPE"
print("ok descriptors, control, stall")

# Many reads and writes at once, some reads cancelled; the bytes come back whole and in order.
random.seed(18)
sent, got, waiting, cancelled, unlinks = bytearray(), bytearray(), [], 0, {}


def take():
    global cancelled
    command, seq, status, x = d.reply()
    if command == 4:
        target = unlinks.pop(seq)
        assert status in (0, -104), status
        if status == -104:
            waiting.remove(target)
            cancelled += 1
    elif seq in d.reads:
        assert status == 0, status
        waiting.remove(seq)
        got.extend(x)
    else:
        assert status == 0, status
    return seq


for i in range(3000):
    while len(waiting) < 12:
        waiting.append(d.submit(2, None, random.choice([64, 512, 4096, 100000])))
    if random.random() < 0.3:
        t = random.choice(waiting)
        if t not in unlinks.values():
            u = d.unlink(t)
            unlinks[u] = t
            while take() != u:
                pass
    data = os.urandom(random.choice([1, 63, 64, 65, 1000, 70000 if i % 100 == 0 else 200]))
    sent += data
    w = d.submit(1, data)
    while take() != w:
        pass
while len(got) < len(sent):
    if not waiting:
        waiting.append(d.submit(2, None, 100000))
    take()
assert got == sent, f"{len(got)} of {len(sent)}"
print(f"ok {len(sent)} bytes both ways, {cancelled} reads cancelled")

# Unplugged with reads waiting, plugged in again: the connection ends, the number is new.
for n in range(2, 22):
    tell("unplug", "unplugged")
    try:
        while True:
            d.reply()
    except (EOFError, ConnectionResetError):
        pass
    tell("plug", f"device {n}: ")
    d = Device(n)
    for _ in range(6):
        d.submit(2, None, 64)
    assert d.control(bytes([0x80, 6, 0, 1, 0, 0, 18, 0]))[0] == 0
print("ok 20 replugs")
tell("show", "in use: 1")
bad = [l for l in lines if "VIOLATION" in l]
p.stdin.close()
assert p.wait(10) == 0 and not bad, bad[:5]
print("ok, no violations")
