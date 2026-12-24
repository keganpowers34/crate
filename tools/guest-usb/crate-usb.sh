#!/bin/sh
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# USB devices plugged into the iPad, inside Ubuntu.
#
#   sudo sh crate-usb.sh             install (or update) and start
#   sudo sh crate-usb.sh --revert    remove everything it added
#   sh crate-usb.sh --status         what is attached
#
# It adds a small service that asks the app's USB/IP server (10.0.2.2:3240) for
# devices and attaches each with the kernel's own vhci_hcd driver. It needs
# python3, which Ubuntu's desktop has, and nothing from the network.
set -eu
PROGRAM=/usr/local/sbin/crate-usb
UNIT=/etc/systemd/system/crate-usb.service
RULES=/etc/udev/rules.d/70-crate-usb.rules

case "${1:-}" in
    ''|--install) ;;
    --status)
        [ -x $PROGRAM ] || { echo "crate-usb is not installed"; exit 1; }
        exec $PROGRAM --status ;;
    --revert|--remove|--uninstall)
        [ "$(id -u)" = 0 ] || { echo "run it with sudo" >&2; exit 1; }
        systemctl disable --now crate-usb.service >/dev/null 2>&1 || true
        [ ! -x $PROGRAM ] || $PROGRAM --detach || true
        rm -f $PROGRAM $UNIT $RULES
        systemctl daemon-reload >/dev/null 2>&1 || true
        udevadm control --reload >/dev/null 2>&1 || true
        echo "crate-usb is removed"
        exit 0 ;;
    *) sed -n '6,14s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac

[ "$(id -u)" = 0 ] || { echo "run it with sudo" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 is missing: sudo apt install python3" >&2; exit 1; }
if ! modinfo vhci-hcd >/dev/null 2>&1; then
    echo "this kernel ($(uname -r)) has no vhci-hcd module, so it can't attach USB devices" >&2
    exit 1
fi

new=$(mktemp "$PROGRAM.XXXXXX")
trap 'rm -f "$new"' EXIT
cat > "$new" <<'PYTHON'
#!/usr/bin/python3
"""Attaches the USB devices that crate's USB/IP server offers (see crate-usb.sh)."""
import argparse
import glob
import os
import re
import socket
import struct
import subprocess
import sys
import time

VHCI = "/sys/devices/platform/vhci_hcd.0"
VERSION = 0x0111
NO_PORT = "no free port"
FREE = 4  # VDEV_ST_NULL: nothing is attached to the port
SPEEDS = {1: "low", 2: "full", 3: "high", 5: "super", 6: "super+"}


def log(*what):
    print(*what, flush=True)


def ports():
    """[(hub, port, status, devid)] of every virtual port, from lines like
    `hs  0000 004 000 00000000 000000 0-0`."""
    found = []
    for path in sorted(glob.glob(VHCI + "/status*")):
        with open(path) as f:
            for line in f:
                m = re.match(r"(hs|ss)\s+(\d+)\s+(\d+)\s+\d+\s+([0-9a-f]+)\s", line)
                if m:
                    found.append((m[1], int(m[2]), int(m[3]), int(m[4], 16)))
    return found


def receive(s, n):
    data = b""
    while len(data) < n:
        got = s.recv(n - len(data))
        if not got:
            raise ConnectionError("the server hung up")
        data += got
    return data


def request(address, code, payload=b"", timeout=10):
    """Asks one thing and returns the open socket and the reply's status."""
    s = socket.create_connection(address, timeout=5)
    try:
        s.settimeout(timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.sendall(struct.pack(">HHI", VERSION, code, 0) + payload)
        _, reply, status = struct.unpack(">HHI", receive(s, 8))
        if reply != code & 0x7FFF:
            raise ConnectionError(f"reply {reply:#x} to {code:#x}")
        return s, status
    except BaseException:
        s.close()
        raise


DEVICE = struct.Struct(">256s32sIIIHHHBBBBBB")


def device(data):
    d = DEVICE.unpack(data)
    return {
        "busid": d[1].split(b"\0")[0].decode("ascii", "replace"),
        "devid": (d[2] << 16 | d[3]) & 0xFFFFFFFF,
        "speed": d[4],
        "id": f"{d[5]:04x}:{d[6]:04x}",
        "interfaces": d[13],
    }


def devices(address):
    s, status = request(address, 0x8005)
    with s:
        count = struct.unpack(">I", receive(s, 4))[0]
        if status or count > 256:
            raise ConnectionError(f"a list of {count} devices, status {status}")
        found = []
        for _ in range(count):
            d = device(receive(s, DEVICE.size))
            receive(s, 4 * d["interfaces"])
            found.append(d)
        return found


def attach(address, wanted):
    """Imports a device and gives its connection to the kernel."""
    s, status = request(address, 0x8003, wanted["busid"].encode().ljust(32, b"\0"))
    with s:
        if status:
            return f"in use elsewhere (status {status})"
        d = device(receive(s, DEVICE.size))
        if d["speed"] not in SPEEDS:
            return f"speed {d['speed']}?"
        hub = "ss" if d["speed"] >= 5 else "hs"
        free = [p for h, p, state, _ in ports() if h == hub and state == FREE]
        if not free:
            return NO_PORT
        s.settimeout(None)
        with open(VHCI + "/attach", "w") as f:
            f.write(f"{free[0]} {s.fileno()} {d['devid']} {d['speed']}")
        log(f"attached {d['id']} ({d['busid']}, {SPEEDS[d['speed']]} speed) to port {free[0]}")
        return None  # the kernel has its own reference to the socket


def wait(address, known):
    """Until the server's devices change; how it is now."""
    s, _ = request(address, 0x80CA, struct.pack(">I", known), timeout=90)
    with s:
        return struct.unpack(">I", receive(s, 4))[0]


def load():
    if not os.path.isdir(VHCI):
        subprocess.run(["modprobe", "vhci-hcd"], check=True)
    for _ in range(50):
        if os.path.exists(VHCI + "/attach"):
            return
        time.sleep(0.1)
    raise OSError("vhci-hcd is loaded but has no " + VHCI)


def serve(address):
    load()
    log(f"looking for devices at {address[0]}:{address[1]}")
    known, there, complaints = 0, None, {}
    while True:
        pause = 0
        try:
            missing = False
            attached = {devid for _, _, state, devid in ports() if state != FREE}
            offered = devices(address)
            for d in offered:
                if d["devid"] in attached:
                    continue
                problem = attach(address, d)
                missing |= problem == NO_PORT
                if problem and complaints.get(d["devid"]) != problem:
                    log(f"{d['id']} ({d['busid']}): {problem}")
                complaints[d["devid"]] = problem
            complaints = {d["devid"]: complaints.get(d["devid"]) for d in offered}
            if there is not True:
                log(f"connected: {len(offered)} device(s)")
                there = True
            if missing:
                pause = 2
            else:
                try:
                    known = wait(address, known)
                except ConnectionError:
                    pause = 3  # another USB/IP server, which can't tell
        except (OSError, struct.error) as e:
            if there is not False:
                log(f"no USB server: {e}")
                there = False
            known, pause = 0, 5
        time.sleep(pause)


def status(address):
    if not os.path.isdir(VHCI):
        print("vhci-hcd is not loaded")
        return 1
    used = [p for p in ports() if p[2] != FREE]
    for hub, port, state, devid in used:
        print(f"port {port} ({hub}): device {devid >> 16}-{devid & 0xFFFF}, " + {6: "in use"}.get(state, f"state {state}"))
    print(f"{len(used)} attached")
    for tty in sorted(glob.glob("/sys/class/tty/tty*/device")):
        if "/vhci_hcd" in os.path.realpath(tty):
            print("/dev/" + tty.split("/")[-2])
    try:
        for d in devices(address):
            print(f"offered: {d['busid']} {d['id']} ({SPEEDS.get(d['speed'])} speed)")
    except OSError as e:
        print(f"no USB server at {address[0]}:{address[1]}: {e}")
    return 0


def detach():
    if os.path.isdir(VHCI):
        for _, port, state, _ in ports():
            if state != FREE:
                with open(VHCI + "/detach", "w") as f:
                    f.write(str(port))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default="10.0.2.2:3240", metavar="HOST:PORT")
    p.add_argument("--status", action="store_true")
    p.add_argument("--detach", action="store_true", help="give back every device")
    a = p.parse_args()
    host, _, port = a.server.rpartition(":")
    if a.status:
        return status((host, int(port)))
    if a.detach:
        return detach()
    return serve((host, int(port)))


if __name__ == "__main__":
    sys.exit(main())
PYTHON
python3 -c 'import sys; compile(open(sys.argv[1]).read(), "crate-usb", "exec")' "$new"
chmod 755 "$new"
mv -f "$new" $PROGRAM

cat > $UNIT <<'UNIT'
[Unit]
Description=USB devices of the iPad (crate)
After=systemd-modules-load.service network.target

[Service]
ExecStart=/usr/local/sbin/crate-usb
Restart=on-failure
RestartSec=10
Nice=5

[Install]
WantedBy=multi-user.target
UNIT

mkdir -p "$(dirname $RULES)"
cat > $RULES <<'RULES'
# Devices that crate attached: whoever sits at the screen may use a serial
# adapter without being in the group dialout, and ModemManager leaves it alone.
ACTION!="remove", SUBSYSTEM=="tty", SUBSYSTEMS=="platform", DRIVERS=="vhci_hcd", TAG+="uaccess", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1"
RULES

udevadm control --reload >/dev/null 2>&1 || true
systemctl daemon-reload
systemctl enable crate-usb.service >/dev/null 2>&1
systemctl restart crate-usb.service
echo "crate-usb is installed. See what is attached: sh $0 --status"
