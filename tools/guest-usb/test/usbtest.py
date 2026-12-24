#!/usr/bin/python3
"""Runs in the guest: plugs emulated devices in at the host (usbip-fake's command port) and uses them through the
kernel's own drivers. One line per check, "USB18 ok NAME ..." or "USB18 FAIL NAME ...".

usage: usbtest.py HOST PORT [CHECK...]"""
import fcntl, glob, hashlib, mmap, os, random, re, select, socket, struct, subprocess, sys, termios, threading, time, traceback

HOST, PORT = sys.argv[1], int(sys.argv[2])
FAILED = []
random.seed(18)


class Hub:
    """The command port; it goes away with the server and comes back."""
    def __call__(self, line):
        end = time.time() + 60
        while True:
            try:
                with socket.create_connection((HOST, PORT + 1), timeout=30) as s:
                    s.sendall(line.encode() + b"\n")
                    if line == "quit":
                        return ""
                    r = s.makefile().readline().strip()
                if r:
                    break
            except OSError:
                pass
            if time.time() > end:
                raise TimeoutError(f"no answer to {line}")
            time.sleep(0.3)
        if not r.startswith("ok"):
            raise RuntimeError(f"{line}: {r}")
        return r[3:]


hub = Hub()


def until(what, f, limit=60):
    t0 = time.monotonic()
    while not (v := f()):
        if time.monotonic() - t0 > limit:
            raise TimeoutError(f"{what} did not happen in {limit} s")
        time.sleep(0.02)
    return v


def ttys():
    return {"/dev/" + os.path.basename(p) for p in glob.glob("/sys/class/tty/ttyUSB*") + glob.glob("/sys/class/tty/ttyACM*")}


def plug(name):
    before = ttys()
    t0 = time.monotonic()
    n = hub("plug " + name)
    dev = until(f"a tty for {name}", lambda: next((d for d in ttys() - before if os.path.exists(d)), None))
    return int(n), dev, time.monotonic() - t0


def wait_gone(dev):
    """The node goes before the entry in /sys, which plug() looks at."""
    until(dev + " going away", lambda: dev not in ttys() and not os.path.exists(dev))


def unplug(n, dev=None):
    hub(f"unplug {n}")
    if dev:
        wait_gone(dev)


def open_raw(dev, speed=termios.B115200):
    fd = until(f"opening {dev}", lambda: try_open(dev))
    a = termios.tcgetattr(fd)
    a[0] = a[1] = a[3] = 0
    a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    a[4] = a[5] = speed
    a[6][termios.VMIN], a[6][termios.VTIME] = 1, 0
    termios.tcsetattr(fd, termios.TCSANOW, a)
    return fd


def try_open(dev):
    try:
        return os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    except OSError:
        return None


def pump(fd, data, limit=120):
    """Writes data and reads as much back at the same time."""
    got, sent, end = bytearray(), 0, time.monotonic() + limit
    while len(got) < len(data):
        r, w, _ = select.select([fd], [fd] if sent < len(data) else [], [], 5)
        if r:
            got += os.read(fd, 65536)
        if w:
            try:
                sent += os.write(fd, data[sent:sent + 4096])
            except BlockingIOError:
                pass
        if time.monotonic() > end or not (r or w):
            raise TimeoutError(f"{len(got)} of {len(data)} bytes came back, {sent} were taken")
    return bytes(got)


def echo(fd, size):
    data = random.randbytes(size)
    t0 = time.monotonic()
    got = pump(fd, data)
    dt = time.monotonic() - t0
    a, b = (hashlib.sha256(x).hexdigest()[:16] for x in (data, got))
    if a != b:
        at = next(i for i, (x, y) in enumerate(zip(data, got)) if x != y)
        raise ValueError(f"sent {a}, got {b}, first difference at {at} of {size}")
    return f"{size} bytes sha256 {a} both ways, {size / dt / 1024:.0f} KiB/s"


def drivers():
    """Each kind of adapter with its own kernel driver."""
    for name in ["ch340", "acm", "ftdi", "cp210x", "pl2303"]:
        n, dev, dt = plug(name)
        fd = open_raw(dev)
        driver = os.path.basename(os.readlink(f"/sys/class/tty/{os.path.basename(dev)}/device/driver"))
        yield f"{name}: {dev} by {driver} {dt:.2f} s after the plug; " + echo(fd, SIZE)
        os.close(fd)
        unplug(n, dev)


def modem_lines():
    n, dev, _ = plug("cp210x")
    fd = open_raw(dev)
    for lines in (termios.TIOCM_DTR, termios.TIOCM_DTR | termios.TIOCM_RTS):
        fcntl.ioctl(fd, termios.TIOCMSET, struct.pack("I", lines))
    termios.tcsendbreak(fd, 0)
    for speed in (termios.B9600, termios.B921600, termios.B115200):
        a = termios.tcgetattr(fd)
        a[4] = a[5] = speed
        termios.tcsetattr(fd, termios.TCSADRAIN, a)
    yield "DTR, RTS, break and speeds set; " + echo(fd, 5000)
    os.close(fd)
    unplug(n, dev)


def cancels():
    """Closing a port cancels its waiting reads (unlinks); nothing may leak into the next opening."""
    for name in ("ch340", "acm"):
        n, dev, _ = plug(name)
        for i in range(CANCELS):
            fd = open_raw(dev)
            if i % 3 == 0:
                if select.select([fd], [], [], 0.02)[0]:
                    raise ValueError(f"something came out of nowhere: {os.read(fd, 100)!r}")
            else:
                echo(fd, 1 + i * 37 % 700)
            os.close(fd)
        fd = open_raw(dev)
        done, aborted = next(x.split(":")[1:] for x in hub("list").split() if x.startswith(f"{n}="))
        if int(aborted) == 0:
            raise ValueError("no read was ever cancelled")
        yield f"{name}: {CANCELS} openings, {aborted} transfers cancelled, {done} done; " + echo(fd, 3000)
        os.close(fd)
        unplug(n, dev)


def blocked_reader(fd, out):
    os.set_blocking(fd, True)
    try:
        while True:
            b = os.read(fd, 100)
            if not b:
                out.append("end of file")
                return
    except OSError as e:
        out.append(os.strerror(e.errno))


def replug():
    """Pulled while a program reads, and put back: the helper attaches it again by itself."""
    n, dev, _ = plug("ch340")
    for i in range(REPLUGS):
        fd = open_raw(dev)
        out = []
        t = threading.Thread(target=blocked_reader, args=(fd, out), daemon=True)
        t.start()
        time.sleep(0.05)
        t0 = time.monotonic()
        hub(f"unplug {n}")
        t.join(20)
        if not out:
            raise TimeoutError("the reader still waits")
        gone = time.monotonic() - t0
        os.close(fd)
        wait_gone(dev)
        n, dev, dt = plug("ch340")
    fd = open_raw(dev)
    yield f"{REPLUGS} times; the reader got '{out[0]}' after {gone:.2f} s, back in {dt:.2f} s; " + echo(fd, 3000)
    os.close(fd)
    unplug(n, dev)


def pull_midway():
    """Pulled in the middle of a transfer in both directions."""
    n, dev, _ = plug("acm")
    fd = open_raw(dev)
    data, moved = random.randbytes(1 << 20), 0
    threading.Timer(0.5, hub, [f"unplug {n}"]).start()
    try:
        end = time.monotonic() + 30
        while time.monotonic() < end:
            r, w, _ = select.select([fd], [fd], [], 1)
            if w:
                os.write(fd, data[:4096])
            if r:
                b = os.read(fd, 4096)
                if not b:
                    raise OSError("end of file")
                moved += len(b)
        raise TimeoutError("it never noticed")
    except OSError as e:
        if isinstance(e, TimeoutError):
            raise
        yield f"after {moved} bytes: {e}"
    os.close(fd)
    wait_gone(dev)


def two_at_once():
    a, b = plug("ch340"), plug("acm")
    out = {}

    def one(name, dev):
        try:
            fd = open_raw(dev)
            out[name] = echo(fd, SIZE)
            os.close(fd)
        except Exception as e:
            out[name] = e
    ts = [threading.Thread(target=one, args=x) for x in (("ch340", a[1]), ("acm", b[1]))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    for name, r in out.items():
        if isinstance(r, Exception):
            raise r
    # One goes, the other stays.
    unplug(a[0], a[1])
    fd = open_raw(b[1])
    yield "; ".join(f"{k}: {v}" for k, v in out.items()) + "; the acm after the ch340 left: " + echo(fd, 3000)
    os.close(fd)
    unplug(b[0], b[1])


def server_restart():
    """The app is closed and opened again."""
    n, dev, _ = plug("ch340")
    hub("quit")
    wait_gone(dev)
    n, dev, dt = plug("ch340")
    fd = open_raw(dev)
    yield f"back {dt:.2f} s after the new server's plug; " + echo(fd, 3000)
    os.close(fd)
    unplug(n, dev)


def disk():
    """Long transfers and stalls, which serial adapters don't have."""
    n = hub("plug disk")
    dev = until("a disk", lambda: next((d for d in glob.glob("/dev/sd?") if "vhci_hcd" in os.path.realpath("/sys/block/" + d[5:])), None))
    until("its size", lambda: int(open(f"/sys/block/{dev[5:]}/size").read()) > 0)
    size = 16 << 20
    data = random.randbytes(size)
    buf = mmap.mmap(-1, 1 << 20)
    fd = os.open(dev, os.O_RDWR | os.O_DIRECT)
    t0 = time.monotonic()
    for at in range(0, size, 1 << 20):
        buf[:] = data[at:at + (1 << 20)]
        os.pwrite(fd, buf, at)
    t1 = time.monotonic()
    h = hashlib.sha256()
    for at in range(0, size, 1 << 20):
        os.preadv(fd, [buf], at)
        h.update(buf)
    t2 = time.monotonic()
    os.close(fd)
    if h.digest() != hashlib.sha256(data).digest():
        raise ValueError("what was read isn't what was written")
    unplug(n)
    until("the disk going away", lambda: not os.path.exists("/sys/block/" + dev[5:]))
    yield f"{dev}: 16 MiB written at {16 / (t1 - t0):.1f} and read at {16 / (t2 - t1):.1f} MiB/s, sha256 {h.hexdigest()[:16]}"


ALL = [drivers, modem_lines, cancels, replug, pull_midway, two_at_once, server_restart, disk]
QUICK = "quick" in sys.argv
SIZE, CANCELS, REPLUGS = (20_000, 12, 3) if QUICK else (400_000, 60, 10)
names = [a for a in sys.argv[3:] if a != "quick"]
for check in ALL:
    if names and check.__name__ not in names:
        continue
    try:
        for line in check():
            print(f"USB18 ok {check.__name__}: {line}", flush=True)
    except Exception as e:
        FAILED.append(check.__name__)
        print(f"USB18 FAIL {check.__name__}: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc(file=sys.stdout)
        try:
            hub("unplug 0")
        except Exception as e:
            print("USB18 the server:", e, flush=True)
        time.sleep(1)
log = subprocess.run(["dmesg"], capture_output=True, text=True).stdout
bad = [l for l in log.splitlines() if re.search(r"BUG|WARNING|Oops|Call trace|hung task|rcu.*stall|unexpected", l)]
print(f"USB18 {'FAIL' if bad else 'ok'} kernel log: {len(bad)} complaints", *bad[:20], sep="\n  " if bad else " ", flush=True)
print(f"USB18-END failed={len(FAILED) + bool(bad)}", flush=True)
