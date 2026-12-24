#!/usr/bin/env python3
"""soak18, in the guest: loads whose results are known, so a wrong one shows.

usage: work.py MODE   (threads | check | flush DIR N | press MIB SECS)
Prints `CHECK name value` lines (compared across sessions and flavours by the host) and `BADRESULT ...` for anything
that is wrong by itself."""
import hashlib, json, mmap, multiprocessing as mp, os, queue, random, re, sqlite3, struct, sys, threading, time, zlib


def say(*a):
    print(*a, flush=True)


def threads():
    # the load that once took 63.7 s (wait16's `threads` phase, unchanged)
    q, r = queue.Queue(8), queue.Queue()

    def w():
        while (x := q.get()) is not None:
            m = mmap.mmap(-1, 1 << 20); m[:] = b"x" * (1 << 20); m.close(); r.put(x)
    ts = [threading.Thread(target=w) for _ in range(6)]
    [t.start() for t in ts]
    for i in range(3000): q.put(i)
    [q.put(None) for _ in ts]; [t.join() for t in ts]


def digest(seed, n=6):
    rnd = random.Random(seed)
    h = hashlib.sha256()
    for _ in range(n):
        b = rnd.randbytes(1 << 17)
        z = zlib.compress(b[:1 << 15] * 4, 6)
        assert zlib.decompress(z) == b[:1 << 15] * 4
        h.update(b); h.update(z)
        d = {str(rnd.random()): [rnd.randrange(1 << 60) for _ in range(6)] for _ in range(300)}
        h.update(json.dumps(json.loads(json.dumps(d, sort_keys=True)), sort_keys=True).encode())
        h.update(str(len(re.findall(rb"[a-f]\w+[0-9]", b))).encode())
        h.update(struct.pack("<d", sum(rnd.gauss(0, 1) ** 2 for _ in range(500))))
    return h.hexdigest()


def counter(sh, lock, n, k):
    m = memoryview(sh).cast("Q")
    for i in range(n):
        with lock:
            v = m[k]; m[k] = v + 1; m[k + 64] = m[k + 64] ^ (v * 0x9e3779b97f4a7c15 & (1 << 64) - 1)


def cow(rounds):
    bad = 0
    m = mmap.mmap(-1, 64 * 16384, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    for r in range(rounds):
        pat = bytes([r & 255]) * 16384
        for p in range(64): m[p * 16384:(p + 1) * 16384] = pat
        pid = os.fork()
        if pid == 0:
            ok = all(m[p * 16384:(p + 1) * 16384] == pat for p in range(64))
            time.sleep(0.0005)
            ok = ok and all(m[p * 16384 + 5] == r & 255 for p in range(64))
            os._exit(0 if ok else 1)
        new = bytes([r + 1 & 255]) * 16384
        for p in range(63, -1, -1): m[p * 16384:(p + 1) * 16384] = new
        bad += os.waitpid(pid, 0)[1] != 0
        bad += any(m[p * 16384:(p + 1) * 16384] != new for p in range(64))
    return bad


def check():
    want = digest(1)
    say("CHECK digest", want)
    out = [None] * 6

    def t(i): out[i] = digest(1, 6)
    ts = [threading.Thread(target=t, args=(i,)) for i in range(6)]
    [x.start() for x in ts]; [x.join() for x in ts]
    if any(o != want for o in out): say("BADRESULT threads digest", out)
    with mp.get_context("fork").Pool(4) as p:
        got = p.map(digest, [1, 2, 3, 4] * 2)
    if got[0] != want or got[:4] != got[4:]: say("BADRESULT process digest", got)
    say("CHECK digests", hashlib.sha256("".join(got[:4]).encode()).hexdigest())
    # one lock, four processes, the data next to nothing else
    sh, lock = mmap.mmap(-1, 16384), mp.get_context("fork").Lock()
    ps = [mp.get_context("fork").Process(target=counter, args=(sh, lock, 15000, 0)) for _ in range(4)]
    [p.start() for p in ps]; [p.join() for p in ps]
    m = memoryview(sh).cast("Q")
    x = 0
    for v in range(60000): x ^= v * 0x9e3779b97f4a7c15 & (1 << 64) - 1
    if m[0] != 60000 or m[64] != x: say("BADRESULT shared counter", m[0], hex(m[64]), hex(x))
    b = cow(120)
    if b: say("BADRESULT cow", b)
    # sqlite, WAL, four writers
    d = "/tmp/soak18.db"
    for s in ("", "-wal", "-shm"):
        if os.path.exists(d + s): os.unlink(d + s)
    c = sqlite3.connect(d); c.execute("pragma journal_mode=wal"); c.execute("create table t(a integer, b text)"); c.commit()

    def ins(k):
        c = sqlite3.connect(d, timeout=60)
        for i in range(10):
            with c: c.executemany("insert into t values(?,?)", [(k * 1000000 + i * 1000 + j, hashlib.md5(b"%d" % (k * i + j)).hexdigest()) for j in range(200)])
        c.close()
    ts = [threading.Thread(target=ins, args=(k,)) for k in range(4)]
    [x.start() for x in ts]; [x.join() for x in ts]
    ic = c.execute("pragma integrity_check").fetchall()
    h = hashlib.sha256(repr(c.execute("select a,b from t order by a,b").fetchall()).encode()).hexdigest()
    if ic != [("ok",)]: say("BADRESULT sqlite", ic[:3])
    say("CHECK sqlite", h)
    c.close()


def flush(d, n):
    """Files written, fsynced, renamed, their directory fsynced: `SYNC name sha` is printed only after that, so each
    must be on the disk whatever happens to the machine next. The two runs before this one's are deleted."""
    os.makedirs(d, exist_ok=True)
    run = "r%d" % time.time()
    old = sorted({f.split("-")[0] for f in os.listdir(d)})
    for f in os.listdir(d):
        if f.split("-")[0] in old[:-1]: os.unlink(f"{d}/{f}")
    dfd = os.open(d, os.O_RDONLY)
    lock = threading.Lock()
    con = os.open("/dev/ttyAMA0", os.O_WRONLY)

    def w(k):
        rnd = random.Random(f"{run}{k}")
        for i in range(n):
            b = rnd.randbytes(rnd.choice((700, 5000, 40000, 300000, 1100000)))
            t = f"{d}/{run}-{k}-{i}"
            fd = os.open(t + ".tmp", os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
            os.write(fd, b); os.fsync(fd); os.close(fd)
            os.rename(t + ".tmp", t); os.fsync(dfd)
            with lock: os.write(con, f"SYNC {run}-{k}-{i} {hashlib.sha256(b).hexdigest()[:24]}\n".encode())
    ts = [threading.Thread(target=w, args=(k,)) for k in range(3)]
    [x.start() for x in ts]; [x.join() for x in ts]


def press(mib, secs):
    """Memory pressure: takes and checks and frees blocks, up to `mib` at once."""
    rnd, held, end, bad = random.Random(7), [], time.time() + secs, 0
    while time.time() < end:
        n = rnd.randrange(4, 48)
        tag = rnd.randrange(256)
        m = mmap.mmap(-1, n << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        for o in range(0, n << 20, 16384): m[o:o + 16] = bytes([tag]) * 8 + struct.pack("<Q", o)
        held.append((m, n, tag))
        while sum(x[1] for x in held) > mib:
            m, n, tag = held.pop(rnd.randrange(len(held)))
            bad += sum(m[o:o + 16] != bytes([tag]) * 8 + struct.pack("<Q", o) for o in range(0, n << 20, 16384))
            m.close()
    if bad: say("BADRESULT press", bad)


a = sys.argv
{"threads": threads, "check": check}.get(a[1], lambda: flush(a[2], int(a[3])) if a[1] == "flush" else press(int(a[2]), int(a[3])))()
