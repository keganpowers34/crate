#!/usr/bin/env python3
"""soak18: real Ubuntu GNOME sessions under crate-run, over and over, watched.

usage: soak.py --bin TAG=PATH.. [--env TAG=VAR=VAL..] --minutes M --seed S --mix NAME:WEIGHT,.. [--first NAMES] --out DIR

Each session is one boot of ci/soak18/probe.sh's phases in one flavour (FLAVOURS). A phase that runs past 3x its median is
reported while it runs: host CPU steal and the vCPU threads' run-queue waits (is it the host?), 60 SIGUSR1 state dumps of
every vCPU with guest backtraces resolved to kernel symbols, engine and host stacks (perf, gdb). After every session: exit
status, guest log warnings, results against the first session's, the disk (fsck, files the guest had fsynced)."""
import argparse, base64, collections, glob, gzip, json, os, random, re, shutil, signal, statistics, subprocess, threading, time

A = os.environ.get("ASSETS", "assets")
CMD = "console=ttyAMA0 root=/dev/vda rw quiet init_on_alloc=0 kpti=0 systemd.mask=serial-getty@ttyAMA0.service soak="
FULL = "idle5,apps,work,par,threads1,check,flush,threads2,busy,idle3"
SHORT = "apps,work,par,threads,flush,check"
# as the iPad runs it: 16 KiB host pages, one small window a CPU, one code region cut in five, the translation cache
IPAD = {"CRATE_JIT_FASTMEM_HOST_PAGE": "16384", "CRATE_JIT_FASTMEM_BITS": "33", "CRATE_JIT_FASTMEM_WINDOWS": "1"}
FLAVOURS = {
    "std": dict(ph=FULL, env={}),
    "ipad": dict(ph=FULL, env=IPAD, cache="ipad.pc", code=320),
    "region": dict(ph=SHORT, env=dict(IPAD, CRATE_JIT_SHARED_MB="5"), code=90),
    "balloon": dict(ph="apps,press900,work,par,press700,threads,flush,check", env=IPAD, mem=3072, balloon=True),
    "balnofm": dict(ph="apps,press900,work,press700,check", env={"CRATE_JIT_FASTMEM": "0"}, mem=3072, balloon=True),
    "balstill": dict(ph="apps,press900,work,press700,check", env=IPAD, mem=3072),
    "stop": dict(ph="apps,busy,busy2,busy3", env={}, stop=True),
    "pkill": dict(ph="apps,busy,work", env=dict(IPAD, CRATE_JIT_PCACHE_CHECKPOINT="4"), cache="pk.pc", code=320, pkill=True),
    # other work on the host taking CPUs from the vCPU threads during a phase (N busy processes)
    "hogs": dict(ph="apps,threads1,threads2,threads3,threads4,threads5,work1,work2,par1,par2,idle3", env={}, hogs={"threads2": 1, "threads3": 2, "threads4": 4, "work2": 4, "par2": 4}),
    "warm": dict(ph=SHORT, env=dict(IPAD, CRATE_JIT_PCACHE_VERIFY="1"), cache="pk.pc", code=320),
}
SEED_MEDIAN = {"boot": 20, "apps": 19, "work": 3.2, "par": 4.2, "threads": 4.5, "check": 12, "flush": 8, "busy": 16, "press": 28, "off": 6}
BAD = re.compile(r"rcu.*(stall|starved)|soft lockup|hard LOCKUP|BUG:|Oops|Call trace|blocked for more|EXT4-fs error|I/O error|Unable to handle|Kernel panic|bad page")
seen, syms, results, out = collections.defaultdict(list), [], {}, "."


def kind(name):
    return re.sub(r"\d+$", "", name)


def limit(tag, name):
    k = kind(name)
    if k == "idle":
        return 3 * (float(name[4:] or 5) + 1)
    v = seen[(tag, k)]
    return 3 * (statistics.median(v) if len(v) >= 4 else SEED_MEDIAN.get(k, 20)) + 4


def sh(cmd, t=120):
    try:
        p = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=t)
        return p.returncode, p.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as e:
        return 124, (e.stdout or b"").decode("utf-8", "replace") + "\n(timeout)"


def threads_of(pid):
    """tid -> (name, ran ns, waited for a CPU ns, times run)"""
    r = {}
    for t in glob.glob(f"/proc/{pid}/task/*"):
        try:
            a = [int(x) for x in open(t + "/schedstat").read().split()]
            r[t.rsplit("/", 1)[1]] = (open(t + "/comm").read().strip(), *a)
        except (OSError, ValueError):
            pass
    return r


def host(pid):
    c = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
    return {"t": time.time(), "steal": c[7] / 100, "busy": (c[0] + c[1] + c[2] + c[5] + c[6]) / 100, "th": threads_of(pid)}


def between(a, b):
    """What happened from one `host` to the next: CPU s used, s the vCPU threads waited for a CPU, steal s."""
    cpu = wait = vcpu = 0
    for t, (n, ran, waited, _) in b["th"].items():
        o = a["th"].get(t, (n, 0, 0, 0))
        cpu += ran - o[1]
        if n.startswith("crate-jit"):
            wait += waited - o[2]
            vcpu += ran - o[1]
    return {"wall": round(b["t"] - a["t"], 2), "cpu": round(cpu / 1e9, 2), "vcpu": round(vcpu / 1e9, 2), "wait": round(wait / 1e9, 3),
            "steal": round(b["steal"] - a["steal"], 2), "hostbusy": round(b["busy"] - a["busy"], 2)}


def name_of(pc):
    import bisect
    if not syms or pc < syms[0][0]:
        return hex(pc)
    i = bisect.bisect_right(syms, (pc, "~")) - 1
    return f"{syms[i][1]}+{pc - syms[i][0]:#x}" if pc - syms[i][0] < 0x20000 else hex(pc)


def stacks(lines):
    """The state dumps as counted guest stacks per CPU."""
    c = collections.defaultdict(collections.Counter)
    for l in lines:
        m = re.search(r"crate-dump cpu(\d+) pc=(\S+) el=(\d) .*? x30=(\S+) .*? wfi=(\d+) wfe=(\d+)", l)
        if m:
            bt = re.search(r"bt=(.*)", l)
            pcs = [int(m[2], 16), int(m[4], 16)] + [int(x, 16) for x in (bt[1].split() if bt else [])[:12]]
            c[int(m[1])][f"EL{m[3]} " + " < ".join(name_of(p).split("+")[0] if i > 1 else name_of(p) for i, p in enumerate(pcs))] += 1
    return "\n".join(f"cpu{k}: {n:3} {s}" for k in sorted(c) for s, n in c[k].most_common(14))


def report(p, errpath, what, k):
    """Everything about a run that is slow or stuck, while it still runs."""
    pid, d = p.pid, f"{out}/{what}-{k}"
    os.makedirs(d, exist_ok=True)
    h0, pos = host(pid), os.path.getsize(errpath)
    perf = subprocess.Popen(f"sudo perf record -q -g -F 499 -p {pid} -o {d}/perf.data -- sleep 3", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        if p.poll() is not None:
            break
        p.send_signal(signal.SIGUSR1)
        time.sleep(0.05)
    perf.wait()
    h1 = host(pid) if p.poll() is None else h0
    with open(errpath, errors="replace") as f:
        f.seek(pos)
        lines = f.read().splitlines()
    dumps = [l for l in lines if "crate-dump" in l]
    st = stacks(dumps)
    open(f"{d}/dumps.txt", "w").write("\n".join(lines))
    s = f"host over the dump: {between(h0, h1)}\nthreads: " + "; ".join(
        f"{n} ran {(r - h0['th'].get(t, (n, 0, 0, 0))[1]) / 1e9:.2f}s waited {(w - h0['th'].get(t, (n, 0, 0, 0))[2]) / 1e9:.3f}s" for t, (n, r, w, _) in h1["th"].items())
    s += f"\n{len(dumps)} state dumps, guest stacks:\n{st}\n"
    s += sh(f"sudo perf report -i {d}/perf.data --no-children -g none --sort comm,dso,symbol 2>/dev/null | grep -v '^#' | grep -v '^$' | head -40")[1]
    s += sh(f"sudo timeout 40 gdb -p {pid} -batch -ex 'set pagination off' -ex 'thread apply all bt 14' 2>/dev/null | grep -E '^(Thread|#)' | cut -c1-200", 60)[1]
    open(f"{d}/report.txt", "w").write(s)
    sh(f"sudo rm -f {d}/perf.data")
    print(f"=== {what} report {k}\n{s[:9000]}\n===", flush=True)


def blobs(text):
    r = {}
    for m in re.finditer(r"BLOB-BEGIN (\S+)\s(.*?)(?:BLOB-END|MARK \S+ (?:begin|end))", text, re.S):
        try:
            r[m[1]] = gzip.decompress(base64.b64decode(re.sub(r"[^A-Za-z0-9+/=]", "", m[2]))).decode("utf-8", "replace")
        except Exception as e:
            r[m[1]] = f"(unreadable: {e})\n" + m[2][:200]
    return r


def fsck(img, killed, syncs):
    """The disk after a session: a clean stop must leave it clean; after a kill a copy is repaired from its journal only.
    Every file the guest had fsynced must be there."""
    r = {}
    if not killed:
        rc, o = sh(f"e2fsck -fn {img}", 300)
        r["fsck"] = rc
        if rc or "WARNING" in o:
            r["fsck_out"] = o[-3000:]
    sh(f"cp --sparse=always {img} copy.img", 300)
    if killed:
        rc, o = sh("e2fsck -fy copy.img", 300)
        rc2, o2 = sh("e2fsck -fn copy.img", 300)
        # the journal and orphans are what a kill leaves; anything else is not
        odd = [l for l in o.splitlines() if l.strip() and not re.search(
            r"recovering journal|^e2fsck |^Pass |Clearing orphaned inode|Truncating orphaned|orphan(ed)? (inode|file)|files \(|FILE SYSTEM WAS MODIFIED|"
            r"Free (blocks|inodes) count wrong|Fix\? yes|orphan_present is set|Clear\? yes|^\s*$|has been mounted|Setting free|Superblock last", l)]
        r["fsck"], r["fsck_after"] = rc, rc2
        if odd or rc2:
            r["fsck_out"] = o[-3000:] + o2[-1500:]
            r["fsck_odd"] = odd[:20]
    if syncs:
        sh("sudo mkdir -p /mnt/v; sudo mount -o loop,ro copy.img /mnt/v")
        rc, o = sh("cd /mnt/v/var/soak18 && sudo sha256sum *", 200)
        sh("sudo umount /mnt/v")
        have = {l.split()[1]: l.split()[0][:24] for l in o.splitlines() if len(l.split()) == 2 and len(l.split()[0]) == 64}
        bad = [n for n, h in syncs.items() if have.get(n) != h]
        r["synced"], r["sync_bad"] = len(syncs), len(bad)
        if bad:
            r["sync_which"] = [(n, syncs[n], have.get(n)) for n in bad[:10]]
    os.path.exists("copy.img") and os.unlink("copy.img")
    return r


def session(i, tag, path, env, fl, rnd, extra=""):
    f = FLAVOURS[fl]
    e = {**os.environ, "CRATE_JIT_FASTMEM": "1", "CRATE_JIT_STATS": "1", **f["env"], **env}
    argv = [path, "--backend", "jit", "--kernel", f"{A}/fm16k2-vmlinuz", "--initrd", f"{A}/ubuntu-lean-initrd.raw", "--cmdline", CMD + f["ph"] + extra,
            "--cpus", "4", "--memory", str(f.get("mem", 6144)), "--balloon", "--disk", "disk.img", "--display", "2d", "--modes", "1368x1024,1280x800"]
    if f.get("cache"):
        argv += ["--jit-cache", f["cache"]]
    if f.get("code") and tag != "ctl":
        argv += ["--code-mib", str(f["code"])]
    if f.get("balloon"):
        t, steps = 22, []
        while t < 260:
            steps += [f"{rnd.choice((500, 900, 1300))}@{t}", f"0@{t + 6}"]
            t += 6 + rnd.choice((3, 5, 9))
        argv += ["--balloon-target", ",".join(steps), "--balloon-stats", "10"]
    errpath = "gerr.tmp"
    err = open(errpath, "w")
    p = subprocess.Popen(argv, env=e, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
    h = host(p.pid)
    now = {"name": "boot", "h": h, "dumps": 0}
    rec = {"i": i, "tag": tag, "fl": fl, "phases": {}, "slow": [], "killed": None}
    text, syncs, checks, bad, done, lock = [], {}, {}, [], threading.Event(), threading.Lock()
    stop_at = rnd.uniform(1, 45) if f.get("stop") else None

    def watch():
        k, tmp, gens = 0, (f.get("cache") or "x") + ".tmp", 0
        while not done.wait(0.25 if not f.get("pkill") else 0.002):
            if p.poll() is not None:
                return
            name, h0 = now["name"], now["h"]
            t = time.time() - h0["t"]
            lim = limit(tag + fl, name)
            if f.get("pkill") and not rec["killed"] and name != "boot":
                # in the middle of a checkpoint, with (mostly) an older one published
                try:
                    if os.path.getsize(tmp) > 1 << 20:
                        gens += 1
                        if gens > 1 or rnd.random() < 0.3 or time.time() - h["t"] > 60:
                            rec["killed"] = f"SIGKILL in {name} with {tmp} at {os.path.getsize(tmp)} of {os.path.getsize(f['cache']) if os.path.exists(f['cache']) else 0}"
                            p.kill()
                            return
                        time.sleep(3)
                except OSError:
                    pass
            if stop_at and name.startswith("busy") and time.time() - now.get("busy0", h0["t"]) > stop_at and not rec["killed"]:
                t0 = time.time()
                rec["killed"] = f"stopped in {name} after {stop_at:.1f}s"
                p.stdin.write(b"\x01x"); p.stdin.flush()
                while p.poll() is None and time.time() - t0 < 20:
                    time.sleep(0.01)
                rec["stop_ms"] = round((time.time() - t0) * 1000)
                if p.poll() is None:
                    report(p, errpath, f"stophang-s{i}-{fl}", 1)
                    p.kill()
                return
            if t > lim * (1, 2, 4, 1e9)[now["dumps"]]:
                now["dumps"] += 1
                rec["slow"].append([name, round(t, 1), round(lim, 1), between(h0, host(p.pid))])
                print(f"!!! session {i} {tag}/{fl}: {name} at {t:.1f}s, limit {lim:.1f}s: {rec['slow'][-1][3]}", flush=True)
                report(p, errpath, f"slow-s{i}-{fl}-{name}", now["dumps"])
            if t > lim * 8 or time.time() - h["t"] > 900:
                rec["killed"] = f"HUNG in {name} for {t:.0f}s"
                p.kill()
                return
    w = threading.Thread(target=watch, daemon=True)
    w.start()
    inblob, hogs = False, []
    for raw in p.stdout:
        line = raw.decode("utf-8", "replace").rstrip()
        text.append(line)
        # (a dump cut short by its phase's end has no BLOB-END: the next MARK ends it)
        inblob = (inblob or "BLOB-BEGIN" in line) and "BLOB-END" not in line and not re.search(r"MARK \S+ (begin|end)", line)
        if inblob:
            continue
        if m := re.search(r"MARK (\S+) (begin|end)", line):
            if p.poll() is None:
                n = host(p.pid)
                if m[2] == "end":
                    d = between(now["h"], n)
                    rec["phases"][m[1]] = d
                    seen[(tag + fl, kind(m[1]))].append(d["wall"])
                now.update(name=m[1] if m[2] == "begin" else "after-" + m[1], h=n, dumps=0)
                if f.get("hogs"):
                    for x in hogs:
                        x.kill(); x.wait()
                    hogs = [subprocess.Popen(["sh", "-c", "while :; do :; done"]) for _ in range(f["hogs"].get(m[1], 0) if m[2] == "begin" else 0)]
                    if m[2] == "begin" and m[1].startswith("threads"):
                        pr = f"{out}/perf-s{i}-{tag}-{m[1]}"
                        subprocess.Popen(f"sleep 0.7; sudo perf record -q -F 499 -p {p.pid} -o {pr}.data -- sleep 2 >/dev/null 2>&1; sudo perf report -i {pr}.data --no-children --sort comm,dso,symbol 2>/dev/null | grep -v '^#' | grep -v '^$' | head -40 > {pr}.txt; sudo rm -f {pr}.data", shell=True)
                if m[1] == "busy" and m[2] == "begin":
                    now["busy0"] = n["t"]
                p.send_signal(signal.SIGUSR1)
        elif m := re.search(r"SYNC (\S+) ([0-9a-f]{24})", line):
            syncs[m[1]] = m[2]
        elif m := re.search(r"CHECK (\S+) ([0-9a-f]{64})", line):
            checks[m[1]] = m[2]
        elif "BADRESULT" in line or "BADPAGE" in line or "SOAK-TIMEOUT" in line or (BAD.search(line) and "LOGCHECK" not in line):
            bad.append(line[:400])
        elif m := re.search(r"SOAK desktop=([\d.]+)", line):
            rec["desktop"] = float(m[1])
        elif "SOAK-END" in line and p.poll() is None:
            now.update(name="off", h=host(p.pid), dumps=0)
        elif m := re.search(r"LOGCHECK (.*)", line):
            rec["log"] = m[1]
    rc = p.wait()
    for x in hogs:
        x.kill(); x.wait()
    if now["name"] == "off":
        rec["phases"]["off"] = {"wall": round(time.time() - now["h"]["t"], 2)}
    done.set()
    w.join(60)
    err.close()
    text, etext = "\n".join(text), open(errpath, errors="replace").read()
    b = blobs(text)
    if "ksyms" in b:
        syms[:] = sorted((int(x.split()[0], 16), x.split()[1]) for x in b.pop("ksyms").splitlines() if len(x.split()) == 2)
    rec["wall"], rec["rc"], rec["checks"], rec["uptime"] = round(time.time() - h["t"], 1), rc, checks, None
    planned = f.get("stop") or f.get("pkill")
    if m := re.search(r"SOAK-END up=(\S+)", text):
        rec["uptime"] = float(m[1])
    want_rc = {"stop": 130, "pkill": -9}.get(fl if rec["killed"] else "", 0)
    if rc != want_rc:
        bad.append(f"exit status {rc}, expected {want_rc}")
    if not rec["killed"] and "SOAK-END" not in text:
        bad.append("ended before SOAK-END")
    if rec["killed"] and "HUNG" in rec["killed"]:
        bad.append(rec["killed"])
    if rec.get("stop_ms", 0) > 3000:
        bad.append(f"stop took {rec['stop_ms']} ms")
    for k, v in checks.items():
        if results.setdefault(k, v) != v:
            bad.append(f"RESULT {k} {v} differs from the first session's {results[k]}")
    bad += [l[:400] for l in etext.splitlines() if re.search(r"panicked|crate-run: (error|warn)|stopped:|SIGSEGV|differs", l) and "crate-dump" not in l][:12]
    rec["fm"] = [l[-700:] for l in etext.splitlines() if "fastmem: a CPU's" in l][:8]
    rec["stats"] = [l[:1500] for l in etext.splitlines() if l.startswith("crate: cpu") and "last pc" not in l]
    rec["cache"] = [l[:300] for l in etext.splitlines() if "pcache" in l or "checkpoint" in l][-6:]
    # (work.py's flush deletes the runs before the last one when it starts, so only the last two runs' files must be there)
    keep = sorted({k.split("-")[0] for k in syncs})[-2:]
    syncs = {k: v for k, v in syncs.items() if k.split("-")[0] in keep}
    rec["disk"] = fsck("disk.img", bool(rec["killed"]), syncs) if (rec["killed"] or i % 4 == 0 or bad) else {}
    d = rec["disk"]
    if d.get("sync_bad") or d.get("fsck_odd") or d.get("fsck_after") or (not rec["killed"] and d.get("fsck")):
        bad.append(f"DISK {json.dumps(d)[:1500]}")
    log = rec.get("log", "")
    if log and not re.search(r"dmesg=0 journal=0", log):
        rec["logs"] = {k: v[-6000:] for k, v in b.items()}
    rec["bad"] = bad
    if bad or rec["slow"] or rec.get("logs"):
        n = f"{out}/s{i}-{tag}-{fl}"
        gzip.open(n + ".console.gz", "wt").write(text)
        gzip.open(n + ".stderr.gz", "wt").write(etext[-6_000_000:])
        for k, v in b.items():
            open(f"{n}.{k}.txt", "w").write(v)
    return rec


def main():
    global out
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mix", default="ipad:6,std:5,region:2,balloon:2,stop:2,pkill:2")
    ap.add_argument("--first", default="")
    ap.add_argument("--out", default="soak-out")
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    bins = dict(b.split("=", 1) for b in a.bin)
    envs = {t: {} for t in bins}
    for e in a.env:
        t, k, v = e.split("=", 2)
        envs[t][k] = v
    rnd, end = random.Random(a.seed), time.time() + a.minutes * 60
    names, weights = zip(*((n, int(w)) for n, w in (x.split(":") for x in a.mix.split(","))))
    queue, rows, tags = [x for x in a.first.split(",") if x], [], list(bins)
    r = session(0, tags[0], bins[tags[0]], envs[tags[0]], "std", rnd, ",syms")  # first login's one-time work; not counted
    print("warm-up", json.dumps({k: v for k, v in r.items() if k not in ("stats", "fm")}), len(syms), "symbols", flush=True)
    results.pop("x", None)
    seen.clear()
    i = 0
    while time.time() < end:
        i += 1
        fl = queue.pop(0) if queue else rnd.choices(names, weights)[0]
        if fl == "pkill":
            for x in glob.glob("pk.pc*"):
                os.unlink(x)
            queue.insert(0, "warm")
        t = tags[(i - 1) % len(tags)]
        r = session(i, t, bins[t], envs[t], fl, rnd)
        rows.append(r)
        ph = " ".join(f"{k}:{v['wall']}" + (f"/{v['cpu']}c/w{v['wait']}/st{v['steal']}" if "cpu" in v else "") for k, v in r["phases"].items())
        print(f"{'BAD ' if r['bad'] else 'ok  '}{i} {t}/{fl} rc={r['rc']} {r['wall']}s desktop={r.get('desktop')} {r['killed'] or ''} {r.get('log', '')} disk={json.dumps(r['disk'])[:200]} | {ph}", flush=True)
        for b in r["bad"]:
            print("    BAD:", b, flush=True)
        for k, v in r.get("logs", {}).items():
            print(f"    {k}:", v[-2500:], flush=True)
        if r["cache"] and fl in ("pkill", "warm"):
            print("    cache:", " | ".join(r["cache"]), flush=True)
        json.dump(rows, open(f"{out}/r-soak18-{a.seed}.json", "w"))
    L = [f"### soak18 shard {a.seed}: {len(rows)} sessions, {sum(r['wall'] for r in rows) / 3600:.2f} h", "", "| tag/flavour | sessions | h | bad | slow phases | log warnings | " + " | ".join(k + " s med (max)" for k in ("boot", "apps", "work", "par", "threads", "check", "flush", "busy")) + " |", "|---" * 14 + "|"]
    for key in sorted({(r["tag"], r["fl"]) for r in rows}):
        v = [r for r in rows if (r["tag"], r["fl"]) == key]
        cell = lambda k: (lambda x: f"{statistics.median(x):.1f} ({max(x):.1f})" if x else "-")([p["wall"] for r in v for n, p in r["phases"].items() if kind(n) == k])
        L.append(f"| {key[0]}/{key[1]} | {len(v)} | {sum(r['wall'] for r in v) / 3600:.2f} | {sum(bool(r['bad']) for r in v)} | {sum(len(r['slow']) for r in v)} | {sum('logs' in r for r in v)} | "
                 + " | ".join(cell(k) for k in ("boot", "apps", "work", "par", "threads", "check", "flush", "busy")) + " |")
    s = "\n".join(L) + "\n"
    print(s)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(s + "\n")


if __name__ == "__main__":
    main()
