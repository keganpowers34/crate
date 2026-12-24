#!/usr/bin/env python3
"""Guest-JIT benchmark (kegan-gjit17) on a native arm64 runner: boots gjit17-initrd.cpio with wl=ITEM per
workload and tag, reads the guest's own timings (JT lines: jitprobe ns/round, jsb.js ms) and crate's counters
(CRATE_JIT_STATS: Churn, sysreg exits, fastmem), and runs the same guest binaries natively in a chroot of the
same initrd (tag `native`).

  gjit_bench.py --bin TAG=PATH .. [--env TAG=VAR=VAL ..] --initrd F --root DIR --wl W .. -n N --cpus C --out F
A tag's env PCACHE=first|warm gives crate-run a persistent cache file (fresh, or seeded by one run)."""
import sys
import argparse, json, os, re, shutil, statistics, subprocess, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import timeline
A = os.environ.get("ASSETS", "assets")


def native(root, wl):
    k = wl.split("-")
    if k[0] == "jp":
        cmd = ["/usr/bin/jitprobe", k[1], k[2]]
    elif k[0] == "js":
        cmd = ["/usr/bin/" + k[1], "/jsb.js", k[2].replace("+", ","), str(int(k[3]) / 100)]
    elif k[0] in ("sg", "tl"):
        return None
    elif k[0] == "st":
        cmd = ["/usr/bin/jitstress"] + k[1:]
    else:
        return None
    r = subprocess.run(["sudo", "chroot", root, "/bin/env", "HOME=/root", "PATH=/usr/bin:/bin"] + cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    out = r.stdout.decode()
    import hashlib
    body = "".join(l + "\n" for l in (out + r.stderr.decode()).splitlines() if not l.startswith("T "))
    return {"ok": r.returncode == 0, "hash": {wl: hashlib.sha256(body.encode()).hexdigest()[:16]},
            "jt": [f"{wl} {l[2:]}" for l in out.splitlines() if l.startswith("T ")], "fail": re.findall(r"R.*FAIL.*", out),
            "tail": "" if r.returncode == 0 else (out + r.stderr.decode())[-800:]}


def fm_active(err):
    """The identity map's 48-bit TCR early in boot always logs 'stays idle' once: only the last line counts."""
    g = [l for l in err.splitlines() if "guest kernel:" in l]
    return bool(g) and "serve it" in g[-1] and "mapped=" in err


def crate(path, initrd, wl, cpus, mem, env):
    argv = [path, "--backend", "jit", "--kernel", f"{A}/vmlinuz", "--initrd", initrd, "--cmdline",
            f"console=ttyAMA0 rdinit=/init quiet wl={wl}", "--cpus", str(cpus), "--memory", str(mem)]
    e = dict(os.environ, CRATE_JIT_SINGLE_MAP="1", CRATE_JIT_FASTMEM="1", CRATE_JIT_FASTMEM_HOST_PAGE="16384", CRATE_JIT_STATS="1")
    e.update(env)
    p = tempfile.mktemp()
    tl = tempfile.mkdtemp() if wl.startswith("tl-") else None
    if tl:
        e["CRATE_JIT_TIMELINE"] = tl + "/t"
    t = time.time()
    P = subprocess.Popen(["perf", "stat", "-x,", "-o", p, "-e", "instructions:u,task-clock,task-clock:u"] + argv, env=e,
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        o, x = P.communicate(timeout=float(os.environ.get("RUN_TIMEOUT", "60")))
        rc = P.returncode
    except subprocess.TimeoutExpired:
        # A hang: where every CPU is (SIGUSR1 twice), then gone.
        kids = subprocess.run(["pgrep", "-P", str(P.pid)], capture_output=True, text=True).stdout.split()
        for sig in ("-USR1", "-USR1", "-KILL"):
            subprocess.run(["kill", sig] + kids)
            time.sleep(2)
        o, x = P.communicate()
        rc = None
    out, err = o.decode("utf-8", "replace"), x.decode("utf-8", "replace")
    res = {"wall": round(time.time() - t, 2), "rc": rc}
    if os.path.exists(p):
        for l in open(p):
            f = l.split(",")
            if len(f) > 2 and f[0].replace(".", "").isdigit():
                res[f[2]] = float(f[0])
        os.unlink(p)
    b = re.findall(r"BENCH (\S+) hash=(\S+) t0=(\S+) t1=(\S+)", out)
    res["hash"] = {x[0]: x[1] for x in b}
    res["gsec"] = {x[0]: round(float(x[3]) - float(x[2]), 3) for x in b}
    if tl:
        try:
            an = timeline.analyse(out, tl + "/t")
            res["tl"] = an
            res["tl_report"] = timeline.report(an) if an else "no frames"
        except Exception as x:
            res["tl_report"] = f"timeline: {x!r}"
        shutil.rmtree(tl, ignore_errors=True)
    res["jt"] = [l.strip() for l in re.findall(r"^JT (.*)$", out, re.M) if l.split()[1:2] not in (["ft"], ["gc"])]
    res["fail"] = re.findall(r"^R.*FAIL.*|^RC .*|^SEGV .*", out, re.M)
    ch, sysr, cn = {}, {}, {}
    for l in err.splitlines():
        m = re.search(r"Churn \{(.*?)\}", l)
        if m:
            for k, v in re.findall(r"(\w+): (\d+)", m.group(1)):
                ch[k] = ch.get(k, 0) + int(v)
        m = re.search(r"crate: cpu\d+ Counters \{(.*?)\} blocks=", l)
        if m:
            for k, v in re.findall(r"(\w+): (\d+)\b(?!\])", m.group(1)):
                cn[k] = cn.get(k, 0) + int(v)
        s = l.rsplit("sysregs: ", 1)
        if len(s) == 2:
            for k, v in re.findall(r"(\S+)=(\d+)", s[1]):
                sysr[k] = sysr.get(k, 0) + int(v)
    res.update(churn=ch, counters=cn, sysregs=dict(sorted(sysr.items(), key=lambda x: -x[1])[:10]),
               fm=[l[:700] for l in err.splitlines() if "CPU's totals" in l or "fault_ms" in l][:8], idle=not fm_active(err))
    res["ok"] = rc == 0 and "BENCH-END" in out and not res["fail"]
    res["check"] = [l for l in err.splitlines() if "fm-check" in l][:12]
    if rc is None:
        res["fail"].append("HANG")
        res["fail"] += [l for l in err.splitlines() if "crate-dump" in l]
    if not res["ok"]:
        res["tail"] = out[-300:]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--initrd", required=True)
    ap.add_argument("--root", default="")
    ap.add_argument("--wl", action="append", required=True)
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--cpus", type=int, default=4)
    ap.add_argument("--mem", type=int, default=1536)
    ap.add_argument("--out", default="r-gjit.json")
    a = ap.parse_args()
    bins = dict(b.split("=", 1) for b in a.bin)
    envs = {}
    for s in a.env:
        t, kv = s.split("=", 1)
        k, v = kv.split("=", 1)
        envs.setdefault(t, {})[k] = v
    rows = []
    for i in range(a.n):
        for wl in a.wl:
            r = native(a.root, wl) if a.root and wl != "boot" else None
            if r:
                r.update(tag="native", wl=wl, i=i)
                rows.append(r)
                print(json.dumps({k: r.get(k) for k in ("tag", "wl", "ok", "jt", "tail")}), flush=True)
            for tag, path in bins.items():
                env = dict(envs.get(tag, {}))
                pc = env.pop("PCACHE", "")
                work = tempfile.mkdtemp()
                if pc:
                    env["CRATE_JIT_PCACHE_PATH"] = f"{work}/c.bin"
                    if pc == "warm":
                        crate(path, a.initrd, wl, a.cpus, a.mem, env)
                r = crate(path, a.initrd, wl, a.cpus, a.mem, env)
                shutil.rmtree(work, ignore_errors=True)
                r.update(tag=tag, wl=wl, i=i)
                rows.append(r)
                print(json.dumps({k: r.get(k) for k in ("tag", "wl", "ok", "wall", "task-clock", "jt", "gsec", "tail") if r.get(k)}), flush=True)
                for l in r["fail"] + r["check"]:
                    print("  !", l.strip()[:900], flush=True)
                if r.get("tl_report"):
                    print(f"== timeline {tag} {wl} run {i}\n" + r["tl_report"], flush=True)
                if i == 0:
                    print("  churn", r["churn"], "sys", r["sysregs"], flush=True)
                    print("  counters", {k: v for k, v in r["counters"].items() if v}, flush=True)
                    for l in r["fm"][:8]:
                        print("  fm|", l, flush=True)
    json.dump(rows, open(a.out, "w"))
    tags = (["native"] if a.root else []) + list(bins)
    med = lambda x: statistics.median(x)
    L = [f"### gjit {a.cpus} vCPU n={a.n}: guest's own time, median (min-max); jitprobe ns/round, js ms", "",
         "| wl | metric | " + " | ".join(tags) + " |", "|---|---|" + "---|" * len(tags)]
    for wl in a.wl:
        R = {t: [r for r in rows if r["tag"] == t and r["wl"] == wl] for t in tags}
        keys = []
        for t in tags:
            for r in R[t]:
                for l in r["jt"]:
                    f = l.split()
                    if len(f) > 2 and re.fullmatch(r"[\d.]+", f[2]) and (f[0], f[1]) not in keys:
                        keys.append((f[0], f[1]))
        def cell(v, d=1):
            return f"{med(v):.{d}f} ({min(v):.{d}f}-{max(v):.{d}f})" if v else "-"
        for k in keys:
            vals = {t: [l.split() for r in R[t] for l in r["jt"] if tuple(l.split()[:2]) == k] for t in tags}
            L.append(f"| {k[0]} | {k[1]} | " + " | ".join(cell([float(f[2]) for f in vals[t] if re.fullmatch(r"[\d.]+", f[2])]) for t in tags) + " |")
            if k[1] == "frames":
                for j, nm in ((4, "p50"), (6, "p95"), (8, "p99"), (10, "max")):
                    L.append(f"| | {nm} | " + " | ".join(cell([float(f[j]) for f in vals[t]], 2) for t in tags) + " |")
            elif k[1].startswith("mt"):
                L.append("| | others calls/us | " + " | ".join(cell([float(f[3]) for f in vals[t]]) for t in tags) + " |")
        L.append(f"| {wl} | cpu ms | " + " | ".join(cell([r["task-clock"] for r in R[t] if "task-clock" in r], 0) for t in tags) + " |")
        L.append("| | guest s | " + " | ".join(cell([sum(r["gsec"].values()) for r in R[t] if r.get("gsec")], 2) for t in tags) + " |")
        L.append("| | churn med | " + " | ".join(" ".join(f"{k}={int(med([r['churn'].get(k, 0) for r in R[t]]))}" for k in (R[t][0].get("churn") or {})) if R[t] else "-" for t in tags) + " |")
        L.append("| | ok / hashes | " + " | ".join(f"{sum(r['ok'] for r in R[t])}/{len(R[t])} " + "/".join(sorted({json.dumps(sorted(r['hash'].values())) for r in R[t]})) + (" IDLE" if any(r.get("idle") for r in R[t]) else "") for t in tags) + " |")
    s = "\n".join(L) + "\n"
    print(s)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(s)


main()
