#!/usr/bin/env python3
"""Native arm64 crate benchmark (GitHub ARM runner). Same guest workloads as the rico qemu harness
(bench/crate_bench.py, bench/mp/mp_bench.py, bench/pcache), but crate-run runs natively and is measured
with `perf stat` (instructions:u, cycles:u, task-clock) when the runner exposes a PMU, wall time always.

Usage: native_bench.py --bin TAG=PATH [--bin ..] --initrd NAME --wl boot --wl gz1 --wl gz2 -n 5
       [--cpus 1] [--mem 1024] [--env TAG=VAR=VALUE] [--out results.json]
Runs are interleaved (round-robin over bins) so drift hits every binary alike; one at a time.

Persistent translation cache (kegan-pcache): `--env TAG=PCACHE_WARM=1` (a directive for this script,
not passed to crate-run) splits TAG into three columns: TAG (no cache path: off), TAG~first (a fresh,
empty cache file: the first run with the cache on) and TAG~warm (the cache file made by one untimed
seeding run of the same workload just before, as when the program ran in the previous session).
`--env TAG=PCACHE_SEED=boot` seeds TAG~warm with that workload instead (e.g. only the boot cached)."""
import argparse, hashlib, json, os, random, re, shutil, statistics, subprocess, tempfile, time

A = os.environ.get("ASSETS", "assets")
# L1I refills, front-end and back-end stall cycles, and mispredicted branches of an Arm PMUv3 core.
EVENTS = "instructions:u,cycles:u,task-clock,r1:u,r22:u,r23:u,r24:u"


def perf_ok():
    if not shutil.which("perf"):
        return False
    r = subprocess.run(["perf", "stat", "-x,", "-e", "instructions:u", "true"], capture_output=True, text=True)
    return r.returncode == 0 and "not supported" not in r.stderr and "<not counted>" not in r.stderr


def counters(pfile):
    res = {}
    if os.path.exists(pfile):
        for line in open(pfile):
            f = line.strip().split(",")
            if len(f) > 2 and f[0].replace(".", "").isdigit():
                ev = f[2].split(":")[0]
                res[{"instructions": "insns", "cycles": "cycles", "task-clock": "cpu_ms", "r1": "l1i_refill",
                     "r22": "br_mis", "r23": "stall_fe", "r24": "stall_be"}.get(ev, ev)] = float(f[0])
        subprocess.run(["sudo", "rm", "-f", pfile])
    return res


def run_one(binpath, initrd, wl, cpus, mem, env, use_perf):
    argv = [binpath, "--backend", "jit", "--kernel", os.environ.get("KERNEL") or f"{A}/vmlinuz", "--initrd", f"{A}/{initrd}",
            "--cmdline", f"console=ttyAMA0 rdinit=/init quiet wl={wl}", "--cpus", str(cpus), "--memory", str(mem)]
    pfile = "perf.tmp"
    if use_perf:
        argv = ["perf", "stat", "-x,", "-o", pfile, "-e", EVENTS] + argv
    e = dict(os.environ, **env)
    t = time.time()
    r = subprocess.run(argv, env=e, stdin=subprocess.DEVNULL, capture_output=True, timeout=1800)
    wall = time.time() - t
    out = r.stdout.decode("utf-8", "replace")
    err = r.stderr.decode("utf-8", "replace")
    res = {"wall": round(wall, 3), "rc": r.returncode}
    res.update(counters(pfile) if use_perf else {})
    benches = re.findall(r"BENCH (\S+) hash=(\S+) t0=(\S+) t1=(\S+)", out)
    end = re.search(r"BENCH-END up=(\S+)", out)
    start = re.search(r"BENCH-START wl=\S* up=(\S+)", out)
    res["up_start"] = float(start.group(1)) if start else None
    res["hashes"] = {b[0]: b[1] for b in benches}
    res["gsecs"] = {b[0]: round(float(b[3]) - float(b[2]), 3) for b in benches}
    res["uptime_end"] = float(end.group(1)) if end else None
    res["ok"] = r.returncode == 0 and end is not None
    # Fast memory has to serve the guest when it was asked for. The kernel's identity map always logs "stays idle"
    # once early in the boot; what counts is the last "guest kernel:" line, and pages mapped by faults.
    if env.get("CRATE_JIT_FASTMEM", "") == "1":
        kernels = re.findall(r"guest kernel: (.*)", err)
        mapped = sum(int(x) for x in re.findall(r"faults: (\d+) mapped", err))
        res["fm"] = f"{'serves' if kernels and 'serve it' in kernels[-1] else 'IDLE'}, {mapped} mapped"
        # boot and sha1 end before the 20 ms after which an address space is promoted: nothing to map there.
        need = 0 if wl in ("boot", "sha1") else 1
        res["ok"] = res["ok"] and res["fm"].startswith("serves") and mapped >= need
    if not res["ok"]:
        res["tail"] = out[-600:] + r.stderr.decode("utf-8", "replace")[-600:]
    return res


def run_native(root, wl, use_perf):
    """The workload's own script on the runner itself, in the initramfs's tree (chroot): what the guest's code costs
    with no translator."""
    script = "true" if wl == "boot" else f"sh /mp/{wl}.sh"
    argv = ["chroot", root, "/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "/bin/sh", "-c", script + "; :"]
    pfile = "perf.tmp"
    if use_perf:
        argv = ["perf", "stat", "-x,", "-o", pfile, "-e", EVENTS] + argv
    t = time.time()
    r = subprocess.run(["sudo"] + argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
    res = {"wall": round(time.time() - t, 3), "rc": r.returncode, "ok": r.returncode == 0}
    res.update(counters(pfile))
    h = hashlib.sha256(r.stdout).hexdigest()[:16]
    res.update(up_start=None, uptime_end=None, hashes={"sh": h} if wl != "boot" else {}, gsecs={"sh": res["wall"]})
    if not res["ok"]:
        res["tail"] = (r.stdout + r.stderr).decode("utf-8", "replace")[-600:]
    return res


def med(xs):
    xs = [x for x in xs if x is not None]
    return (statistics.median(xs), min(xs), max(xs)) if xs else (None, None, None)


def per_repeat(rows, tags):
    """Per repeat of each workload run at two sizes (gz1 and gz8: (gz8 - gz1) / 7): medians of each size subtracted,
    with a bootstrap 95% interval of the change in cycles against the first tag."""
    sizes = {}
    for r in rows:
        m = re.fullmatch(r"([a-z]+)(\d+)", r["wl"])
        if m:
            sizes.setdefault(m[1], set()).add(int(m[2]))
    out = []
    rnd = random.Random(1)
    for base, ks in sorted(sizes.items()):
        if len(ks) < 2:
            continue
        lo, hi = min(ks), max(ks)
        reps = (5 if hi == 2 else hi) - 1 if base == "sha" else hi - lo
        out += ["", f"#### {base} per repeat ({base}{hi} - {base}{lo}) / {reps}", "",
                "| tag | cycles M | change (95%) | insns M | IPC | cpu ms | guest s | L1I refill M | br-miss M | stall fe/be M |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        first = None
        for tag in tags:
            def vals(k, f):
                return [f(r) or 0 for r in rows if r["tag"] == tag and r["wl"] == f"{base}{k}" and r["ok"]]
            def per(f):
                a, b = vals(lo, f), vals(hi, f)
                return (statistics.median(b) - statistics.median(a)) / reps if a and b else 0
            def e(key, sc=1e6):
                return per(lambda r: r.get(key, 0) / sc)
            a, b = vals(lo, lambda r: r.get("cycles", 0)), vals(hi, lambda r: r.get("cycles", 0))
            if not a or not b:
                out.append(f"| {tag} | FAILED |")
                continue
            change = "base"
            if first is None:
                first = (a, b)
            else:
                d = []
                for _ in range(4000):
                    q = [statistics.median(rnd.choices(x, k=len(x))) for x in (*first, a, b)]
                    d.append(100 * ((q[3] - q[2]) / (q[1] - q[0]) - 1))
                d.sort()
                m0 = statistics.median(first[1]) - statistics.median(first[0])
                change = f"{100 * ((statistics.median(b) - statistics.median(a)) / m0 - 1):+.1f}% ({d[100]:+.1f}..{d[3899]:+.1f})"
            cy = e("cycles")
            out.append(f"| {tag} | {cy:.0f} | {change} | {e('insns'):.0f} | {e('insns') / cy if cy else 0:.2f} | {e('cpu_ms', 1):.1f} "
                       f"| {per(lambda r: sum(r['gsecs'].values())):.3f} | {e('l1i_refill'):.1f} | {e('br_mis'):.2f} | {e('stall_fe'):.0f}/{e('stall_be'):.0f} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", required=True)
    ap.add_argument("--initrd", default="bench-initrd.cpio")
    ap.add_argument("--wl", action="append", required=True)
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--cpus", type=int, default=1)
    ap.add_argument("--mem", type=int, default=1024)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--native", help="also run each workload natively, chrooted to this tree (tag `native`)")
    a = ap.parse_args()
    bins = dict(b.split("=", 1) for b in a.bin)
    envs = {t: {} for t in bins}
    for s in a.env:
        tag, kv = s.split("=", 1)
        k, v = kv.split("=", 1)
        envs.setdefault(tag, {})[k] = v
    # PCACHE_WARM: TAG -> TAG, TAG~first, TAG~warm (see the docstring).
    pmode = {}
    for tag in list(bins):
        if envs.get(tag, {}).pop("PCACHE_WARM", "0") not in ("0", ""):
            seed = envs[tag].pop("PCACHE_SEED", "")
            for v in ("first", "warm"):
                t = f"{tag}~{v}"
                bins[t] = bins[tag]
                envs[t] = dict(envs[tag])
                pmode[t] = (v, seed)
    if a.native:
        bins["native"] = a.native
    use_perf = perf_ok()
    print(f"perf counters: {'yes' if use_perf else 'NO (wall/cpu time only)'}", flush=True)
    rows = []
    for i in range(a.n):
        for wl in a.wl:
            for tag, path in bins.items():
                env = dict({"CRATE_JIT_SINGLE_MAP": "1"}, **envs.get(tag, {}))
                work = None
                if tag in pmode:
                    work = tempfile.mkdtemp()
                    env["CRATE_JIT_PCACHE_PATH"] = f"{work}/cache.bin"
                    v, seed = pmode[tag]
                    if v == "warm":
                        run_one(path, a.initrd, seed or wl, a.cpus, a.mem, env, False)
                if tag == "native":
                    r = run_native(a.native, wl, use_perf)
                else:
                    r = run_one(path, a.initrd, wl, a.cpus, a.mem, env, use_perf)
                if work:
                    p = f"{work}/cache.bin"
                    r["cache_bytes"] = os.path.getsize(p) if os.path.exists(p) else 0
                    shutil.rmtree(work, ignore_errors=True)
                r.update(tag=tag, wl=wl, i=i, cpus=a.cpus, initrd=a.initrd)
                rows.append(r)
                print(json.dumps({k: r.get(k) for k in ("tag", "wl", "i", "ok", "wall", "insns", "cycles", "cpu_ms", "gsecs", "fm")}), flush=True)
    json.dump({"perf": use_perf, "rows": rows}, open(a.out, "w"), indent=1)

    key = "insns" if use_perf else "wall"
    lines = [f"### {a.initrd}, {a.cpus} vCPU, n={a.n}, metric: {'instructions (G)' if use_perf else 'wall s'} "
             f"+ wall s + guest s", "", "| workload | " + " | ".join(bins) + " |", "|---|" + "---|" * len(bins)]
    for wl in a.wl:
        cells = []
        for tag in bins:
            rs = [r for r in rows if r["tag"] == tag and r["wl"] == wl]
            bad = sum(not r["ok"] for r in rs)
            m, lo, hi = med([r.get(key) for r in rs if r["ok"]])
            w = med([r["wall"] for r in rs if r["ok"]])[0]
            g = med([sum(r["gsecs"].values()) for r in rs if r["ok"] and r["gsecs"]])[0]
            u = med([r.get("up_start") for r in rs if r["ok"]])[0]
            hs = {json.dumps(r["hashes"], sort_keys=True) for r in rs if r["ok"]}
            if m is None:
                cells.append(f"FAILED {bad}/{len(rs)}")
                continue
            sc = 1e9 if use_perf else 1
            c = f"{m/sc:.3f} ({lo/sc:.3f}-{hi/sc:.3f}) wall {w:.2f}"
            if u:
                c += f" init@{u:.2f}"
            if g:
                c += f" guest {g:.2f}"
            if len(hs) > 1:
                c += f" HASHES {len(hs)}"
            if bad:
                c += f" fail {bad}"
            cells.append(c)
        lines.append(f"| {wl} | " + " | ".join(cells) + " |")
    lines += per_repeat(rows, list(bins))
    s = "\n".join(lines) + "\n"
    print(s)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(s + "\n")


if __name__ == "__main__":
    main()
