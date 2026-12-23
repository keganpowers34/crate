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
`--env TAG=PCACHE_SEED=boot` seeds TAG~warm with that workload instead (e.g. only the boot cached).

Guest kernel cmdline variants: a tag `REF@NAME` runs REF's binary with the extra kernel arguments of
`--variant NAME=ARGS` (or the CMDLINE_VARIANTS env, `NAME=ARGS;NAME2=ARGS2`) appended to the cmdline, so
one binary is benchmarked under several cmdlines (e.g. `--bin k8=.. --bin k8@mitoff=.. --variant
mitoff=mitigations=off`). `--dump REGEX` (or DUMP env) prints the console lines of each tag's first run
that match REGEX (e.g. a variant with loglevel=7 and --dump 'KPTI|Spectre|mitigat')."""
import argparse, json, os, re, shutil, statistics, subprocess, tempfile, time

A = os.environ.get("ASSETS", "assets")


def perf_ok():
    if not shutil.which("perf"):
        return False
    r = subprocess.run(["perf", "stat", "-x,", "-e", "instructions:u", "true"], capture_output=True, text=True)
    return r.returncode == 0 and "not supported" not in r.stderr and "<not counted>" not in r.stderr


def run_one(binpath, initrd, wl, cpus, mem, env, use_perf, extra="", dump=None):
    cmdline = f"console=ttyAMA0 rdinit=/init quiet wl={wl}" + (f" {extra}" if extra else "")
    argv = [binpath, "--backend", "jit", "--kernel", f"{A}/vmlinuz", "--initrd", f"{A}/{initrd}",
            "--cmdline", cmdline, "--cpus", str(cpus), "--memory", str(mem)]
    pfile = "perf.tmp"
    if use_perf:
        argv = ["perf", "stat", "-x,", "-o", pfile, "-e", "instructions:u,cycles:u,task-clock"] + argv
    e = dict(os.environ, **env)
    t = time.time()
    p = subprocess.Popen(argv, env=e, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         start_new_session=True)
    try:
        so, se = p.communicate(timeout=float(os.environ.get("RUN_TIMEOUT", "600")))
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)  # perf and crate-run both
        so, se = p.communicate()
        out = (so or b"").decode("utf-8", "replace")
        if os.path.exists(pfile):
            os.unlink(pfile)
        return {"wall": round(time.time() - t, 3), "rc": None, "ok": False, "hashes": {}, "gsecs": {},
                "up_start": None, "cmdline": cmdline, "tail": "TIMEOUT " + out[-600:]}
    r = subprocess.CompletedProcess(argv, p.returncode, so, se)
    wall = time.time() - t
    out = r.stdout.decode("utf-8", "replace")
    res = {"wall": round(wall, 3), "rc": r.returncode, "cmdline": cmdline}
    if dump:
        for line in (out + "\n" + r.stderr.decode("utf-8", "replace")).splitlines():
            if re.search(dump, line, re.I):
                print(f"  console| {line.strip()}", flush=True)
    if use_perf and os.path.exists(pfile):
        for line in open(pfile):
            f = line.strip().split(",")
            if len(f) > 2 and f[0].replace(".", "").isdigit():
                ev = f[2].split(":")[0]
                res[{"instructions": "insns", "cycles": "cycles", "task-clock": "cpu_ms"}.get(ev, ev)] = float(f[0])
        os.unlink(pfile)
    benches = re.findall(r"BENCH (\S+) hash=(\S+) t0=(\S+) t1=(\S+)", out)
    end = re.search(r"BENCH-END up=(\S+)", out)
    start = re.search(r"BENCH-START wl=\S* up=(\S+)", out)
    res["up_start"] = float(start.group(1)) if start else None
    res["hashes"] = {b[0]: b[1] for b in benches}
    res["gsecs"] = {b[0]: round(float(b[3]) - float(b[2]), 3) for b in benches}
    res["uptime_end"] = float(end.group(1)) if end else None
    res["ok"] = r.returncode == 0 and end is not None
    if not res["ok"]:
        res["tail"] = out[-600:] + r.stderr.decode("utf-8", "replace")[-600:]
    return res


def med(xs):
    xs = [x for x in xs if x is not None]
    return (statistics.median(xs), min(xs), max(xs)) if xs else (None, None, None)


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
    ap.add_argument("--variant", action="append", default=[])
    ap.add_argument("--dump", default=os.environ.get("DUMP", ""))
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
    variants = {}
    for v in [x for x in os.environ.get("CMDLINE_VARIANTS", "").split(";") if x.strip()] + a.variant:
        name, args = v.strip().split("=", 1)
        variants[name] = args.strip()
    extras = {}
    for tag in bins:
        if "@" in tag.split("~")[0]:
            name = tag.split("~")[0].split("@", 1)[1]
            if name not in variants:
                raise SystemExit(f"no cmdline variant {name!r} for {tag} (have {sorted(variants)})")
            extras[tag] = variants[name]
    for t, x in extras.items():
        print(f"cmdline variant {t}: {x}", flush=True)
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
                        run_one(path, a.initrd, seed or wl, a.cpus, a.mem, env, False, extras.get(tag, ""))
                dump = a.dump if (a.dump and i == 0) else None
                if dump:
                    print(f"--- {tag} {wl} console matching {dump!r}", flush=True)
                r = run_one(path, a.initrd, wl, a.cpus, a.mem, env, use_perf, extras.get(tag, ""), dump)
                if work:
                    p = f"{work}/cache.bin"
                    r["cache_bytes"] = os.path.getsize(p) if os.path.exists(p) else 0
                    shutil.rmtree(work, ignore_errors=True)
                r.update(tag=tag, wl=wl, i=i, cpus=a.cpus, initrd=a.initrd)
                rows.append(r)
                print(json.dumps({k: r.get(k) for k in ("tag", "wl", "i", "ok", "wall", "insns", "cpu_ms", "gsecs")}), flush=True)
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
    s = "\n".join(lines) + "\n"
    print(s)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(s + "\n")


if __name__ == "__main__":
    main()
