#!/usr/bin/env python3
"""wait16: paired native runs of the adaptive WFE wait (CRATE_JIT_WFE_ADAPTIVE=1) against its baseline.

usage: bench.py --bin TAG=PATH.. [--env TAG=VAR=VAL..] --initrd FILE -n N [--cpus 4] --wl LIST --out r.json [--stop N]
Every run is one fresh boot of the wait16 guest (bench/wait16/init.sh); the order of the tags rotates and
reverses from round to round. At each guest `MARK x begin/end` the host reads the process's utime+stime:
cores = CPU seconds per wall second of that phase. LAT lines are the guest probe's own (counter) latencies, us.
--stop N: N more boots per tag that are told to stop (Ctrl-A x) while three CPUs wait: ms until the process is gone.
"""
import argparse, json, os, re, statistics, subprocess, time

TCK = os.sysconf("SC_CLK_TCK")
A = os.environ.get("ASSETS", "assets")


def cpu_of(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    ns = 0
    for t in os.listdir(f"/proc/{pid}/task"):
        try:
            ns += int(open(f"/proc/{pid}/task/{t}/schedstat").read().split()[0])
        except (OSError, ValueError, IndexError):
            pass
    return (int(f[11]) + int(f[12])) / TCK, ns / 1e9


def argv(path, initrd, wl, cpus):
    return [path, "--backend", "jit", "--kernel", f"{A}/vmlinuz", "--initrd", initrd, "--cmdline",
            f"console=ttyAMA0 rdinit=/init quiet wl={wl}", "--cpus", str(cpus), "--memory", "1024"]


def run(path, initrd, wl, cpus, env):
    t0 = time.time()
    p = subprocess.Popen(argv(path, initrd, wl, cpus), env=dict(os.environ, CRATE_JIT_SINGLE_MAP="1", **env),
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=open("err.tmp", "w"))
    marks, out, boot = {}, [], None
    for raw in p.stdout:
        now = time.time()
        line = raw.decode("utf-8", "replace").rstrip()
        out.append(line)
        m = re.search(r"MARK (\S+) (begin|end)", line)
        if m:
            marks.setdefault(m[1], {})[m[2]] = (now, *cpu_of(p.pid))
        if "BENCH-START" in line:
            boot = (now - t0, cpu_of(p.pid)[1])
    rc = p.wait()
    text = "\n".join(out)
    r = {"rc": rc, "wall": time.time() - t0, "ok": rc == 0 and "BENCH-END" in text and "MIXFAIL" not in text}
    if boot:
        r["boot_wall"], r["boot_cpu"] = boot
    m = re.search(r"BENCH-START \S+ up=(\S+)", text)
    r["init_up"] = float(m[1]) if m else None
    r["phases"] = {k: {"wall": v["end"][0] - v["begin"][0], "cores": (v["end"][2] - v["begin"][2]) / (v["end"][0] - v["begin"][0])}
                   for k, v in marks.items() if len(v) == 2}
    r["lat"] = {m[1]: dict(zip(("n", "p50", "p95", "p99", "max", "mean"), map(float, m.groups()[1:]))) for m in
                re.finditer(r"LAT (\S+) n=(\d+) p50=(\S+) p95=(\S+) p99=(\S+) max=(\S+) mean=(\S+)", text)}
    r["hashes"] = dict(re.findall(r"BENCH (w_\S+) hash=(\S+)", text))
    err = open("err.tmp").read()
    r["waits"] = re.findall(r"crate: cpu\d+ wfe-waits .*", err)
    if not r["ok"]:
        r["tail"] = text[-1500:] + err[-1500:]
    return r


def stop(path, initrd, cpus, env):
    p = subprocess.Popen(argv(path, initrd, "bwait30", cpus), env=dict(os.environ, CRATE_JIT_SINGLE_MAP="1", **env),
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for raw in p.stdout:
        if b"MARK busywait30 begin" in raw:
            break
    time.sleep(3)
    t = time.monotonic()
    p.stdin.write(b"\x01x")
    p.stdin.flush()
    try:
        p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill()
        return None
    return (time.monotonic() - t) * 1000


def cell(xs, f="{:.2f}"):
    xs = [x for x in xs if x is not None]
    return f"{f.format(statistics.median(xs))} ({f.format(min(xs))}-{f.format(max(xs))})" if xs else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--initrd", required=True)
    ap.add_argument("-n", type=int, default=7)
    ap.add_argument("--cpus", type=int, default=4)
    ap.add_argument("--wl", required=True)
    ap.add_argument("--stop", type=int, default=0)
    ap.add_argument("--out", default="r-wait16.json")
    a = ap.parse_args()
    bins = dict(b.split("=", 1) for b in a.bin)
    envs = {t: {} for t in bins}
    for e in a.env:
        t, k, v = e.split("=", 2)
        envs[t][k] = v
    tags, rows, stops = list(bins), [], {t: [] for t in bins}
    for i in range(a.n):
        k = i // 2 % len(tags)
        order = tags[k:] + tags[:k]
        for t in order if i % 2 == 0 else order[::-1]:
            r = dict(run(bins[t], a.initrd, a.wl, a.cpus, envs[t]), tag=t, i=i)
            rows.append(r)
            print(f"{i} {t:6} ok={r['ok']} wall={r['wall']:.1f} " + " ".join(f"{n}={p['cores']:.2f}c" for n, p in r["phases"].items())
                  + " " + " ".join(f"{n}={l['p50']}/{l['p95']}/{l['p99']}" for n, l in r["lat"].items()), flush=True)
            if not r["ok"]:
                print(r["tail"], flush=True)
            json.dump({"rows": rows}, open(a.out, "w"))
    for i in range(a.stop):
        for t in tags if i % 2 == 0 else tags[::-1]:
            stops[t].append(stop(bins[t], a.initrd, a.cpus, envs[t]))
    json.dump({"rows": rows, "stops": stops}, open(a.out, "w"))
    good = {t: [r for r in rows if r["tag"] == t and r["ok"]] for t in tags}
    L = [f"### wait16 native, {a.cpus} vCPU, n={a.n}: median (min-max)", "", "| | " + " | ".join(tags) + " |", "|---" * (len(tags) + 1) + "|"]
    row = lambda name, get, f="{:.2f}": L.append(f"| {name} | " + " | ".join(cell([get(r) for r in good[t]], f) for t in tags) + " |")
    L.append("| runs ok | " + " | ".join(f"{len(good[t])}/{a.n}" for t in tags) + " |")
    row("guest uptime at /init, s", lambda r: r["init_up"])
    row("host CPU s to /init", lambda r: r.get("boot_cpu"))
    phases = list(rows[0]["phases"]) if rows else []
    for p in phases:
        row(f"{p} cores", lambda r: r["phases"].get(p, {}).get("cores"))
        if p.startswith("w_") or p == "mix":
            row(f"{p} wall ms", lambda r: r["phases"][p]["wall"] * 1000 if p in r["phases"] else None, "{:.0f}")
    for l in list(rows[0]["lat"]) if rows else []:
        for q in ("p50", "p95", "p99", "max"):
            row(f"{l} {q} us", lambda r: r["lat"].get(l, {}).get(q), "{:.1f}")
    if a.stop:
        L.append("| stop while waiting, ms | " + " | ".join(cell(stops[t], "{:.0f}") for t in tags) + " |")
    hs = {json.dumps(r["hashes"], sort_keys=True) for r in rows if r["ok"]}
    L.append(f"\noutput hashes: {len(hs)} distinct set(s)")
    for t in tags:
        for w in (good[t][-1]["waits"] if good[t] else []):
            L.append(f"    {t}: {w}")
    s = "\n".join(L) + "\n"
    print(s)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(s + "\n")


if __name__ == "__main__":
    main()
