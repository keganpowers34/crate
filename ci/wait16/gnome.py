#!/usr/bin/env python3
"""wait16: an ordinary desktop load (Ubuntu 26.04 GNOME, ci/wait16/probe.sh) under crate-run, 4 vCPUs.

usage: gnome.py --bin TAG=PATH.. [--env TAG=VAR=VAL..] -n N --out r.json
How long the guest's WFE waits are in each phase (CRATE_JIT_STATS=1 + a SIGUSR1 at each phase mark makes the engine
print its counts), what share of the CPU time they are, how much of it an adaptive wait could ever save, and
paired phase times / CPU use of the tags. The first boot is a warm-up (first login's one-time work), not counted.
"""
import argparse, base64, bisect, gzip, json, os, re, signal, statistics, subprocess, threading, time

A = os.environ.get("ASSETS", "assets")
CMD = "console=ttyAMA0 root=/dev/vda rw quiet init_on_alloc=0 kpti=0 systemd.mask=serial-getty@ttyAMA0.service"
ENDS = ["<10", "<50", "<100", "<500", "<1000", "<5000", "more"]


def cpu(pid):
    ns = 0
    for t in os.listdir(f"/proc/{pid}/task"):
        try:
            ns += int(open(f"/proc/{pid}/task/{t}/schedstat").read().split()[0])
        except (OSError, ValueError, IndexError):
            pass
    return ns / 1e9


def parse(line):
    m = re.search(r"cpu(\d+) wfe-waits now_us=(\d+) exits=(\d+) parks=(\d+) .*? el0=(\S+) el1=(\S+) plain=(\S+) long=\[(.*?)\]", line)
    if not m:
        return None
    rows = [[tuple(map(int, c.split("/"))) for c in m[i].split(",")] for i in (5, 6, 7)]
    long = {p.split(":")[0]: tuple(map(int, p.split(":")[1].split("/"))) for p in m[8].split()}
    return int(m[1]), {"now": int(m[2]), "exits": int(m[3]), "parks": int(m[4]), "rows": rows, "long": long}


def boot(path, env, extra=""):
    argv = [path, "--backend", "jit", "--kernel", f"{A}/fm16k2-vmlinuz", "--initrd", f"{A}/ubuntu-lean-initrd.raw",
            "--cmdline", CMD + extra, "--cpus", "4", "--memory", "6144", "--balloon", "--disk", "disk.img",
            "--display", "2d", "--modes", "1368x1024,1280x800"]
    t0 = time.time()
    err = open("gerr.tmp", "w")
    p = subprocess.Popen(argv, env=dict(os.environ, CRATE_JIT_STATS="1", CRATE_JIT_FASTMEM="1", **env),
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
    dog = threading.Timer(600, p.kill)
    dog.start()
    out, marks = [], [("boot", "begin", t0, 0.0)]
    sent, seen, slow, done = [], [], [], threading.Event()  # sent: True = a mark's signal

    def watch():
        while not done.wait(1):
            name, what, t, _ = marks[-1]
            if what == "begin" and name != "boot" and time.time() - t > 25 and len(slow) < 8:
                slow.append(name)
                sent.append(False)
                p.send_signal(signal.SIGUSR1)
    threading.Thread(target=watch, daemon=True).start()
    for raw in p.stdout:
        now = time.time()
        line = raw.decode("utf-8", "replace").rstrip()
        out.append(line)
        m = re.search(r"MARK (\S+) (begin|end)", line)
        if m:
            marks.append((m[1], m[2], now, cpu(p.pid)))
            sent.append(True)
            p.send_signal(signal.SIGUSR1)
            seen = seen or open(f"/proc/{p.pid}/environ").read().split("\0")
    rc = p.wait()
    done.set()
    dog.cancel()
    text, etext = "\n".join(out), open("gerr.tmp").read()
    snaps = {c: [] for c in range(4)}
    for l in etext.splitlines():
        x = parse(l)
        if x:
            snaps[x[0]].append(x[1])
    if all(len(v) >= len(sent) for v in snaps.values()):
        snaps = {c: [v[i] for i, mark in enumerate(sent) if mark] + v[-1:] for c, v in snaps.items()}
    zero = {"now": 0, "exits": 0, "parks": 0, "rows": [[(0, 0)] * 7] * 3, "long": {}}
    n = len(marks) - 1
    r = {"rc": rc, "ok": rc == 0 and "WAIT16-END" in text and "TIMEOUT" not in text, "snaps": {c: len(s) for c, s in snaps.items()}, "marks": n, "phases": {},
         "adaptive": "CRATE_JIT_WFE_ADAPTIVE=1" in seen, "slow": slow, "dumps": [l for l in etext.splitlines() if "crate-dump" in l] if slow else []}
    m = re.search(r"WAIT16 desktop=([\d.]+)", text)
    r["desktop"] = float(m[1]) if m else None
    if all(len(s) >= n for s in snaps.values()):
        # the i-th signal's report of each CPU; marks[0] is the process start
        at = [[zero] * 4] + [[snaps[c][i] for c in range(4)] for i in range(n)]
        for i in range(1, len(marks)):
            name, what, t, c = marks[i]
            if what != "end":
                continue
            pn, pw, pt, pc = marks[i - 1]
            rows = [[[sum(at[i][k]["rows"][kind][b][z] - at[i - 1][k]["rows"][kind][b][z] for k in range(4)) for z in (0, 1)]
                     for b in range(7)] for kind in range(3)]
            r["phases"][name] = {"wall": t - pt, "cpu": c - pc, "waits": rows,
                                 "exits": sum(at[i][k]["exits"] - at[i - 1][k]["exits"] for k in range(4)),
                                 "parks": sum(at[i][k]["parks"] - at[i - 1][k]["parks"] for k in range(4))}
        r["long"] = [s[-1]["long"] for s in snaps.values()]
    m = re.search(r"KSYMS-BEGIN\s(.*?)KSYMS-END", text, re.S)
    if m:
        open("ksyms.txt.gz", "wb").write(base64.b64decode(re.sub(r"\s", "", m[1])))
    if not r["ok"] or not r["phases"]:
        r["tail"] = text[-2500:] + "\n--stderr--\n" + etext[-2500:]
    return r


def threads(path, env, k):
    """One boot that only repeats the threaded mmap load k times: seconds and CPU s of each, and what the engine says
    each CPU is doing (SIGUSR1) when one takes over 15 s."""
    argv = [path, "--backend", "jit", "--kernel", f"{A}/fm16k2-vmlinuz", "--initrd", f"{A}/ubuntu-lean-initrd.raw",
            "--cmdline", CMD + f" wait16threads={k}", "--cpus", "4", "--memory", "6144", "--balloon", "--disk", "disk.img",
            "--display", "2d", "--modes", "1368x1024,1280x800"]
    err = open("gerr.tmp", "w")
    p = subprocess.Popen(argv, env=dict(os.environ, CRATE_JIT_FASTMEM="1", **env), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
    seen = []
    dog = threading.Timer(1200, p.kill)
    dog.start()
    begun, done = {}, threading.Event()

    def watch():
        n = 0
        while not done.wait(1):
            b = begun
            if b and time.time() - max(b.values()) > 15 and n < 6:
                p.send_signal(signal.SIGUSR1)
                n += 1
    threading.Thread(target=watch, daemon=True).start()
    res, end = [], False
    for raw in p.stdout:
        line = raw.decode("utf-8", "replace")
        m = re.search(r"MARK threads(\d+) (begin|end)", line)
        if m and not seen:
            seen = open(f"/proc/{p.pid}/environ").read().split("\0")
        if m and m[2] == "begin":
            begun = {m[1]: time.time()}
            c0 = cpu(p.pid)
            t0 = time.time()
        elif m:
            res.append((round(time.time() - t0, 2), round(cpu(p.pid) - c0, 1)))
            begun = {}
        end |= "WAIT16-END" in line
    rc = p.wait()
    done.set()
    dog.cancel()
    dumps = [l for l in open("gerr.tmp").read().splitlines() if "crate-dump" in l or "last pc" in l]
    return {"rc": rc, "end": end, "runs": res, "adaptive": "CRATE_JIT_WFE_ADAPTIVE=1" in seen, "dumps": dumps}


def med(xs, f="{:.2f}"):
    xs = [x for x in xs if x is not None]
    return f"{f.format(statistics.median(xs))} ({f.format(min(xs))}-{f.format(max(xs))})" if xs else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0, help="only the threaded mmap load, this many times per boot")
    ap.add_argument("--out", default="r-gnome16.json")
    a = ap.parse_args()
    bins = dict(b.split("=", 1) for b in a.bin)
    envs = {t: {} for t in bins}
    for e in a.env:
        t, k, v = e.split("=", 2)
        envs[t][k] = v
    tags, rows = list(bins), []
    r = boot(bins[tags[0]], envs[tags[0]], " wait16syms")
    if a.threads:
        for i in range(a.n):
            for t in tags if i % 2 == 0 else tags[::-1]:
                x = dict(threads(bins[t], envs[t], a.threads), tag=t, i=i)
                rows.append(x)
                print(f"{i} {t:6} rc={x['rc']} end={x['end']} adaptive={x['adaptive']} wall/cpu s: {x['runs']}", flush=True)
                for l in x["dumps"]:
                    print("   ", l[:900], flush=True)
                json.dump(rows, open(a.out, "w"))
        L = [f"### threaded mmap load beside the GNOME desktop, {a.threads} per boot, {a.n} boots each", "", "| | runs | median s | min | max | over 10 s |", "|---|---|---|---|---|---|"]
        for t in tags:
            v = [w for x in rows if x["tag"] == t for w, _ in x["runs"]]
            L.append(f"| {t} | {len(v)} | {statistics.median(v)} | {min(v)} | {max(v)} | {sum(w > 10 for w in v)} |")
        s = "\n".join(L) + "\n"
        print(s)
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(s + "\n")
        return
    print("warm-up", {k: v for k, v in r.items() if k not in ("phases", "tail")}, r.get("tail", ""), flush=True)
    for i in range(a.n):
        for t in tags if i % 2 == 0 else tags[::-1]:
            r = dict(boot(bins[t], envs[t]), tag=t, i=i)
            rows.append(r)
            print(f"{i} {t:6} ok={r['ok']} adaptive={r['adaptive']} desktop={r['desktop']} snaps={r['snaps']}/{r['marks']} "
                  + " ".join(f"{k}:{p['wall']:.1f}s/{p['cpu']:.1f}cpu" for k, p in r["phases"].items()), r.get("tail", ""), flush=True)
            for l in r["dumps"]:
                print("   ", l[:1200], flush=True)
            json.dump(rows, open(a.out, "w"))
    good = {t: [r for r in rows if r["tag"] == t and r["ok"] and r["phases"]] for t in tags}
    L = [f"### GNOME desktop load, 4 vCPUs, n={a.n}", ""]
    base = good[tags[0]]
    if base:
        L += [f"#### WFE waits per phase, {tags[0]} (sums of all {len(base)} runs; EL1 waits on a location unless said)", "",
              "| phase | wall s | host CPU s | all waits s | % of CPU s | waits " + " | waits ".join(ENDS) + " | s in waits >=500 us | parkable s (past 500 us) | parkable % of CPU s | EL0 waits | no-reservation WFE s |",
              "|---" * 17 + "|"]
        tot = None
        for ph in list(base[0]["phases"]) + ["TOTAL"]:
            ps = [r["phases"][ph] for r in base if ph in r["phases"]] if ph != "TOTAL" else [p for r in base for p in r["phases"].values()]
            w, c = sum(p["wall"] for p in ps), sum(p["cpu"] for p in ps)
            row = lambda k: [[sum(p["waits"][k][b][z] for p in ps) for z in (0, 1)] for b in range(7)]
            e0, e1, plain = row(0), row(1), row(2)
            alls = sum(x[1] for x in e1 + e0 + plain) / 1e6
            longs = sum(x[1] for x in e1[4:] + e0[4:]) / 1e6
            park = longs - sum(x[0] for x in e1[4:] + e0[4:]) * 500e-6
            L.append(f"| {ph} | {w:.1f} | {c:.1f} | {alls:.3f} | {alls / c * 100:.3f}% | " + " | ".join(str(x[0]) for x in e1)
                     + f" | {longs:.4f} | {park:.4f} | {park / c * 100:.4f}% | {sum(x[0] for x in e0)} | {sum(x[1] for x in plain) / 1e6:.4f} |")
        syms = []
        if os.path.exists("ksyms.txt.gz"):
            syms = sorted((int(x.split()[0], 16), x.split()[1]) for x in gzip.open("ksyms.txt.gz", "rt") if len(x.split()) == 2)
        name = lambda pc: (lambda i: f"{syms[i][1]}+{pc - syms[i][0]:#x}" if i >= 0 else hex(pc))(bisect.bisect_right([s[0] for s in syms], pc) - 1)
        agg = {}
        for r in base:
            for d in r["long"]:
                for pc, (n, us) in d.items():
                    x = agg.setdefault(pc, [0, 0])
                    x[0] += n
                    x[1] += us
        L += ["", "Where the waits of 500 us or more are (whole runs, incl. power-off): "
              + "; ".join(f"{name(int(pc, 16))} {n}x {us / 1000:.1f} ms" for pc, (n, us) in sorted(agg.items(), key=lambda x: -x[1][1])[:12]), ""]
    L += ["#### Paired", "", "| | " + " | ".join(tags) + " |", "|---" * (len(tags) + 1) + "|", "| ok | " + " | ".join(f"{len(good[t])}/{a.n}" for t in tags) + " |",
          "| desktop at, guest s | " + " | ".join(med([r["desktop"] for r in good[t]]) for t in tags) + " |"]
    for ph in base[0]["phases"] if base else []:
        for k, u in (("wall", "wall s"), ("cpu", "host CPU s")):
            L.append(f"| {ph} {u} | " + " | ".join(med([r["phases"][ph][k] for r in good[t] if ph in r["phases"]]) for t in tags) + " |")
        L.append(f"| {ph} WFE exits / parks | " + " | ".join(med([r["phases"][ph]["exits"] for r in good[t] if ph in r["phases"]], "{:.0f}") + " / " + med([r["phases"][ph]["parks"] for r in good[t] if ph in r["phases"]], "{:.0f}") for t in tags) + " |")
    s = "\n".join(L) + "\n"
    print(s)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(s + "\n")


if __name__ == "__main__":
    main()
