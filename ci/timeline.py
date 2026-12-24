#!/usr/bin/env python3
"""timeline.py OUT T: matches the frames a `tl-node-frames-N` run printed (console output OUT) with what the engine
did then (CRATE_JIT_TIMELINE=T, files T.0 ..). For each frame: the time its thread's CPU spent per kind of work.
As a module: analyse(out_text, path) -> dict."""
import collections, glob, re, struct, sys
N = {1: "translate", 2: "fault", 3: "map", 4: "unmap", 5: "clear", 6: "wait", 7: "flushall", 8: "forget", 9: "promote", 10: "rest",
     11: "wake", 12: "space", 13: "thread", 14: "retire", 15: "remote", 16: "irq", 17: "sleep", 18: "reval", 19: "tlbi", 20: "reset", 21: "overflow", 22: "freq"}


def load(path):
    """(start us of the counter, dur us, kind, value) per cpu"""
    per = {}
    for f in sorted(glob.glob(path + ".[0-9]*")):
        evs = [e for e in struct.iter_unpack("<QQIHH", open(f, "rb").read())]
        per[int(f.rsplit(".", 1)[1])] = evs
    return per


def analyse(out, path):
    m = re.search(r"CLK (\d+) (\d+) (\d+)", out)
    ft = re.search(r"JT \S+ ft (.*)", out)
    if not m or not ft:
        return None
    mono, cnt, frq = map(int, m.groups())
    us = lambda c: (c - cnt) * 1e6 / frq + mono / 1e3
    frames = [tuple(map(float, x.split(","))) for x in ft.group(1).split()]
    g = re.search(r"JT \S+ gc (.*)", out)
    gcs = [tuple(map(float, x.split(","))) for x in g.group(1).split()] if g else []
    per = load(path)
    t0, t1 = frames[0][0], frames[-1][0] + frames[-1][1]
    # The main thread: the guest thread translating or running most in the frames.
    seg = collections.defaultdict(list)  # thread -> (start, end, cpu)
    evs = {}
    for cpu, E in per.items():
        L = [(us(s), d * 1e6 / frq, k, v) for s, v, d, k, _ in E]
        evs[cpu] = L
        cur = None
        for s, d, k, v in L:
            if k == 13:
                if cur:
                    seg[cur[0]].append((cur[1], s, cpu))
                cur = (v, s)
        if cur:
            seg[cur[0]].append((cur[1], us(E[-1][0]), cpu))
    inside = lambda a, b: max(0.0, min(b, t1) - max(a, t0))
    main = max((t for t in seg if t), key=lambda t: sum(inside(a, b) for a, b, _ in seg[t]))
    S = sorted(seg[main])
    import bisect
    starts = {c: [e[0] for e in L] for c, L in evs.items()}
    rows = []
    for i, (fs, fd) in enumerate(frames):
        fe = fs + fd
        r = collections.Counter()
        n = collections.Counter()
        cpus = []
        for a, b, c in S:
            if b <= fs or a >= fe:
                continue
            a, b = max(a, fs), min(b, fe)
            r["on"] += b - a
            if not cpus or cpus[-1] != c:
                cpus.append(c)
            L = evs[c]
            for j in range(bisect.bisect_left(starts[c], a - 20000), len(L)):
                s, d, k, v = L[j]
                if s >= b:
                    break
                if s < a:
                    if d == 0 or s + d <= a:
                        continue
                    d -= a - s
                nm = N.get(k, k)
                if k == 1:
                    nm = "tr_fm" if v >> 60 & 8 else "tr_soft" if v >> 60 & 3 == 0 else "tr_el1"
                r[nm] += min(d, b - s)
                n[nm] += 1
        # What the other CPUs did meanwhile, by count.
        rows.append(dict(i=i, start=fs, ms=fd / 1e3, t={k: round(v / 1e3, 3) for k, v in r.items()}, n=dict(n), cpus=cpus,
                         gc=round(sum(max(0, min(a + d, fe) - max(a, fs)) for a, d, *_ in gcs) / 1e3, 2)))
    glob_ = []
    for c, L in evs.items():
        for s, d, k, v in L:
            if k in (7, 8, 9, 10, 11, 20, 21) and t0 - 3e5 <= s <= t1:
                glob_.append((round((s - t0) / 1e3, 2), c, N[k], v))
    return dict(frames=rows, events=sorted(glob_), gcs=[((a - t0) / 1e3, d / 1e3, k) for a, d, k in gcs])


def report(a, top=12):
    F = a["frames"]
    keys = ["tr_soft", "tr_fm", "tr_el1", "fault", "map", "unmap", "tlbi", "wait", "remote", "sleep"]
    L = []
    med = sorted(F, key=lambda f: f["ms"])
    tot = lambda fs, k: sum(f["t"].get(k, 0) for f in fs) / max(1, len(fs))
    cnt = lambda fs, k: sum(f["n"].get(k, 0) for f in fs) / max(1, len(fs))
    for nm, fs in (("fast half", med[: len(med) // 2]), ("p50-p95", med[len(med) // 2: len(med) * 95 // 100]), ("slowest 5%", med[len(med) * 95 // 100:])):
        L.append(f"{nm:11} n={len(fs)} ms={sum(f['ms'] for f in fs) / len(fs):6.2f} on={tot(fs, 'on'):6.2f} gc={sum(f['gc'] for f in fs) / len(fs):5.2f} "
                 + " ".join(f"{k}={tot(fs, k):.2f}/{cnt(fs, k):.0f}" for k in keys)
                 + " | " + " ".join(f"{k}={cnt(fs, k):.2f}" for k in ("flushall", "forget", "promote", "rest", "wake", "reset", "retire")))
    L.append("slowest frames: ms, cpus, on-cpu ms, gc ms, ms/count per kind (map and unmap are inside fault, tlbi, remote)")
    for f in med[::-1][:top]:
        L.append(f"  #{f['i']:3} {f['ms']:7.2f} cpus={f['cpus'][:6]} on={f['t'].get('on', 0):.2f} gc={f['gc']} "
                 + " ".join(f"{k}={f['t'][k]:.2f}/{f['n'][k]}" for k in keys + ["flushall", "forget", "promote", "rest", "wake", "reset", "retire", "irq"] if k in f["n"]))
    L.append("engine events in the frames (ms, cpu, what, value): " + " ".join(f"{t:.0f}:{c}:{w}:{v}" for t, c, w, v in a["events"] if w != "overflow")[:3000])
    ov = collections.Counter(v for _, _, w, v in a["events"] if w == "overflow")
    L.append(f"queue overflows by CPU: {dict(ov)}")
    return "\n".join(L)


if __name__ == "__main__":
    a = analyse(open(sys.argv[1], errors="replace").read(), sys.argv[2])
    print(report(a))
