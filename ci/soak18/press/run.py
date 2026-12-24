#!/usr/bin/env python3
"""soak18 press: memory pressure with a moving balloon in a small guest; which setting loses pages?
usage: run.py --bin TAG=PATH.. -n N [--only A,B] [--secs S]"""
import argparse, json, os, random, re, subprocess, time
A, H = os.environ.get("ASSETS", "assets"), os.path.dirname(os.path.abspath(__file__))
FM = {"CRATE_JIT_FASTMEM": "1", "CRATE_JIT_FASTMEM_HOST_PAGE": "16384", "CRATE_JIT_FASTMEM_BITS": "33", "CRATE_JIT_FASTMEM_WINDOWS": "1"}
V = {"fm": (FM, "move", ""), "nofm": ({}, "move", ""), "fm-nomove": (FM, "still", ""), "fm-noballoon": (FM, "none", ""), "fm-nothp": (FM, "move", "never"),
     "fm4k": ({"CRATE_JIT_FASTMEM": "1"}, "move", ""), "nofm-nothp": ({}, "move", "never"), "slow": ({"CRATE_JIT_SLOW": "1"}, "move", "")}
ap = argparse.ArgumentParser()
ap.add_argument("--bin", action="append", required=True); ap.add_argument("-n", type=int, default=3); ap.add_argument("--only", default=",".join(V))
ap.add_argument("--secs", type=int, default=25); ap.add_argument("--mib", type=int, default=450); ap.add_argument("--procs", type=int, default=2); ap.add_argument("--memory", type=int, default=1536)
ap.add_argument("--kernel", default=f"{A}/fm16k2-vmlinuz"); ap.add_argument("--initrd", default=f"{A}/bench-initrd.cpio"); ap.add_argument("--run", default=""); ap.add_argument("--out", default="r-press.json"); ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
subprocess.run(f"rm -rf pov && mkdir pov && cp {H}/init pov/init && cp {H}/press.py pov/press.py && chmod +x pov/init && (cd pov && find . | cpio -o -H newc --quiet) > pov.cpio && cat {a.initrd} pov.cpio > press-initrd.cpio", shell=True, check=True)
rows = []
for i in range(a.n):
    for tag, path in (b.split("=", 1) for b in a.bin):
        for v in a.only.split(","):
            env, mode, thp = V[v]
            rnd = random.Random(a.seed * 1000 + i); t, st = 3, []
            while t < a.secs + 200:
                st += [f"{rnd.choice((250, 450, 650))}@{t}", f"0@{t + 3}"]; t += 3 + rnd.choice((1, 2, 4))
            argv = a.run.split() + [path, "--backend", "jit", "--kernel", a.kernel, "--initrd", "press-initrd.cpio", "--cpus", "4", "--memory", str(a.memory), "--cmdline",
                    f"console=ttyAMA0 rdinit=/init quiet init_on_alloc=0 kpti=0 procs={a.procs} mib={a.mib} secs={a.secs} thp={thp}"]
            argv += ["--balloon"] if mode == "still" else ["--balloon-target", ",".join(st)] if mode == "move" else []
            t0 = time.time()
            try:
                p = subprocess.run(argv, env=dict(os.environ, **env), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=a.secs * 6 + (900 if a.run else 60))
                rc, o = p.returncode, p.stdout.decode("utf-8", "replace")
            except subprocess.TimeoutExpired as e:
                rc, o = "timeout", (e.stdout or b"").decode("utf-8", "replace")
            res = re.findall(r"PRESS p(\d+) ok=(\d+) bad=(\d+)", o)
            r = dict(i=i, tag=tag, v=v, rc=rc, wall=round(time.time() - t0, 1), res=res, bad=sum(int(x[2]) for x in res), ok=sum(int(x[1]) for x in res), pages=[l for l in o.splitlines() if "BADPAGE" in l], end="PRESS-END" in o)
            rows.append(r)
            print(f"{i} {tag}/{v}: rc={rc} {r['wall']}s end={r['end']} ok={r['ok']} BAD={r['bad']}", flush=True)
            for l in r["pages"][:14] + [l for l in o.splitlines() if re.search(r"balloon_inflate|Oops|BUG|oom-kill|PRESS-START|Traceback|Error", l)][:6]: print("    ", l[:420], flush=True)
            if not r["end"]: print(o[-1500:], flush=True)
            json.dump(rows, open(a.out, "w"))
print("| variant | runs | runs with lost pages | pages checked | pages wrong |\n|---|---|---|---|---|")
for k in dict.fromkeys((r["tag"], r["v"]) for r in rows):
    x = [r for r in rows if (r["tag"], r["v"]) == k]
    print(f"| {k[0]}/{k[1]} | {len(x)} | {sum(r['bad'] > 0 for r in x)} | {sum(r['ok'] + r['bad'] for r in x)} | {sum(r['bad'] for r in x)} |")
