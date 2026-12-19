#!/usr/bin/env python3
"""Timed Ubuntu GNOME boots under crate-run, variants interleaved. Usage: boots.py BIN N [VARIANT ...]"""
import json, os, re, statistics, subprocess, sys, time

W = "w"
BIN, N = sys.argv[1], int(sys.argv[2])
BASE = "console=ttyAMA0 root=/dev/vda rw quiet init_on_alloc=0 kpti=0"
CLIP = " crate.clipboard=1 systemd.mask=serial-getty@hvc0.service"
VARIANTS = {
    "stock":   dict(initrd="initrd.img"),
    "k12clip": dict(initrd="initrd.img", prefix="clip-k12.cpio", clip=True),
    "b13clip": dict(initrd="initrd.img", prefix="clip-b13.cpio", clip=True),
    "lean":    dict(initrd="initrd-lean.img"),
    "leanraw": dict(initrd="initrd-leanraw.img"),
    "b13lean": dict(initrd="initrd-leanraw.img", prefix="clip-b13.cpio", clip=True),
}
names = sys.argv[3:] or list(VARIANTS)


def boot(name):
    v = VARIANTS[name]
    argv = [BIN, "--backend", "jit", "--kernel", f"{W}/vmlinuz", "--initrd", f"{W}/{v['initrd']}",
            "--disk", f"{W}/disk.img", "--cpus", "4", "--memory", "6144", "--display", "2d",
            "--cmdline", BASE + (CLIP if v.get("clip") else "")]
    if v.get("prefix"):
        argv[5:5] = ["--initrd-prefix", f"ci/boot13/{v['prefix']}"]
    if v.get("clip"):
        argv += ["--virtio-console", "/tmp/boot13-hvc.sock"]
    t = time.time()
    err = ""
    try:
        r = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=420)
        out = r.stdout.decode("utf-8", "replace")
        err = r.stderr.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", "replace") + "\nTIMEOUT"
    wall = time.time() - t
    lines = [l for l in out.splitlines() if "BOOT13" in l]
    res = {"variant": name, "wall": round(wall, 2), "ok": "BOOT13 END" in out}
    m = re.search(r"in ([\d.]+)(m?s) \(kernel\) \+ ([\dmin. ]+?s) \(userspace\)", out)
    def secs(s):
        s = s.strip(); tot = 0.0
        for val, unit in re.findall(r"([\d.]+)(min|ms|s)", s):
            tot += float(val) * {"min": 60, "s": 1, "ms": 0.001}[unit]
        return tot
    if m:
        res["kernel"] = secs(m.group(1) + m.group(2)); res["user"] = secs(m.group(3))
    d = re.search(r"BOOT13 desktop=([\d.]+)", out)
    res["desktop"] = float(d.group(1)) if d else None
    res["user_ms"] = re.findall(r"BOOT13 user-ms: (.*)", out)
    res["lines"] = lines
    if not res["ok"]:
        res["tail"] = out[-1500:] + err[-800:]
    return res


results = []
# warm-up: first boots do one-time work (cloud-init, extension install); not timed
for name in ("k12clip", "stock"):
    res = boot(name); res["warmup"] = True; results.append(res)
    print("WARMUP", name, res.get("kernel"), res.get("user"), res.get("desktop"), res["ok"], flush=True)
    if not res["ok"]:
        print(res.get("tail")); print("\n".join(res["lines"]))
for i in range(N):
    for name in names:
        res = boot(name); results.append(res)
        print(f"| {name} | run {i} | kernel {res.get('kernel')} | user {res.get('user')} | desktop {res.get('desktop')} | wall {res['wall']} | ok {res['ok']} |", flush=True)
        if i == 0 or not res["ok"]:
            print("\n".join(res["lines"]))
            if not res["ok"]:
                print(res.get("tail"))
json.dump(results, open("r-boot13.json", "w"), indent=1)
print("| variant | n | kernel med | user med | total med | desktop med |")
for name in names:
    rs = [r for r in results if r["variant"] == name and not r.get("warmup") and r["ok"] and "kernel" in r]
    if not rs:
        print(f"| {name} | 0 | | | | |"); continue
    k = statistics.median(r["kernel"] for r in rs); u = statistics.median(r["user"] for r in rs)
    t = statistics.median(r["kernel"] + r["user"] for r in rs)
    ds = [r["desktop"] for r in rs if r["desktop"]]
    print(f"| {name} | {len(rs)} | {k:.3f} | {u:.3f} | {t:.3f} | {statistics.median(ds) if ds else None} |")
