#!/usr/bin/env python3
"""Boots the test guest on crate-run with emulated USB devices on this machine's loopback.

usage: run.py --crate "CMD.." --fake usbip-fake --kernel K --initrd I [--cpus N] [--checks a,b] [--timeout S] [--port P]
       [--max-length N] [--rate N] [--disk D --cmdline-extra ..] --log FILE"""
import argparse, os, re, shlex, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
for f, d in [("crate", None), ("fake", None), ("kernel", None), ("initrd", None), ("log", None), ("cpus", "2"), ("checks", ""), ("port", "13240"),
             ("timeout", "600"), ("max-length", "65536"), ("rate", ""), ("extra", ""), ("disk", ""), ("cmdline", "console=ttyAMA0 rdinit=/init"), ("memory", "1024")]:
    ap.add_argument("--" + f, default=d, required=d is None)
a = ap.parse_args()
stop, log = threading.Event(), open(a.log, "w")
fake = [a.fake, "--port", a.port, "--max-length", a.max_length] + (["--rate", a.rate] if a.rate else [])


def server():
    while not stop.is_set():  # it quits when the guest says so
        p = subprocess.Popen(fake, stderr=open(a.log + ".server", "a"))
        while p.poll() is None and not stop.wait(0.1):
            pass
        p.kill()
        p.wait()


threading.Thread(target=server).start()
cmd = shlex.split(a.crate) + ["--backend", "jit", "--kernel", a.kernel, "--initrd", a.initrd, "--cpus", a.cpus, "--memory", a.memory, "--net",
      "--cmdline", f"{a.cmdline} usbport={a.port} wl={a.checks} {a.extra}"] + (["--disk", a.disk] if a.disk else [])
t0 = time.time()
p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
dog = threading.Timer(float(a.timeout), p.kill)
dog.start()
end = None
for raw in p.stdout:
    line = raw.decode("utf-8", "replace").rstrip()
    log.write(f"{time.time() - t0:8.2f} {line}\n")
    log.flush()
    if re.search(r"USB18|HELPER|panic|Oops", line):
        print(line, flush=True)
    m = re.search(r"USB18-END failed=(\d+)", line)
    end = int(m[1]) if m else end
    if "USB18-IDLE" in line:
        p.terminate()
dog.cancel()
stop.set()
p.wait()
print(f"run: {'no end, ' if end is None else ''}failed={end} in {time.time() - t0:.0f} s", flush=True)
sys.exit(end != 0)
