#!/usr/bin/env python3
"""net14 harness: guest<->host throughput through crate's virtio-net + libslirp under qemu-user.

usage: net_bench.py [-n 3] [-j 3] [--size MiB] [--cpus 1] [--wl dl,up,rr] [--stats]
                    --bin TAG=PATH [--bin TAG=PATH ...] [--env TAG=VAR=VAL ...]

Each run: one fresh boot of the fm16k kernel + bench rootfs with netinit.sh as /init; host-side
servers on 127.0.0.1 (= guest 10.0.2.2): HTTP GET /f (deterministic random file), an upload sink that
answers the sha256 of what it got, a 1-byte echo. Metric: crate-run's whole-process instruction
count (libinsn) plus guest-clock seconds per transfer (guest clock = host counter). Results append
to results.jsonl. The guest's downloaded sha256 and the host's view of the upload are checked.
"""
import argparse, hashlib, http.server, json, os, random, re, shlex, socket, socketserver, subprocess
import sys, threading, time
from concurrent.futures import ThreadPoolExecutor

H = os.path.dirname(os.path.abspath(__file__))
A = os.environ.get("ASSETS")
KERNEL = f"{A}/fm16k-vmlinuz" if A else os.path.expanduser("~/workspace/crate-opt/fastmem-kernel/fm16k/vmlinuz-fm16k")
INITRD = f"{A}/net-initrd.cpio" if A else f"{H}/net-initrd.cpio"
S = A or os.path.expanduser("~/.hermes/cache/scratch/net14")
import resource

ap = argparse.ArgumentParser()
ap.add_argument("-n", type=int, default=3)
ap.add_argument("-j", type=int, default=3)
ap.add_argument("--size", type=float, default=4)
ap.add_argument("--cpus", type=int, default=1)
ap.add_argument("--wl", default="dl,up,rr")
ap.add_argument("--bin", action="append", default=[])
ap.add_argument("--env", action="append", default=[])
ap.add_argument("--stats", action="store_true", help="CRATE_JIT_STATS=1 CRATE_NET_STATS=1")
ap.add_argument("--noplugin", action="store_true")
ap.add_argument("--label", default="")
ap.add_argument("--out", default=None)
ap.add_argument("--prof", action="store_true", help="hotblocks profile instead of libinsn (prints categories)")
a = ap.parse_args()

size = int(a.size * 1024 * 1024)
dpath = f"{S}/data-{size}"
if not os.path.exists(dpath):
    with open(dpath + f".tmp{os.getpid()}", "wb") as f:
        f.write(random.Random(14).randbytes(size))
    os.rename(dpath + f".tmp{os.getpid()}", dpath)
DATA = open(dpath, "rb").read()
DSHA = hashlib.sha256(DATA).hexdigest()


class Get(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(DATA)))
        self.end_headers()
        self.wfile.write(DATA)

    def log_message(self, *x):
        pass


class Sink(socketserver.BaseRequestHandler):
    def handle(self):
        h, n = hashlib.sha256(), 0
        while True:
            b = self.request.recv(1 << 20)
            if not b:
                break
            h.update(b); n += len(b)
        self.server.got.append((n, h.hexdigest()))
        self.request.sendall(f"{n}:{h.hexdigest()[:16]}\n".encode())


class Echo(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        while True:
            b = self.request.recv(4096)
            if not b:
                break
            self.request.sendall(b)


class TS(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def servers():
    while True:
        p = random.randrange(20000, 60000, 3)
        try:
            g = TS(("127.0.0.1", p), Get); s = TS(("127.0.0.1", p + 1), Sink); e = TS(("127.0.0.1", p + 2), Echo)
            break
        except OSError:
            continue
    s.got = []
    for x in (g, s, e):
        threading.Thread(target=x.serve_forever, daemon=True).start()
    return p, (g, s, e)


envs = {}
for e in a.env:
    tag, kv = e.split("=", 1)
    envs.setdefault(tag, []).append(kv)


def one(tag, path, i):
    port, srv = servers()
    log = f"{H}/logs/{tag}-{a.cpus}-{port}"
    os.makedirs(f"{H}/logs", exist_ok=True)
    env = dict(os.environ)
    for kv in envs.get(tag, []):
        k, v = kv.split("=", 1); env[k] = v
    if a.stats:
        env["CRATE_JIT_STATS"] = "1"; env["CRATE_NET_STATS"] = "2"
    env["CRATE_JIT_SINGLE_MAP"] = "1"
    q = shlex.split(env.get("QEMU", ""))
    if a.prof:
        q += ["-plugin", env["HOTBLOCKS"], "-d", "plugin", "-D", log + ".hot"]
    elif not a.noplugin and env.get("QEMU"):
        q += ["-plugin", env["INSN_PLUGIN"] + ",inline=on", "-d", "plugin", "-D", log + ".insn"]
    argv = q + [path, "--backend", "jit", "--kernel", KERNEL, "--initrd", INITRD, "--net",
                "--cmdline", f"console=ttyAMA0 rdinit=/init quiet kpti=0 np={port} wl={a.wl} ",
                "--cpus", str(a.cpus), "--memory", "1024"]
    t = time.time()
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    with open(log + ".out", "wb") as fo:
        r = subprocess.run(argv, stdout=fo, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                           timeout=3600)
    wall = time.time() - t
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    for x in srv:
        x.shutdown(); x.server_close()
    out = open(log + ".out", "rb").read().decode("utf-8", "replace")
    res = dict(tag=tag, bin=path, i=i, cpus=a.cpus, size=size, wl=a.wl, wall=round(wall, 1), rc=r.returncode,
               env=envs.get(tag, []), label=a.label, log=log, cpu_s=round(cpu_s, 2))
    if os.path.exists(log + ".insn"):
        m = re.search(r"total insns: (\d+)", open(log + ".insn").read())
        res["insns"] = int(m.group(1)) if m else None
    m = re.search(r"NET-MTU (\d+) features=(\S*)", out)
    if m:
        res["mtu"] = int(m.group(1)); res["features"] = m.group(2)
    m = re.search(r"BENCH dl rc=(\d+) bytes=(\d+) sha=(\w+) t0=([\d.]+) t1=([\d.]+)", out)
    if m:
        secs = float(m.group(5)) - float(m.group(4))
        res["dl_ok"] = m.group(1) == "0" and int(m.group(2)) == size and m.group(3) == DSHA[:16]
        res["dl_s"] = round(secs, 2); res["dl_mbit"] = round(size * 8 / 1e6 / max(secs, 0.01), 2)
    m = re.search(r"BENCH up bytes=(\d+) host=(\S+) secs=([\d.]+)", out)
    if m:
        secs = float(m.group(3))
        res["up_ok"] = m.group(2) == f"{size}:{DSHA[:16]}"
        res["up_s"] = round(secs, 2); res["up_mbit"] = round(size * 8 / 1e6 / max(secs, 0.01), 2)
    for w, mult in (("dlnull", 1), ("dl4", 4)):
        m = re.search(r"BENCH %s .*t0=([\d.]+) t1=([\d.]+)" % w, out)
        if m:
            secs = float(m.group(2)) - float(m.group(1))
            res[w + "_s"] = round(secs, 2); res[w + "_mbit"] = round(mult * size * 8 / 1e6 / max(secs, 0.01), 2)
    m = re.search(r"BENCH rr n=(\d+) secs=([\d.]+) us_per_rtt=(\d+)", out)
    if m:
        res["rr_us"] = int(m.group(3))
    res["ok"] = "NET-END" in out
    stats = re.findall(r"virtio-net: stats (.*)", out)
    if stats:
        res["netstats"] = stats[-1]
    if a.stats:
        res["jitstats"] = [l for l in out.splitlines() if "exits" in l or "jit:" in l][:12]
    if a.prof:
        res["prof"] = profile(path, log + ".hot")
        os.unlink(log + ".hot")
    if not res["ok"]:
        res["tail"] = out[-1200:]
    line = json.dumps(res)
    print(line, flush=True)
    with open(a.out or f"{H}/results.jsonl", "a") as fh:
        fh.write(line + "\n")
    return res


CATS = [
    ("slirp+glib", r"^(slirp|tcp_|ip_|ip6_|udp|icmp|so[a-z_]+$|sb[a-z]+$|m_[a-z]+|if_|mbuf|cksum|arp_|g_|sorecvoob|sosend|soread|sowrite|tcp|ip|bootp|dhcp|ndp|sopreprbuf|get_|insque|remque|dns|ncsi|ra_|translate_dnssearch|in6_)"),
    ("slirp thread (crate)", r"crate_host::slirp"),
    ("virtio-net device", r"virtio::net"),
    ("virtio queue/mmio", r"virtio::(queue|mmio|Interrupt)|Queue>|Chain>"),
    ("guest memory copy", r"crate_core::memory|GuestMemory"),
    ("translate", r"crate_jit::(translate|decode|emit|asm)|Translator|CodeCache>::(insert|alloc|reset)|crate_host::jit::flush_icache|JitWriter|JitRegion>::flush"),
    ("block lookup/chain", r"find_block|next_block|take_pending_chain|jc_|chain|CodeCache>::(lookup|get)|FetchTlb|hashbrown|FastHasher"),
    ("mmu/tlb", r"crate_jit::mmu|tlb|Tlb|walk|flush_va|flush_user|context_changed|retire_contexts"),
    ("mem slow path / mmio exits", r"crate_jit::mem|slow_"),
    ("sysreg/exception", r"sysreg|take_exception|handle_exception|eret|handle_call|handle_system_word|set_daif|pack_spsr|psci"),
    ("interrupts/timer", r"gicv3|Gic|interrupt|service_timer|irq|Irq|Alarm|run_alarm|timer"),
    ("devices (other)", r"crate_devices|pl011|Pl011|rtc"),
    ("dispatch", r"dispatch|crate_jit_enter|crate_jit_epilogue|Smp>::(enter|leave)|apply_remote|power_cycle"),
    ("memcpy", r"^(mem(cpy|set|move|cmp))"),
    ("libc/runtime", r"^(__|pthread|futex|syscall|poll|read|write|std::|core::|alloc::|_start|malloc|free|calloc|realloc)"),
]


def profile(binpath, log):
    import bisect
    nm = subprocess.run(["llvm-nm-20", "--numeric-sort", "--defined-only", "-C", binpath], capture_output=True, text=True).stdout
    addrs, names = [], []
    for line in nm.splitlines():
        p = line.split(" ", 2)
        if len(p) == 3 and p[1] in "tTwW":
            addrs.append(int(p[0], 16)); names.append(p[2])
    hi = addrs[-1] + (1 << 16)
    tot, total = {}, 0
    for line in open(log):
        p = line.strip().split(", ")
        if len(p) != 4 or not p[0].startswith("0x"):
            continue
        pc, w = int(p[0], 16), int(p[2]) * int(p[3])
        total += w
        name = "[translated guest code]" if pc < addrs[0] or pc > hi else names[bisect.bisect_right(addrs, pc) - 1]
        name = re.sub(r"::h[0-9a-f]{16}$", "", name)
        tot[name] = tot.get(name, 0) + w
    cats = {}
    for name, w in tot.items():
        c = "translated guest code" if name.startswith("[translated") else "other"
        if c == "other":
            for cat, rx in CATS:
                if re.search(rx, name):
                    c = cat; break
        cats[c] = cats.get(c, 0) + w
    top = sorted(tot.items(), key=lambda kv: -kv[1])[:40]
    return dict(total=total, cats={c: w for c, w in sorted(cats.items(), key=lambda kv: -kv[1])},
                top=[(n[:120], w) for n, w in top])


jobs = []
bins = [b.split("=", 1) for b in a.bin]
for i in range(a.n):
    for tag, path in bins:
        jobs.append((tag, path, i))
with ThreadPoolExecutor(a.j) as ex:
    rs = list(ex.map(lambda j: one(*j), jobs))
print("\n== summary (median; harness = qemu-user on rico, NOT iPad numbers)")
import statistics as st
for tag, _ in bins:
    g = [r for r in rs if r["tag"] == tag]
    def med(k):
        v = [r[k] for r in g if r.get(k) is not None]
        return st.median(v) if v else None
    print(f"{tag:14} n={len(g)} ok={sum(1 for r in g if r['ok'])} dl_ok={sum(1 for r in g if r.get('dl_ok'))}"
          f" up_ok={sum(1 for r in g if r.get('up_ok'))} cpu_s={med('cpu_s')} mtu={med('mtu')} dl={med('dl_mbit')}Mbit/s ({med('dl_s')}s)"
          f" up={med('up_mbit')}Mbit/s ({med('up_s')}s) dlnull={med('dlnull_mbit')} dl4={med('dl4_mbit')} rr={med('rr_us')}us insns={med('insns')} wall={med('wall')}")
