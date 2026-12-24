import mmap, os, random, struct, sys, time
mib, secs, k = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rnd, held, end, bad, n_ok, told = random.Random(7 + k), [], time.time() + secs, 0, 0, 0
P = 16384
import ctypes
memfd, pm = os.open("/proc/self/mem", os.O_RDONLY), os.open("/proc/self/pagemap", os.O_RDONLY)
def addr(m):
    c = ctypes.c_char.from_buffer(m); a = ctypes.addressof(c); del c; return a
def look(m, o, want, base, age, n):
    global told
    if told >= 14: return
    told += 1
    a = base + o
    e = struct.unpack("<Q", os.pread(pm, 8, a // P * 8))[0]
    got, page = bytes(m[o:o+16]), bytes(m[o:o+P])
    kern = os.pread(memfd, 16, a)
    time.sleep(0.05)
    print(f"BADPAGE p{k} t={time.time()-end+secs:.1f} age={age:.2f} block={n}MiB va={a:#x} off={o:#x} want={want.hex()} got={got.hex()} kernel={kern.hex()} "
          f"nonzero={P-page.count(0)} pfn={e & (1<<55)-1:#x} flags={e>>55:#x} again={bytes(m[o:o+16]).hex()}", flush=True)
while time.time() < end:
    n = rnd.randrange(4, 48); tag = rnd.randrange(1, 256)
    m = mmap.mmap(-1, n << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    for o in range(0, n << 20, P): m[o:o+16] = bytes([tag]) * 8 + struct.pack("<Q", o)
    # at once: did the writes arrive?
    held.append((m, n, tag, time.time()))
    while sum(x[1] for x in held) > mib:
        m, n, tag, t = held.pop(rnd.randrange(len(held)))
        for o in range(0, n << 20, P):
            want = bytes([tag]) * 8 + struct.pack("<Q", o)
            if m[o:o+16] != want:
                bad += 1; look(m, o, want, addr(m), time.time() - t, n)
            else: n_ok += 1
        try: m.close()
        except BufferError: pass
print(f"PRESS p{k} ok={n_ok} bad={bad}", flush=True)
