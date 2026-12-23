#!/bin/bash
# In the guest: waits for the GNOME desktop, then runs an ordinary desktop session in phases, each between
# `MARK x begin/end` lines on ttyAMA0 (the host reads CPU time and the engine's WFE counts at each), and turns off.
# (each line opens the console anew: a getty's vhangup would cut one kept open)
exec >/dev/null 2>&1
echo() { builtin echo "$@" >/dev/ttyAMA0; }
up() { cut -d' ' -f1 /proc/uptime; }
ph() { echo "MARK $1 begin up=$(up)"; sleep 0.3; shift; "$@" >/dev/null 2>&1; }
pe() { echo "MARK $1 end up=$(up)"; sleep 0.3; }
U="runuser -u u -- env HOME=/home/u XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=wayland-0 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus"
t=0
until journalctl -b -q --no-pager -o cat 2>/dev/null | grep -q "GNOME Shell started"; do
  sleep 0.25; t=$((t+1)); [ $t -gt 960 ] && { echo "WAIT16-TIMEOUT"; break; }
done
started=$(journalctl -b -o short-monotonic --no-pager 2>/dev/null | grep -m1 "GNOME Shell started" | sed 's/^\[ *\([0-9.]*\)\].*/\1/')
echo "WAIT16 desktop=$started seen=$(up) kernel=$(uname -r) cpus=$(nproc)"
echo "MARK boot end up=$(up)"
sleep 6
T=$(sed -n 's/.*wait16threads=\([0-9]*\).*/\1/p' /proc/cmdline)
[ -n "$T" ] || { ph idle sleep 15; pe idle; }
apps() {
  for a in nautilus gnome-text-editor gnome-calculator ptyxis gnome-control-center gnome-system-monitor; do
    [ -x /usr/bin/$a ] || continue
    $U $a & sleep 3
  done
}
if [ -z "$T" ]; then
ph apps apps; pe apps
$U gdbus call --session --dest org.gnome.Shell --object-path /org/gnome/Shell --method org.gnome.Shell.FocusSearch >/dev/null 2>&1
fi
# windows open: the desktop with a browser-like mix of short processes, pipes and python beside it
work() {
  for j in 1 2 3; do ( for i in $(seq 1 300); do /bin/true; done ) & done
  ( for i in $(seq 1 15); do python3 -c 'import json,re,subprocess' ; done ) &
  wait $(jobs -p | tail -4)
}
[ -n "$T" ] || { ph work work; pe work; }
par() {
  for j in 1 2 3 4; do find /usr/share -type f -size -200k 2>/dev/null | head -4000 | xargs -P2 -n 50 sha256sum & p="$p $!"; done
  tar -C /usr/lib/python3 -cf - . | gzip -1 | gunzip | sha256sum & p="$p $!"
  wait $p
}
[ -n "$T" ] || { ph par par; pe par; }
threads() { python3 - <<'PY'
import threading, queue, mmap, os
q, r = queue.Queue(8), queue.Queue()
def w():
    while (x := q.get()) is not None:
        m = mmap.mmap(-1, 1 << 20); m[:] = b"x" * (1 << 20); m.close(); r.put(x)
ts = [threading.Thread(target=w) for _ in range(6)]
[t.start() for t in ts]
for i in range(3000): q.put(i)
[q.put(None) for _ in ts]; [t.join() for t in ts]
PY
}
if [ -n "$T" ]; then
  # only the threaded mmap load, T times (does it ever take many times longer?)
  for k in $(seq 1 $T); do ph threads$k threads; pe threads$k; done
else
  ph threads threads; pe threads
  ph idle2 sleep 10; pe idle2
fi
if grep -q wait16syms /proc/cmdline; then
  echo KSYMS-BEGIN
  awk '$2 ~ /^[tT]$/ && $4 == "" {print $1, $3}' /proc/kallsyms | gzip -9 | base64 >/dev/ttyAMA0
  echo KSYMS-END
fi
echo "WAIT16-END"
sync
OFF=power; systemctl ${OFF}off
