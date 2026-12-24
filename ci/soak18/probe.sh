#!/bin/bash
# In the guest: waits for the GNOME desktop, then runs a desktop session in phases, each between `MARK x begin/end`
# lines on ttyAMA0, checks results and the kernel log, and turns off. soak=LIST on the cmdline names the phases.
# Every phase has a watchdog of its own that reports what the guest is doing once it runs past 3x its usual time.
exec >/dev/null 2>&1
echo() { builtin echo "$@" >/dev/ttyAMA0; }
up() { cut -d' ' -f1 /proc/uptime; }
W=/usr/local/lib/soak18-work.py
U="runuser -u u -- env HOME=/home/u XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=wayland-0 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus"
blob() { echo "BLOB-BEGIN $1"; gzip -9 | base64 >/dev/ttyAMA0; echo "BLOB-END"; }
state() {
  {
    builtin echo "== $1 up=$(up)"; cat /proc/loadavg
    for i in 1 2; do builtin echo "-- vmstat $i"; cat /proc/vmstat; builtin echo "-- interrupts $i"; cat /proc/interrupts; builtin echo "-- softirqs $i"; cat /proc/softirqs; builtin echo "-- schedstat $i"; cat /proc/schedstat | head -20
      builtin echo "-- threads $i"; cat /proc/[0-9]*/task/[0-9]*/stat 2>/dev/null | awk '{n=$2; sub(/^[^)]*\) /,""); print $1,n,$12,$13,$37}' ; [ $i = 1 ] && sleep 2; done
    builtin echo "-- ps"; ps -eLo pid,tid,stat,psr,pcpu,wchan:32,comm --sort=-pcpu | head -60
    builtin echo "-- running/blocked stacks"
    for t in /proc/[0-9]*/task/[0-9]*; do s=$(cut -d')' -f2 "$t/stat" 2>/dev/null | cut -c2); case $s in R|D) builtin echo "$t $(cat $t/comm) $s $(cat $t/syscall)"; cat "$t/stack";; esac; done
    builtin echo "-- maps of the busiest"; for p in $(ps -eo pid --sort=-pcpu --no-headers | head -3); do builtin echo "pid $p $(tr '\0' ' ' </proc/$p/cmdline)"; grep x /proc/$p/maps; done
    builtin echo "-- meminfo"; cat /proc/meminfo; cat /proc/buddyinfo
  } 2>/dev/null | blob "state-$1"
  builtin echo l >/proc/sysrq-trigger; builtin echo w >/proc/sysrq-trigger
  dmesg | tail -250 | blob "dmesg-$1"
}
ph() { # NAME LIMIT CMD..
  N=$1; L=$2; shift 2
  ( sleep $L; state $N; sleep $L; state $N-2 ) & D=$!
  echo "MARK $N begin up=$(up)"; sleep 0.2; "$@" >/tmp/soak18.out 2>&1
  echo "MARK $N end up=$(up)"
  kill $D; pkill -P $D
  grep -a "^CHECK\|^BADRESULT\|^BADPAGE\|^PRESS\|Error\|error" /tmp/soak18.out | head -20 >/dev/ttyAMA0
}
echo 1 >/proc/sys/kernel/sysrq
t=0
until journalctl -b -q --no-pager -o cat 2>/dev/null | grep -q "GNOME Shell started"; do
  sleep 0.25; t=$((t+1))
  [ $t = 280 ] && state boot
  [ $t -gt 960 ] && { echo "SOAK-TIMEOUT"; break; }
done
started=$(journalctl -b -o short-monotonic --no-pager 2>/dev/null | grep -m1 "GNOME Shell started" | sed 's/^\[ *\([0-9.]*\)\].*/\1/')
echo "SOAK desktop=$started seen=$(up) kernel=$(uname -r) cpus=$(nproc)"
echo "MARK boot end up=$(up)"
sleep 3
apps() {
  for a in nautilus gnome-text-editor gnome-calculator ptyxis gnome-control-center gnome-system-monitor firefox; do
    [ -x /usr/bin/$a ] || continue
    $U $a & sleep 2.5
  done
  true
}
work() {
  p=""
  for j in 1 2 3; do ( for i in $(seq 1 300); do /bin/true; done ) & p="$p $!"; done
  ( for i in $(seq 1 15); do python3 -c 'import json,re,subprocess' ; done ) & p="$p $!"
  wait $p
}
par() {
  p=""; rm -f /tmp/par.*
  for j in 1 2 3 4; do find /usr/share -type f -size -200k ! -name '*cache*' 2>/dev/null | sort | head -4000 | xargs -P2 -n 50 sha256sum >/tmp/par.$j & p="$p $!"; done
  tar -C /usr/lib/python3 --sort=name --mtime=@0 --exclude=__pycache__ -cf - . | gzip -1 | gunzip | sha256sum >/tmp/par.tar & p="$p $!"
  wait $p
  for j in 1 2 3 4; do sort -k2 /tmp/par.$j | sha256sum; done | sort | uniq -c >/tmp/par.sum
  [ $(wc -l </tmp/par.sum) = 1 ] || { builtin echo "BADRESULT par sums differ"; cat /tmp/par.sum; }
  builtin echo "CHECK par $(awk '{print $2}' /tmp/par.sum | head -1)"
  builtin echo "CHECK tar $(cut -d' ' -f1 /tmp/par.tar)"
}
busy() { # everything at once
  work & a=$!; par & b=$!; python3 $W threads & c=$!; python3 $W flush /var/soak18 12 & d=$!
  wait $a $b $c $d
}
LIST=$(sed -n 's/.*soak=\([a-z0-9,]*\).*/\1/p' /proc/cmdline)
for x in ${LIST//,/ }; do
  case $x in
    idle*) ph $x 40 sleep ${x#idle};;
    apps) ph apps 60 apps; $U gdbus call --session --dest org.gnome.Shell --object-path /org/gnome/Shell --method org.gnome.Shell.FocusSearch >/dev/null 2>&1;;
    work*) ph $x 14 work;;
    par*) ph $x 16 par;;
    threads*) ph $x 14 python3 $W threads;;
    check*) ph $x 45 python3 $W check;;
    flush*) ph $x 45 python3 $W flush /var/soak18 25;;
    busy*) ph $x 60 busy;;
    press*) ph $x 90 python3 /usr/local/lib/soak18-press.py ${x#press} 25 0;;
    syms) echo "BLOB-BEGIN ksyms"; awk '$2 ~ /^[tT]$/ && $4 == "" {print $1, $3}' /proc/kallsyms | gzip -9 | base64 >/dev/ttyAMA0; echo "BLOB-END";;
  esac
done
# what the session left in the logs
dmesg >/tmp/dm
B=$(grep -aEc 'rcu.*(stall|starved)|soft lockup|hard LOCKUP|BUG:|Oops|WARNING:|Call trace|blocked for more|EXT4-fs (error|warning)|I/O error|Unable to handle|Out of memory|oom-kill|unhandled|segfault|undefined instruction|bad page|corrupt' /tmp/dm)
J=$(journalctl -b --no-pager -o short-monotonic 2>/dev/null | grep -aE 'segfault|dumped core|code=killed|code=dumped|SIGSEGV|SIGABRT|SIGILL|SIGBUS|assertion failed|double free|corrupt|Aborted' | grep -av 'soak18\|status=15/TERM\|status=9/KILL' | tail -25)
echo "LOGCHECK dmesg=$B journal=$(builtin echo -n "$J" | grep -c .) cores=$(ls /var/lib/systemd/coredump /var/crash 2>/dev/null | grep -c .)"
[ "$B" != 0 ] && blob dmesg </tmp/dm
[ -n "$J" ] && builtin echo "$J" | blob journal
ls -la /var/lib/systemd/coredump /var/crash 2>/dev/null | grep -a '[0-9]' | sed 's/^/CORES /' | head -12 >/dev/ttyAMA0
echo "SOAK-END up=$(up)"
sync
OFF=power; systemctl ${OFF}off
