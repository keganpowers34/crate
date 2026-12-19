#!/bin/bash
# Runs in the guest after graphical.target: waits for the GNOME autostart mark, prints timings, turns the VM off.
for i in $(seq 1 600); do [ -s /tmp/boot13-desktop ] && break; sleep 0.5; done
timeout 60 systemctl is-system-running --wait >/dev/null 2>&1
echo "BOOT13 analyze: $(systemd-analyze 2>&1 | head -1)"
echo "BOOT13 desktop=$(cat /tmp/boot13-desktop 2>/dev/null || echo none)"
echo "BOOT13 os: $(. /etc/os-release; echo $PRETTY_NAME) kernel $(uname -r) mem $(awk '/MemTotal/{print $2}' /proc/meminfo) kB"
dmesg | grep -E "Trying to unpack|Freeing initrd|Run /init|Unpacking initramfs|initramfs" | sed 's/^/BOOT13 dmesg: /' | head -8
systemd-analyze blame 2>/dev/null | head -15 | sed 's/^/BOOT13 blame: /'
systemd-analyze critical-chain graphical.target 2>/dev/null | head -25 | sed 's/^/BOOT13 chain: /'
U="runuser -u u -- env HOME=/home/u XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus"
ms() { local s e; s=$(date +%s%N); "$@" >/dev/null 2>&1; e=$(date +%s%N); echo $(( (e - s) / 1000000 )); }
for k in 1 2 3; do
  line="pass=$(ms $U /usr/bin/python3 -I -B -c pass) gi=$(ms $U /usr/bin/python3 -I -B -c 'from gi.repository import Gio, GLib')"
  [ -f /run/crate-clipboard/install.py ] && line="$line install=$(ms $U /usr/bin/python3 -I -B /run/crate-clipboard/install.py)"
  [ -f /run/crate-clipboard/prestart.sh ] && line="$line prestart=$(ms $U /bin/sh /run/crate-clipboard/prestart.sh)"
  echo "BOOT13 user-ms: $line"
done
ls /home/u/.local/share/gnome-shell/extensions 2>/dev/null | sed 's/^/BOOT13 ext: /'
journalctl -b -u 'user@1000.service' --no-pager 2>/dev/null | grep -i -E "clipboard|ExecStartPre|crate" | tail -5 | sed 's/^/BOOT13 journal: /'
echo "BOOT13 END"
sync
OFF=power
systemctl ${OFF}off
