#!/bin/sh
# /init of the small test guest: network, modules, crate-usb as Ubuntu has it, then usbtest.py.
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/sbin HOME=/root
mount -t proc proc /proc; mount -t sysfs sys /sys; mount -t devtmpfs dev /dev 2>/dev/null; mount -t tmpfs tmp /tmp
exec </dev/console >/dev/console 2>&1
arg() { sed -n "s/.* $1=\([a-z0-9_,]*\).*/\1/p" /proc/cmdline; }
echo "USB18-START $(uname -r) up=$(cut -d' ' -f1 /proc/uptime) cpus=$(nproc)"
ip link set lo up; ip link set eth0 up; ip addr add 10.0.2.15/24 dev eth0; ip route add default via 10.0.2.2
# No udev here, so the drivers are loaded by name (Ubuntu's test has udev do it).
for m in vhci-hcd ch341 cp210x ftdi_sio pl2303 cdc-acm usb-storage sd_mod; do modprobe $m || echo "USB18 modprobe $m failed"; done
P=$(arg usbport)
crate-usb --server 10.0.2.2:$P > /tmp/crate-usb.log 2>&1 &
python3 /usbtest.py 10.0.2.2 $P $(arg wl | tr , ' ')
sed 's/^/HELPER /' /tmp/crate-usb.log | tail -${HL:-15}
grep -q showlog /proc/cmdline && dmesg | tail -150
sync
sleep 1
echo "USB18-IDLE"
while :; do sleep 60; done
