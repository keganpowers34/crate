#!/bin/bash
# In Ubuntu 26.04 GNOME (user u logged in): installs crate-usb as the user would, tests it, removes it.
exec >/dev/ttyAMA0 2>&1
export HOME=/root
t=0
until journalctl -b -q --no-pager -o cat 2>/dev/null | grep -q "GNOME Shell started"; do sleep 0.5; t=$((t+1)); [ $t -gt 600 ] && { echo "USB18 FAIL no desktop"; break; }; done
until ip route | grep -q default; do sleep 0.5; t=$((t+1)); [ $t -gt 900 ] && break; done
echo "USB18-START $(uname -r) up=$(cut -d' ' -f1 /proc/uptime) cpus=$(nproc) $(. /etc/os-release; echo "$PRETTY_NAME")"
lsmod | grep -E '^(vhci|usbserial|ch341|cdc_acm|usb_storage)' && echo "USB18 modules were loaded before"
sh /root/crate-usb.sh; echo "USB18 installer rc=$?"
sleep 1; echo "USB18 service: $(systemctl is-active crate-usb) $(systemctl is-enabled crate-usb)"
python3 /root/usbtest.py 10.0.2.2 3240 "$@"
ctl() { python3 -c 'import socket,sys; s=socket.create_connection(("10.0.2.2",3241)); s.sendall((sys.argv[1]+"\n").encode()); print(s.makefile().readline().strip())' "$1"; }
ctl "plug ch340"; sleep 3
echo "USB18 access: $(ls -l /dev/ttyUSB0) $(getfacl -cp /dev/ttyUSB0 | tr '\n' ' ')"
echo "USB18 udev: $(udevadm info /dev/ttyUSB0 | grep -E 'MM_|ID_MODEL=|CURRENT_TAGS' | tr '\n' ' ')"
runuser -u u -- python3 -c 'import os; os.close(os.open("/dev/ttyUSB0", os.O_RDWR|os.O_NOCTTY|os.O_NONBLOCK)); print("USB18 ok user u can open /dev/ttyUSB0")' || echo "USB18 FAIL user u can not open it"
sh /root/crate-usb.sh --status | sed 's/^/USB18 status: /'
lsusb 2>/dev/null | sed 's/^/USB18 lsusb: /'
# A second install over the first one, with the device in use, is an update.
sh /root/crate-usb.sh; sleep 3; ls /dev/ttyUSB0 && echo "USB18 ok still there after an update"
ps -o rss=,time= -p "$(systemctl show -p MainPID --value crate-usb)" | sed 's/^/USB18 helper RSS KiB, CPU time: /'
sh /root/crate-usb.sh --revert; echo "USB18 revert rc=$?"; sleep 2
ls /dev/ttyUSB0 /usr/local/sbin/crate-usb /etc/systemd/system/crate-usb.service /etc/udev/rules.d/70-crate-usb.rules /etc/systemd/system/multi-user.target.wants/crate-usb.service 2>/dev/null && echo "USB18 FAIL something is left" || echo "USB18 ok nothing is left"
journalctl -b -u crate-usb --no-pager -o cat | head -12 | sed 's/^/HELPER /'
echo "USB18-IDLE"
