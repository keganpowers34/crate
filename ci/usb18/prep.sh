#!/bin/bash
# The catalog Ubuntu 26.04 GNOME disk with a desktop user (autologin), the kernel's modules and the usb18 probe. prep.sh MODULES.tar.zst -> disk.img
set -euxo pipefail
H=$(cd "$(dirname "$0")" && pwd)
curl -sSfL https://github.com/oneamendez/arm64-desktop-images/releases/download/2026.12.01-8/ubuntu-gnome-disk.img.xz.part00 | xz -T0 -dc > disk.img
M=/mnt/g; sudo mkdir -p $M; sudo mount -o loop disk.img $M
KV=$(zstd -dc "$1" | tar -t | awk -F/ 'NF>=3 && $3!="" && !n++ {print $3}')
zstd -dc "$1" | sudo tar -x --no-same-owner --strip-components=2 -C "$M/usr/lib/modules" "lib/modules/$KV"
sudo depmod -b $M "$KV" || true
sudo touch $M/etc/cloud/cloud-init.disabled
sudo chroot $M useradd -m -u 1000 -s /bin/bash -G sudo u || true
printf '[daemon]\nAutomaticLoginEnable=true\nAutomaticLogin=u\n' | sudo tee $M/etc/gdm3/custom.conf >/dev/null
sudo mkdir -p $M/home/u/.config; echo yes | sudo tee $M/home/u/.config/gnome-initial-setup-done >/dev/null; sudo chroot $M chown -R u:u /home/u
sudo install -m 755 "$H/probe.sh" $M/usr/local/sbin/usb18-probe
sudo cp tools/guest-usb/crate-usb.sh tools/guest-usb/test/usbtest.py $M/root/
printf '[Unit]\nAfter=systemd-user-sessions.service\n[Service]\nExecStart=/usr/local/sbin/usb18-probe\n[Install]\nWantedBy=multi-user.target\n' | sudo tee $M/etc/systemd/system/usb18-probe.service >/dev/null
sudo ln -sf /etc/systemd/system/usb18-probe.service $M/etc/systemd/system/multi-user.target.wants/usb18-probe.service
sudo umount $M
