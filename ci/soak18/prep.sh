#!/bin/bash
# soak18: the user's Ubuntu 26.04 GNOME disk with a desktop user (autologin), the fast-memory kernel's modules and the
# soak probe as a service. usage: prep.sh ASSETS   -> disk.img in $PWD
set -euxo pipefail
A=$1; H=$(cd "$(dirname "$0")" && pwd)
curl -sSfL --retry 4 https://github.com/oneamendez/arm64-desktop-images/releases/download/2026.12.01-8/ubuntu-gnome-disk.img.xz.part00 -o g.xz
echo "aca2088f958c6fd13566c6e572e018133ff76353a4efbed440aab8a88b6a00ed  g.xz" | sha256sum -c
xz -T0 -dc g.xz > disk.img; rm g.xz
M=/mnt/g; sudo mkdir -p $M; sudo mount -o loop disk.img $M
KV=$(zstd -dc "$A/fm16k2-modules.tar.zst" | tar -t | awk -F/ 'NF>=3 && $3!="" && !n++ {print $3}')
zstd -dc "$A/fm16k2-modules.tar.zst" | sudo tar -x --no-same-owner --strip-components=2 -C "$M/usr/lib/modules" "lib/modules/$KV"
sudo depmod -b $M "$KV" || true
sudo touch $M/etc/cloud/cloud-init.disabled
sudo chroot $M useradd -m -u 1000 -s /bin/bash -G sudo u || true
sudo tee $M/etc/gdm3/custom.conf >/dev/null <<'CONF'
[daemon]
AutomaticLoginEnable=true
AutomaticLogin=u
CONF
sudo mkdir -p $M/home/u/.config
echo yes | sudo tee $M/home/u/.config/gnome-initial-setup-done >/dev/null
sudo chroot $M chown -R u:u /home/u
sudo install -m 755 "$H/probe.sh" $M/usr/local/sbin/soak18-probe
sudo install -m 755 "$H/work.py" $M/usr/local/lib/soak18-work.py
sudo install -m 755 "$H/press/press.py" $M/usr/local/lib/soak18-press.py
sudo tee $M/etc/systemd/system/soak18-probe.service >/dev/null <<'UNIT'
[Unit]
Description=soak18 probe
After=systemd-user-sessions.service
[Service]
Type=simple
ExecStart=/usr/local/sbin/soak18-probe
[Install]
WantedBy=multi-user.target
UNIT
sudo ln -sf /etc/systemd/system/soak18-probe.service $M/etc/systemd/system/multi-user.target.wants/soak18-probe.service
sudo umount $M
sync; ls -lsh disk.img
