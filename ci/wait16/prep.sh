#!/bin/bash
# wait16: the catalog Ubuntu 26.04 GNOME disk with a desktop user (autologin), the fm16k2 kernel's modules and the
# wait16 probe (ci/wait16/probe.sh) as a service. usage: prep.sh ASSETS   -> disk.img in $PWD
set -euxo pipefail
A=$1; H=$(cd "$(dirname "$0")" && pwd)
curl -sSfL https://github.com/oneamendez/arm64-desktop-images/releases/download/2026.12.01-8/ubuntu-gnome-disk.img.xz.part00 | xz -T0 -dc > disk.img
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
sudo install -m 755 "$H/probe.sh" $M/usr/local/sbin/wait16-probe
sudo tee $M/etc/systemd/system/wait16-probe.service >/dev/null <<'UNIT'
[Unit]
Description=wait16 probe
After=systemd-user-sessions.service
[Service]
Type=simple
ExecStart=/usr/local/sbin/wait16-probe
[Install]
WantedBy=multi-user.target
UNIT
sudo ln -sf /etc/systemd/system/wait16-probe.service $M/etc/systemd/system/multi-user.target.wants/wait16-probe.service
ls $M/usr/bin | grep -E "^(nautilus|gnome-text-editor|gnome-calculator|ptyxis|gnome-terminal|gnome-control-center|loupe|firefox|gnome-system-monitor|papers|evince)$" || true
sudo umount $M
