#!/bin/bash
# Prepare the catalog Ubuntu 26.04 GNOME image for timed boots under crate-run (GitHub arm64 runner).
set -euxo pipefail
W=$PWD/w; mkdir -p $W; cd $W
B=https://github.com/oneamendez/arm64-desktop-images/releases/download/2026.12.01-8
A=https://github.com/keganpowers34/crate/releases/download/bench-assets
curl -sSfL $B/ubuntu-gnome-initrd.img -o initrd.img
curl -sSfL $B/ubuntu-gnome-disk.img.xz.part00 | xz -dc > disk.img
curl -sSfL $A/fm16k-vmlinuz -o vmlinuz
curl -sSfL $A/fm16k-modules.tar.zst -o modules.tar.zst
python3 $GITHUB_WORKSPACE/ci/boot13/split_initrd.py initrd.img seg
# lean = the initrd without its leading uncompressed archive (modules of the image's own kernel only)
cp seg.1.z initrd-lean.img
zcat seg.1.z > initrd-leanraw.img
ls -la

M=/mnt/g; sudo mkdir -p $M; sudo mount -o loop disk.img $M
KV=6.12.117-crate-fm16k
sudo mkdir -p $M/usr/lib/modules
zstd -dc modules.tar.zst | sudo tar -x --no-same-owner --strip-components=2 -C $M/usr/lib/modules lib/modules/$KV
sudo depmod -b $M $KV || true
# a desktop user with autologin, as crate's first-boot seed makes
sudo chroot $M useradd -m -u 1000 -s /bin/bash -G sudo u || true
sudo tee $M/etc/gdm3/custom.conf >/dev/null <<'EOF'
[daemon]
AutomaticLoginEnable=true
AutomaticLogin=u
EOF
sudo mkdir -p $M/home/u/.config/autostart
echo yes | sudo tee $M/home/u/.config/gnome-initial-setup-done >/dev/null
sudo tee $M/home/u/.config/autostart/zz-boot13.desktop >/dev/null <<'EOF'
[Desktop Entry]
Type=Application
Name=boot13 mark
Exec=/bin/sh -c 'cut -d" " -f1 /proc/uptime > /tmp/boot13-desktop'
X-GNOME-Autostart-Phase=Application
EOF
sudo chroot $M chown -R u:u /home/u
sudo install -m 755 $GITHUB_WORKSPACE/ci/boot13/report.sh $M/usr/local/sbin/boot13-report
sudo tee $M/etc/systemd/system/boot13-report.service >/dev/null <<'EOF'
[Unit]
Description=boot13 timing report
After=graphical.target
[Service]
Type=oneshot
ExecStart=/usr/local/sbin/boot13-report
StandardOutput=tty
TTYPath=/dev/ttyAMA0
[Install]
WantedBy=graphical.target
EOF
sudo mkdir -p $M/etc/systemd/system/graphical.target.wants
sudo ln -sf /etc/systemd/system/boot13-report.service $M/etc/systemd/system/graphical.target.wants/boot13-report.service
grep -h . $M/etc/os-release | head -3
sudo umount $M
