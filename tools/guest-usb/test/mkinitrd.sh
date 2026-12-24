#!/bin/bash
# mkinitrd.sh ROOTFS MODULES_DIR OUT.cpio: a rootfs with python3 and busybox + the USB modules (from .../lib/modules/VERSION) + the test.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); R=$1; M=$2; O=$(realpath -m "$3"); V=$(basename "$M")
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
cp -a "$R/." "$W/"; rm -rf "$W/data" "$W/lib/modules"; mkdir -p "$W/usr/local/sbin" "$W/lib/modules/$V"
for m in vhci-hcd ch341 cp210x ftdi_sio pl2303 cdc-acm usb-storage sd_mod; do
  modprobe -d "$(realpath "$M/../../..")" -S "$V" --show-depends "$m" | awk '$1 == "insmod" {print $2}'
done | sort -u | while read -r f; do zstd -dqf "$f" -o "$W/lib/modules/$V/$(basename "${f%.zst}")"; done
cp "$M"/modules.builtin* "$M"/modules.order "$W/lib/modules/$V/" 2>/dev/null || true
depmod -b "$W" "$V"
sed -n "/^cat > \"\$new\" <<'PYTHON'\$/,/^PYTHON\$/p" "$H/../crate-usb.sh" | sed '1d;$d' > "$W/usr/local/sbin/crate-usb"
chmod 755 "$W/usr/local/sbin/crate-usb"
cp "$H/usbtest.py" "$W/"; install -m 755 "$H/init.sh" "$W/init"
(cd "$W" && find . | LC_ALL=C sort | cpio -o -H newc --quiet -R 0:0) > "$O"
ls -la "$O"
