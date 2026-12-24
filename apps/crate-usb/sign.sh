#!/bin/sh
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Builds crate USB signed for development, for the iPads registered in the
# team: build/crate-usb.ipa. Run it in Terminal on the Mac's own screen (the
# keychain asks there), after signing in once in Xcode > Settings > Accounts.
#
#     ./sign.sh TEAMID
#
# Xcode registers both App IDs, turns on their capabilities and makes both
# profiles (-allowProvisioningUpdates). It never needs to revoke a certificate:
# if it offers to, say no, since crate itself would stop opening.
set -eu
cd "$(dirname "$0")"
team=${1:?usage: sign.sh TEAMID (developer.apple.com > Membership details)}
PATH=$HOME/.cargo/bin:$HOME/tools/xcodegen/bin:$PATH; export PATH
IPHONEOS_DEPLOYMENT_TARGET=18.0 cargo build --manifest-path ../../Cargo.toml -p crate-usbip --release --target aarch64-apple-ios
xcodegen generate --quiet
xcodebuild -project CrateUSB.xcodeproj -scheme CrateUSB -configuration Release -destination 'generic/platform=iOS' \
    -derivedDataPath build/signed -allowProvisioningUpdates DEVELOPMENT_TEAM="$team" build
app=build/signed/Build/Products/Release-iphoneos/CrateUSB.app
dext=$(ls -d "$app"/SystemExtensions/*.dext)

# What iPadOS will check, checked here first.
bad=0
has() {
    if codesign -d --entitlements - --xml "$1" 2>/dev/null | plutil -convert xml1 -o - - | grep -q "$2"; then
        echo "ok   $(basename "$1"): $2"
    else
        echo "MISSING $(basename "$1"): $2"; bad=1
    fi
}
codesign --verify --strict --verbose=1 "$app" || bad=1
codesign --verify --strict --verbose=1 "$dext" || bad=1
has "$app" com.apple.developer.driverkit.communicates-with-drivers
has "$dext" 'com.apple.developer.driverkit<'
has "$dext" com.apple.developer.driverkit.transport.usb
for b in "$app" "$dext"; do
    p=$(ls "$b"/embedded.* 2>/dev/null | head -1)
    [ -n "$p" ] || { echo "MISSING a profile in $(basename "$b")"; bad=1; continue; }
    security cms -D -i "$p" > build/profile.plist
    echo "$(basename "$b"): profile '$(plutil -extract Name raw build/profile.plist)' until $(plutil -extract ExpirationDate raw build/profile.plist), $(plutil -extract ProvisionedDevices raw build/profile.plist) device(s)"
done
[ $bad = 0 ] || { echo "not packed: something above is wrong"; exit 1; }
rm -rf build/Payload build/crate-usb.ipa
mkdir -p build/Payload
cp -R "$app" build/Payload/
(cd build && zip -qry crate-usb.ipa Payload)
ls -l build/crate-usb.ipa
