#!/bin/sh
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Builds crate USB for iPad, unsigned: build/crate-usb-unsigned.ipa. It can't
# be installed as it is, see README.md for signing.
#   needs: Xcode with the iOS and DriverKit SDKs, xcodegen, Rust with aarch64-apple-ios
set -eu
cd "$(dirname "$0")"
IPHONEOS_DEPLOYMENT_TARGET=18.0 cargo build --manifest-path ../../Cargo.toml -p crate-usbip --release --target aarch64-apple-ios
xcodegen generate --quiet
xcodebuild -project CrateUSB.xcodeproj -scheme CrateUSB -configuration Release -destination 'generic/platform=iOS' \
    -derivedDataPath build/derived CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY= build
app=build/derived/Build/Products/Release-iphoneos/CrateUSB.app
rm -rf build/Payload build/crate-usb-unsigned.ipa
mkdir -p build/Payload
cp -R "$app" build/Payload/
(cd build && zip -qry crate-usb-unsigned.ipa Payload)
ls -l build/crate-usb-unsigned.ipa
