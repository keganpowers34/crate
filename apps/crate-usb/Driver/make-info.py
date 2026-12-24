#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Writes Info.plist: which USB devices the driver asks iPadOS for.

One personality for each vendor and product, the most specific match but one
(Apple's QA1076), so it wins over iPadOS's own serial drivers. Everything else
(keyboards, storage, audio, network) is never asked for, and stays iPadOS's.
To add a device, add a line and run this again."""
import os
import plistlib

ANY = "*"  # every product of a vendor
DEVICES = [
    ("CH340", 0x1A86, [0x7523, 0x7522, 0x5523, 0xE523]),
    ("CH340-other", 0x4348, [0x5523]),
    ("CH34x-CDC", 0x1A86, [0x55D2, 0x55D3, 0x55D4, 0x55D5]),
    ("FTDI", 0x0403, [0x6001, 0x6010, 0x6011, 0x6014, 0x6015]),
    ("CP210x", 0x10C4, [0xEA60, 0xEA61, 0xEA63, 0xEA70, 0xEA71]),
    ("PL2303", 0x067B, [0x2303, 0x2304, 0x23A3, 0x23B3, 0x23C3, 0x23D3, 0x23E3, 0x23F3]),
    ("Cisco-console", 0x05A6, [0x0009]),
    ("RT-Systems-radio-cable", 0x2100, [ANY]),
    ("Uniden-scanner", 0x1965, [ANY]),
    ("STM32-serial", 0x0483, [0x5740]),
    ("RP2040-serial", 0x2E8A, [0x0005, 0x000A]),
    ("ESP32-serial", 0x303A, [0x1001]),
]


def personality(vendor, product):
    return {
        "CFBundleIdentifier": "$(PRODUCT_BUNDLE_IDENTIFIER)",
        "CFBundleIdentifierKernel": "com.apple.kpi.iokit",
        "IOClass": "IOUserService",
        "IOProviderClass": "IOUSBHostDevice",
        "IOUserClass": "CrateUSBDriver",
        "IOUserServerName": "$(PRODUCT_BUNDLE_IDENTIFIER)",
        "idVendor": vendor,
        "idProduct": product,
        "UserClientProperties": {"IOClass": "IOUserUserClient", "IOUserClass": "CrateUSBClient"},
    }


info = {
    "CFBundleDevelopmentRegion": "$(DEVELOPMENT_LANGUAGE)",
    "CFBundleExecutable": "$(EXECUTABLE_NAME)",
    "CFBundleIdentifier": "$(PRODUCT_BUNDLE_IDENTIFIER)",
    "CFBundleInfoDictionaryVersion": "6.0",
    "CFBundleName": "$(PRODUCT_NAME)",
    "CFBundlePackageType": "$(PRODUCT_BUNDLE_PACKAGE_TYPE)",
    "CFBundleShortVersionString": "$(MARKETING_VERSION)",
    "CFBundleVersion": "$(CURRENT_PROJECT_VERSION)",
    "OSBundleUsageDescription": "Hands USB serial adapters to Linux in crate.",
    "IOKitPersonalities": {
        f"{name}-{p if p == ANY else format(p, '04x')}".replace(ANY, "any"): personality(vendor, p)
        for name, vendor, products in DEVICES
        for p in products
    },
}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Info.plist"), "wb") as f:
    plistlib.dump(info, f, sort_keys=False)
print(len(info["IOKitPersonalities"]), "personalities")
