# crate USB

USB serial adapters (and, later, other devices) of an M-series iPad for Linux
in crate. A small app of its own, so that crate and its disks are not touched.

    adapter -> iPadOS -> Driver/ (USBDriverKit) -> App/USBHost.c -> crates/crate-usbip
            -> 127.0.0.1:3240 = 10.0.2.2:3240 in the guest -> vhci_hcd -> ch341, ftdi_sio, ... -> /dev/ttyUSB0

- `Driver/`: the driver extension. It takes the devices listed in
  `make-info.py` (which writes `Info.plist`) and nothing else, and passes
  transfers through shared buffers. It knows nothing about serial ports.
- `App/`: lists the devices with their descriptors and runs the USB/IP server.
- `Tests/run.sh`: the app's C side against an emulated driver, on a Mac.
- `../../tools/guest-usb/crate-usb.sh`: the part for Ubuntu
  (`sudo sh crate-usb.sh`, `--status`, `--revert`).

What has been run and what has not: the server, the guest's side and
`USBHost.c` are tested against emulated devices. **The driver has only been
compiled. Nothing here has run on an iPad.**

## Building

`./build.sh` makes `build/crate-usb-unsigned.ipa`, to see that it compiles. It
can't be installed, and **iloader and SideStore can't sign it**: they look for
extensions in `PlugIns` (iloader also in `Extensions`), a driver is in
`SystemExtensions`, so it would get neither its profile nor its entitlements.

## Signing (once a year)

Needs the paid developer account that signs crate. The DriverKit entitlements
it uses are the development variants, which every paid account has without
asking Apple ("How to sign a DEXT", developer.apple.com/forums/thread/809202).

1. On the Mac, Xcode > Settings > Accounts > + > sign in.
2. In Terminal, in this folder: `./sign.sh TEAMID` (the Team ID is under
   developer.apple.com > Account > Membership details). Xcode registers both
   App IDs, their capabilities and both profiles; the script then checks the
   entitlements and makes `build/crate-usb.ipa`.

The iPad has to be registered in the account (Devices). It is if iloader has
installed crate on it with this account.

**Never revoke a certificate on the way**, whatever offers it: crate is signed
with one of them and would stop opening.

If Xcode's automatic signing fails, by hand on developer.apple.com >
Certificates, Identifiers & Profiles:

| | App | Driver |
|---|---|---|
| Identifiers > + > App IDs, explicit | `io.github.keganpowers34.crateusb` | `io.github.keganpowers34.crateusb.driver` |
| Capabilities | DriverKit Communicates with Drivers | DriverKit (development), DriverKit USB Transport (development) |
| Profiles > + > Development | iOS App Development | DriverKit Development |
| in both profiles | the Mac's Apple Development certificate, the iPad | the same |

Then choose the two profiles in Xcode under Signing & Capabilities. The
driver's USB entitlement has to stay `idVendor` = the text `*`, without
`idProduct`: anything else doesn't match the development profile.

## Installing

The IPA is signed already, so it must not go through iloader's or SideStore's
"install". From a PC with the iPad on a cable (Windows: Python and Apple's
Devices app or iTunes):

    pip install pymobiledevice3
    pymobiledevice3 apps install crate-usb.ipa

`--mobdev2` does the same over Wi-Fi for an iPad that was paired by cable
before. A web page can do it too (`itms-services://` with a manifest), but only
over https with a certificate the iPad trusts.

Then on the iPad: open crate USB once, plug the adapter in, and allow the
driver in Settings > General > Drivers (or Settings > crate USB > Drivers).

## Using it

1. In Ubuntu, once: `sudo sh crate-usb.sh`.
2. Open crate USB and keep it beside crate (Split View or Stage Manager), or
   turn on "Keep serving in the background". iPadOS suspends an app that can't
   be seen, and Linux's reads then wait until it is back.
3. Plug the adapter in: `/dev/ttyUSB0` (or `/dev/ttyACM0`), usable without sudo.

## Which devices

A driver that names a vendor and a product wins over iPadOS's own, more
general ones (Apple's QA1076; DTS in forums/thread/826070: "your driver can
basically match against anything"). So the list says exactly what is taken
from iPadOS: CH340 and its relatives, FTDI, CP210x, PL2303, Cisco's console
port, some radios and microcontrollers. Keyboards, storage, audio, cameras and
network adapters are not on it and stay with iPadOS. A line in `make-info.py`
adds a device; the ids are in the app's list, or in `lsusb` on any computer.

Isochronous transfers (webcams, sound cards) exist in USBDriverKit
(`IOUSBHostPipe::IsochIO`) but not yet here: the server refuses them.

## Putting it into crate later

Leave the driver in this app, and let crate itself talk to it: crate then needs
only the entitlement `com.apple.developer.driverkit.communicates-with-drivers`
(in its IPA, and turned on for its App ID in the portal), `USBHost.c` and
`crate-usbip`. The server then lives in the app that runs the VM, and nothing
has to stay open beside it. The driver accepts apps of its own team.

crate keeps its bundle id, its team and its way of being installed, and that is
what keeps the Ubuntu disk: iPadOS ties an app's data to the bundle id as it is
installed (iloader adds the team: `com.amendez.crate.TEAMID`) and lets only the
same team update it. Another id would be a second, empty crate; another team
could only be installed after deleting the app, and the disk with it.

With the driver inside crate, every install of crate would have to be signed as
above under exactly that installed id, and iloader or SideStore must never
re-sign it again.
