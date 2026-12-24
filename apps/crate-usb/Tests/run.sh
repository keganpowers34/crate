#!/bin/sh
# The app's C side against an emulated driver, on a Mac, with the sanitizers.
set -eu
cd "$(dirname "$0")/.."
host=$(rustc -vV | sed -n 's/^host: //p')
cargo build -q --manifest-path ../../Cargo.toml -p crate-usbip --release --target "$host"
mkdir -p build
for san in address,undefined thread; do
    clang -g -fsanitize=$san -Wall -I Shared -I ../../crates/crate-usbip/include App/USBHost.c Tests/mock.c \
        "../../target/$host/release/libcrate_usbip.a" -framework CoreFoundation -o build/mock
    echo "== $san"
    python3 Tests/test.py build/mock
done
