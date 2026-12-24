/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

/* What the app and the driver say to each other through the user client. */
#ifndef CRATE_USB_SHARED_H
#define CRATE_USB_SHARED_H

#include <stdint.h>

#define CRATE_USB_PROTOCOL 1

/* The driver's class, by which the app finds it. */
#define CRATE_USB_SERVICE "CrateUSBDriver"

/* IOConnect selectors. */
enum {
    /* out: protocol, speed (tIOUSBHostConnectionSpeed), configuration value */
    kCrateUSBInfo = 0,
    /* in: type, index, language; out: the descriptor, up to 4096 bytes */
    kCrateUSBDescriptor,
    /* Asynchronous. in: tag, kind | pipe << 8 | slot << 16, length, setup
       (its 8 bytes, the first lowest), value | interface << 8.
       Completes with: tag, actual length. */
    kCrateUSBStart,
    /* in: pipe */
    kCrateUSBAbort
};

/* The same numbers as crate_usbip_kind. */
enum {
    kCrateUSBControl = 0,
    kCrateUSBSetConfiguration,
    kCrateUSBSetInterface,
    kCrateUSBClearHalt,
    kCrateUSBRead,
    kCrateUSBWrite
};

/* A buffer is shared for each slot of each pipe: IOConnectMapMemory64 with
   crate_usb_buffer(pipe, slot) as the type. Pipe 0 is the control endpoint. */
enum {
    kCrateUSBPipes = 32,
    kCrateUSBSlots = 4,
    kCrateUSBBufferSize = 65536,
    kCrateUSBDescriptorSize = 4096
};

static inline uint32_t crate_usb_pipe_index(uint8_t pipe) {
    return (pipe & 0x0fu) | (pipe & 0x80u) >> 3;
}

static inline uint32_t crate_usb_buffer(uint8_t pipe, uint32_t slot) {
    return crate_usb_pipe_index(pipe) * kCrateUSBSlots + slot;
}

#endif
