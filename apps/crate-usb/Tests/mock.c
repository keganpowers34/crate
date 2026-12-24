/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

/*
 * Runs USBHost.c and the server on a Mac without a driver: the few IOKit
 * functions they use are defined here instead, on top of an emulated serial
 * port whose output comes back. test.py is the guest. It reports what the app
 * must never do to the driver as "VIOLATION".
 */
#include <IOKit/IOKitLib.h>
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../App/USBHost.h"
#include "../Shared/CrateUSBShared.h"

#define BUFFERS (kCrateUSBPipes * kCrateUSBSlots)
#define VIOLATION(...) (printf("VIOLATION " __VA_ARGS__), printf("\n"), fflush(stdout))

static const uint8_t device_descriptor[18] = {18, 1, 0, 2, 0xef, 2, 1, 64, 0x83, 0x04, 0x40, 0x57, 0, 2, 1, 2, 3, 1};
static const uint8_t configuration[] = {
    9, 2, 62, 0, 2, 1, 0, 0x80, 50, 9, 4, 0, 0, 1, 2, 2, 1, 0, 5, 0x24, 0, 0x10, 1, 4, 0x24, 2, 2, 5, 0x24, 6, 0, 1,
    7, 5, 0x83, 3, 8, 0, 16, 9, 4, 1, 0, 2, 10, 0, 0, 0, 7, 5, 0x01, 2, 64, 0, 0, 7, 5, 0x82, 2, 64, 0, 0};

struct pending {
    bool busy;
    uint64_t tag, function, refcon;
    uint32_t length, order;
    uint8_t setup;
};

const mach_port_t kIOMainPortDefault = 0;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static dispatch_queue_t queue;
static IOServiceMatchingCallback found, lost;
static void *context;
static uint32_t service, plugged, notified[2], order; /* the service's number is also its connection's */
static uint8_t *buffers[BUFFERS];
static struct pending pending[BUFFERS];
static uint8_t held[1 << 20];
static size_t held_length;

/* Ends a transfer, as a message on the app's queue. With the lock held. */
static void finish(uint32_t b, IOReturn status, uint64_t actual) {
    struct pending p = pending[b];
    pending[b].busy = false;
    uint32_t of = service;
    dispatch_async(queue, ^{
        pthread_mutex_lock(&lock);
        bool there = plugged == of;
        pthread_mutex_unlock(&lock);
        if (there) {
            void *args[2] = {(void *)(uintptr_t)p.tag, (void *)(uintptr_t)actual};
            ((IOAsyncCallback)(uintptr_t)p.function)((void *)(uintptr_t)p.refcon, status, args, 2);
        }
    });
}

/* What was written goes to the oldest read. */
static void echo(void) {
    for (;;) {
        int oldest = -1;
        for (uint32_t s = 0; s < kCrateUSBSlots; s++) {
            uint32_t b = crate_usb_buffer(0x82, s);
            if (pending[b].busy && (oldest < 0 || pending[b].order < pending[oldest].order)) {
                oldest = (int)b;
            }
        }
        if (oldest < 0 || held_length == 0) {
            return;
        }
        size_t n = held_length < pending[oldest].length ? held_length : pending[oldest].length;
        memcpy(buffers[oldest], held, n);
        memmove(held, held + n, held_length - n);
        held_length -= n;
        finish((uint32_t)oldest, kIOReturnSuccess, n);
    }
}

kern_return_t IOConnectCallAsyncScalarMethod(mach_port_t c, uint32_t selector, mach_port_t port, uint64_t *reference,
                                             uint32_t count, const uint64_t *in, uint32_t in_count, uint64_t *out,
                                             uint32_t *out_count) {
    pthread_mutex_lock(&lock);
    if (c != plugged || !plugged) {
        pthread_mutex_unlock(&lock);
        return MACH_SEND_INVALID_DEST;
    }
    uint32_t kind = in[1] & 0xff, slot = (in[1] >> 16) & 0xff;
    uint8_t pipe = (in[1] >> 8) & 0xff;
    uint32_t b = crate_usb_buffer(pipe, slot);
    if (selector != kCrateUSBStart || in_count != 5 || slot >= kCrateUSBSlots || in[2] > kCrateUSBBufferSize || !buffers[b]) {
        VIOLATION("start: selector %u, %u inputs, pipe %02x, slot %u, length %llu", selector, in_count, pipe, slot, in[2]);
    }
    if (pending[b].busy) {
        VIOLATION("pipe %02x, slot %u is busy", pipe, slot);
    }
    pending[b] = (struct pending){true, in[0], reference[kIOAsyncCalloutFuncIndex], reference[kIOAsyncCalloutRefconIndex],
                                  (uint32_t)in[2], ++order, (uint8_t)in[3]};
    if (kind == kCrateUSBControl && (in[3] & 0xff) == 0x80) {
        const uint8_t *d = (in[3] >> 24 & 0xff) == 1 ? device_descriptor : configuration;
        size_t size = d == configuration ? sizeof configuration : sizeof device_descriptor;
        size = size < in[2] ? size : in[2];
        memcpy(buffers[b], d, size);
        finish(b, kIOReturnSuccess, size);
    } else if (kind == kCrateUSBControl && (in[3] & 0xff) == 0xc0) {
        finish(b, (IOReturn)0xe0005000, 0); /* a stall */
    } else if (kind == kCrateUSBWrite) {
        if (held_length + in[2] <= sizeof held) {
            memcpy(held + held_length, buffers[b], in[2]);
            held_length += in[2];
        }
        finish(b, kIOReturnSuccess, in[2]);
        echo();
    } else if (kind == kCrateUSBRead) {
        echo();
    } else {
        finish(b, kIOReturnSuccess, kind == kCrateUSBControl ? in[2] : 0);
    }
    pthread_mutex_unlock(&lock);
    return kIOReturnSuccess;
}

kern_return_t IOConnectCallScalarMethod(mach_port_t c, uint32_t selector, const uint64_t *in, uint32_t in_count,
                                        uint64_t *out, uint32_t *out_count) {
    pthread_mutex_lock(&lock);
    if (selector == kCrateUSBInfo) {
        out[0] = CRATE_USB_PROTOCOL;
        out[1] = 1;
        out[2] = 1;
        *out_count = 3;
    } else if (selector == kCrateUSBAbort) {
        for (uint32_t s = 0; s < kCrateUSBSlots; s++) {
            uint32_t b = crate_usb_buffer((uint8_t)in[0], s);
            if (pending[b].busy) {
                finish(b, kIOReturnAborted, 0);
            }
        }
    }
    pthread_mutex_unlock(&lock);
    return kIOReturnSuccess;
}

kern_return_t IOConnectCallMethod(mach_port_t c, uint32_t selector, const uint64_t *in, uint32_t in_count, const void *in_struct,
                                  size_t in_size, uint64_t *out, uint32_t *out_count, void *out_struct, size_t *out_size) {
    static const uint8_t name[] = {10, 3, 'M', 0, 'o', 0, 'c', 0, 'k', 0};
    const uint8_t *d = in[0] == 1 ? device_descriptor : in[0] == 2 ? configuration : name;
    size_t n = in[0] == 1 ? sizeof device_descriptor : in[0] == 2 ? sizeof configuration : sizeof name;
    memcpy(out_struct, d, n);
    *out_size = n;
    return kIOReturnSuccess;
}

kern_return_t IOConnectMapMemory64(io_connect_t c, uint32_t type, task_port_t task, mach_vm_address_t *at, mach_vm_size_t *size,
                                   IOOptionBits options) {
    if (type >= BUFFERS) {
        VIOLATION("mapping buffer %u", type);
        return kIOReturnBadArgument;
    }
    pthread_mutex_lock(&lock);
    buffers[type] = calloc(1, kCrateUSBBufferSize);
    *at = (mach_vm_address_t)(uintptr_t)buffers[type];
    *size = kCrateUSBBufferSize;
    pthread_mutex_unlock(&lock);
    return kIOReturnSuccess;
}

kern_return_t IOConnectUnmapMemory64(io_connect_t c, uint32_t type, task_port_t task, mach_vm_address_t at) {
    pthread_mutex_lock(&lock);
    memset(buffers[type], 0xdd, kCrateUSBBufferSize);
    free(buffers[type]);
    buffers[type] = NULL;
    pthread_mutex_unlock(&lock);
    return kIOReturnSuccess;
}

/* The iterators: 1 finds the new service once, 2 the lost one. */
io_object_t IOIteratorNext(io_iterator_t i) {
    pthread_mutex_lock(&lock);
    uint32_t s = notified[i - 1];
    notified[i - 1] = 0;
    pthread_mutex_unlock(&lock);
    return s;
}

kern_return_t IOServiceAddMatchingNotification(IONotificationPortRef port, const io_name_t type, CFDictionaryRef matching,
                                               IOServiceMatchingCallback callback, void *refcon, io_iterator_t *iterator) {
    bool terminated = strcmp(type, kIOTerminatedNotification) == 0;
    *(terminated ? &lost : &found) = callback;
    context = refcon;
    *iterator = terminated ? 2 : 1;
    return kIOReturnSuccess;
}

kern_return_t IORegistryEntryGetRegistryEntryID(io_registry_entry_t e, uint64_t *id) {
    *id = e;
    return kIOReturnSuccess;
}

kern_return_t IOServiceOpen(io_service_t s, task_port_t task, uint32_t type, io_connect_t *c) {
    *c = s;
    return kIOReturnSuccess;
}

kern_return_t IOServiceClose(io_connect_t c) { return kIOReturnSuccess; }
kern_return_t IOObjectRelease(io_object_t o) { return kIOReturnSuccess; }
kern_return_t IOConnectSetNotificationPort(io_connect_t c, uint32_t t, mach_port_t p, uintptr_t r) { return kIOReturnSuccess; }
CFMutableDictionaryRef IOServiceNameMatching(const char *name) { return NULL; }
IONotificationPortRef IONotificationPortCreate(mach_port_t p) { return (IONotificationPortRef)&lock; }
mach_port_t IONotificationPortGetMachPort(IONotificationPortRef p) { return 1; }
void IONotificationPortSetDispatchQueue(IONotificationPortRef p, dispatch_queue_t q) { queue = q; }

static void on_log(void *c, const char *line) {
    printf("log: %s\n", line);
    fflush(stdout);
}

int main(void) {
    char error[200] = "", line[64], text[4096];
    usb_host_events events = {.log = on_log};
    usb_host *host = usb_host_start(13240, &events, error, sizeof error);
    if (!host) {
        printf("%s\n", error);
        return 1;
    }
    while (fgets(line, sizeof line, stdin)) {
        if (strncmp(line, "plug", 4) == 0) {
            pthread_mutex_lock(&lock);
            memset(pending, 0, sizeof pending);
            held_length = 0;
            plugged = notified[0] = ++service;
            pthread_mutex_unlock(&lock);
            dispatch_async(queue, ^{ found(context, 1); });
        } else if (strncmp(line, "unplug", 6) == 0) {
            pthread_mutex_lock(&lock);
            notified[1] = plugged;
            plugged = 0;
            pthread_mutex_unlock(&lock);
            dispatch_async(queue, ^{ lost(context, 2); });
        } else if (strncmp(line, "show", 4) == 0) {
            bool in_use = false;
            size_t n = usb_host_count(host);
            printf("%zu devices\n", n);
            for (size_t i = 0; usb_host_describe(host, i, text, sizeof text, &in_use); i++) {
                printf("in use: %d\n%s", in_use, text);
            }
            fflush(stdout);
        }
    }
    return 0;
}
