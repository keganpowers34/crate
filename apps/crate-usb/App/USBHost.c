/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

#include "USBHost.h"

#include <IOKit/IOKitLib.h>
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "CrateUSBShared.h"
#include "crate_usbip.h"

enum { MAX_DEVICES = 16, BUFFERS = kCrateUSBPipes * kCrateUSBSlots, TEXT = 4096 };

/* iokit_usbhost_err(0), kUSBHostReturnPipeStalled in the driver's SDK. */
#define USB_STALLED ((IOReturn)0xe0005000)

struct device {
    bool used;
    /* While it is plugged in. Guarded by `lock`, as the maps are. */
    io_connect_t connection;
    uint8_t *maps[BUFFERS];
    pthread_mutex_t lock;
    /* Changed with both locks held, read with either. */
    uint32_t number;
    /* Guarded by the host's lock, but for `entry`, which only the queue uses. */
    uint64_t entry;
    bool attached;
    char text[TEXT];
};

struct usb_host {
    crate_usbip_server *server;
    usb_host_events events;
    IONotificationPortRef port;
    dispatch_queue_t queue;
    io_iterator_t arrivals, departures;
    pthread_mutex_t lock;
    bool listening;
    struct device devices[MAX_DEVICES];
};

static void note(usb_host *h, const char *format, ...) {
    char line[256];
    va_list args;
    va_start(args, format);
    vsnprintf(line, sizeof line, format, args);
    va_end(args);
    if (h->events.log) {
        h->events.log(h->events.context, line);
    }
}

static void changed(usb_host *h) {
    if (h->events.changed) {
        h->events.changed(h->events.context);
    }
}

static struct device *find(usb_host *h, uint32_t number) {
    struct device *found = NULL;
    pthread_mutex_lock(&h->lock);
    for (int i = 0; i < MAX_DEVICES && !found; i++) {
        if (h->devices[i].used && h->devices[i].number == number) {
            found = &h->devices[i];
        }
    }
    pthread_mutex_unlock(&h->lock);
    return found;
}

/* ---------------------------------------------------------------- transfers */

static uint32_t status_of(IOReturn r) {
    switch (r) {
        case kIOReturnSuccess:
        case kIOReturnUnderrun: /* a short read, which is no error */
            return CRATE_USBIP_OK;
        case kIOReturnAborted:
            return CRATE_USBIP_CANCELLED;
        case USB_STALLED:
            return CRATE_USBIP_STALL;
        case kIOReturnNoDevice:
        case kIOReturnNotAttached:
        case kIOReturnOffline:
        case MACH_SEND_INVALID_DEST:
            return CRATE_USBIP_GONE;
        case kIOReturnTimeout:
            return CRATE_USBIP_TIMEOUT;
        case kIOReturnOverrun:
            return CRATE_USBIP_OVERFLOW;
        case kIOReturnNoMemory:
        case kIOReturnNoResources:
            return CRATE_USBIP_NO_MEMORY;
        case kIOReturnBadArgument:
            return CRATE_USBIP_INVALID;
        case kIOReturnNotFound:
        case kIOReturnUnsupported:
            return CRATE_USBIP_UNSUPPORTED;
        default:
            return CRATE_USBIP_IO;
    }
}

/* What the driver sends back with a transfer's end, to find it again. */
struct ticket {
    usb_host *host;
    struct device *device;
    uint64_t id;
    uint32_t buffer;
    bool reads;
};

/* On the queue, one after the other, so a pipe's transfers end in order. */
static void done(void *refcon, IOReturn result, void **args, uint32_t count) {
    struct ticket *t = refcon;
    usb_host *h = t->host;
    uint32_t actual = count >= 2 ? (uint32_t)(uintptr_t)args[1] : 0;
    if (actual > kCrateUSBBufferSize) {
        actual = kCrateUSBBufferSize;
    }
    /* Removed only on this queue, so it stays mapped for as long as this runs. */
    const uint8_t *data = t->reads ? t->device->maps[t->buffer] : NULL;
    uint32_t status = status_of(result);
    if (t->reads && !data) {
        actual = 0;
    }
    crate_usbip_server_complete(h->server, t->id, status, actual ? data : NULL, actual);
    free(t);
}

static uint8_t *map(struct device *d, uint32_t buffer) {
    if (!d->maps[buffer]) {
        mach_vm_address_t address = 0;
        mach_vm_size_t size = 0;
        IOReturn r = IOConnectMapMemory64(d->connection, buffer, mach_task_self(), &address, &size, kIOMapAnywhere);
        if (r != kIOReturnSuccess || size < kCrateUSBBufferSize) {
            return NULL;
        }
        d->maps[buffer] = (uint8_t *)(uintptr_t)address;
    }
    return d->maps[buffer];
}

static void start(void *context, const crate_usbip_transfer *t) {
    usb_host *h = context;
    struct device *d = find(h, t->device);
    IOReturn r = kIOReturnNoDevice;
    struct ticket *ticket = NULL;
    if (d) {
        pthread_mutex_lock(&d->lock);
        /* The place may have been given to another device since. */
        if (d->connection && d->number == t->device) {
            uint32_t buffer = crate_usb_buffer(t->pipe, t->slot);
            uint8_t *bytes = NULL;
            bool fits = t->slot < kCrateUSBSlots && t->length <= kCrateUSBBufferSize;
            ticket = fits ? calloc(1, sizeof *ticket) : NULL;
            r = fits ? kIOReturnNoMemory : kIOReturnBadArgument;
            if (ticket && (bytes = map(d, buffer))) {
                if (t->data) {
                    memcpy(bytes, t->data, t->length);
                }
                uint64_t setup = 0;
                for (int i = 0; i < 8; i++) {
                    setup |= (uint64_t)t->setup[i] << (8 * i);
                }
                *ticket = (struct ticket){
                    .host = h,
                    .device = d,
                    .id = t->id,
                    .buffer = buffer,
                    .reads = t->kind == CRATE_USBIP_READ || (t->kind == CRATE_USBIP_CONTROL && (t->setup[0] & 0x80)),
                };
                uint64_t in[5] = {
                    t->id,
                    (uint64_t)t->kind | (uint64_t)t->pipe << 8 | (uint64_t)t->slot << 16,
                    t->length,
                    setup,
                    (uint64_t)t->value | (uint64_t)t->interface << 8,
                };
                uint64_t reference[kIOAsyncCalloutCount] = {0};
                reference[kIOAsyncCalloutFuncIndex] = (uint64_t)(uintptr_t)done;
                reference[kIOAsyncCalloutRefconIndex] = (uint64_t)(uintptr_t)ticket;
                r = IOConnectCallAsyncScalarMethod(d->connection, kCrateUSBStart, IONotificationPortGetMachPort(h->port),
                                                   reference, kIOAsyncCalloutCount, in, 5, NULL, NULL);
            }
        }
        pthread_mutex_unlock(&d->lock);
    }
    if (r != kIOReturnSuccess) {
        free(ticket);
        crate_usbip_server_complete(h->server, t->id, status_of(r), NULL, 0);
    }
}

static void stop(void *context, uint32_t number, uint8_t pipe) {
    struct device *d = find(context, number);
    if (d) {
        pthread_mutex_lock(&d->lock);
        if (d->connection) {
            uint64_t in = pipe;
            IOConnectCallScalarMethod(d->connection, kCrateUSBAbort, &in, 1, NULL, NULL);
        }
        pthread_mutex_unlock(&d->lock);
    }
}

static void event(void *context, uint32_t event, uint32_t value) {
    usb_host *h = context;
    if (event == CRATE_USBIP_LISTENING || event == CRATE_USBIP_LISTEN_FAILED) {
        pthread_mutex_lock(&h->lock);
        h->listening = event == CRATE_USBIP_LISTENING;
        pthread_mutex_unlock(&h->lock);
        note(h, h->listening ? "serving on 127.0.0.1:%u" : "the port is taken; trying again", value);
    } else {
        struct device *d = find(h, value);
        if (d) {
            pthread_mutex_lock(&h->lock);
            d->attached = event == CRATE_USBIP_ATTACHED;
            pthread_mutex_unlock(&h->lock);
        }
        note(h, event == CRATE_USBIP_ATTACHED ? "Linux has device %u" : "Linux let go of device %u", value);
    }
    changed(h);
}

/* ------------------------------------------------------ devices come and go */

static size_t descriptor(io_connect_t c, uint8_t type, uint8_t index, uint16_t language, uint8_t *out) {
    uint64_t in[3] = {type, index, language};
    size_t size = kCrateUSBDescriptorSize;
    IOReturn r = IOConnectCallMethod(c, kCrateUSBDescriptor, in, 3, NULL, 0, NULL, NULL, out, &size);
    return r == kIOReturnSuccess && size <= kCrateUSBDescriptorSize ? size : 0;
}

struct writer {
    char *at;
    size_t left;
};

static void put(struct writer *w, const char *format, ...) {
    va_list args;
    va_start(args, format);
    int n = vsnprintf(w->at, w->left, format, args);
    va_end(args);
    if (n > 0) {
        size_t used = (size_t)n < w->left ? (size_t)n : w->left - 1;
        w->at += used;
        w->left -= used;
    }
}

/* A string descriptor as ASCII; what isn't becomes a question mark. */
static void put_string(struct writer *w, io_connect_t c, const char *name, uint8_t index) {
    uint8_t b[kCrateUSBDescriptorSize];
    size_t n = index ? descriptor(c, 3, index, 0x0409, b) : 0;
    if (n < 4 || b[1] != 3) {
        return;
    }
    if (n > b[0]) {
        n = b[0];
    }
    put(w, "%s: ", name);
    for (size_t i = 2; i + 1 < n; i += 2) {
        put(w, "%c", b[i + 1] == 0 && b[i] >= 32 && b[i] < 127 ? b[i] : '?');
    }
    put(w, "\n");
}

static void describe(struct device *d, const uint8_t *dev, const uint8_t *conf, size_t length, const char *speed) {
    static const char *const kinds[] = {"control", "isochronous", "bulk", "interrupt"};
    struct writer w = {d->text, sizeof d->text};
    put_string(&w, d->connection, "Product", dev[15]);
    put_string(&w, d->connection, "Manufacturer", dev[14]);
    put_string(&w, d->connection, "Serial number", dev[16]);
    put(&w, "ID %02x%02x:%02x%02x, version %x.%02x, class %02x, %s speed\n", dev[9], dev[8], dev[11], dev[10], dev[13],
        dev[12], dev[4], speed);
    for (size_t at = 0; at + 2 <= length;) {
        const uint8_t *b = conf + at;
        if (b[0] < 2 || at + b[0] > length) {
            break;
        }
        if (b[1] == 4 && b[0] >= 9) {
            put(&w, "Interface %u.%u: class %02x/%02x/%02x\n", b[2], b[3], b[5], b[6], b[7]);
        } else if (b[1] == 5 && b[0] >= 7) {
            put(&w, "  endpoint %02x: %s %s, %u bytes\n", b[2], kinds[b[3] & 3], b[2] & 0x80 ? "in" : "out",
                (b[4] | b[5] << 8) & 0x7ff);
        }
        at += b[0];
    }
}

static void add(usb_host *h, io_service_t service) {
    struct device *d = NULL;
    for (int i = 0; i < MAX_DEVICES && !d; i++) {
        if (!h->devices[i].used) {
            d = &h->devices[i];
        }
    }
    if (!d) {
        note(h, "too many devices");
        return;
    }
    io_connect_t c = IO_OBJECT_NULL;
    IOReturn r = IOServiceOpen(service, mach_task_self(), 0, &c);
    if (r != kIOReturnSuccess) {
        note(h, "opening the driver: 0x%x%s", r, r == kIOReturnNotPermitted ? " (is the app signed with communicates-with-drivers?)" : "");
        return;
    }
    IOConnectSetNotificationPort(c, 0, IONotificationPortGetMachPort(h->port), 0);
    uint64_t info[3] = {0};
    uint32_t count = 3;
    static uint8_t dev[kCrateUSBDescriptorSize], conf[kCrateUSBDescriptorSize]; /* only on the queue */
    r = IOConnectCallScalarMethod(c, kCrateUSBInfo, NULL, 0, info, &count);
    size_t dev_length = 0, conf_length = 0;
    if (r == kIOReturnSuccess && info[0] == CRATE_USB_PROTOCOL) {
        dev_length = descriptor(c, 1, 0, 0, dev);
        /* With several configurations, the first; Linux reads the others itself. */
        conf_length = descriptor(c, 2, 0, 0, conf);
    }
    if (dev_length < 18 || conf_length < 9) {
        note(h, "a device without usable descriptors (0x%x, protocol %llu)", r, info[0]);
        IOServiceClose(c);
        return;
    }
    /* tIOUSBHostConnectionSpeed: full is 1 and low is 2. */
    static const struct {
        uint32_t usbip;
        const char *name;
    } speeds[] = {{CRATE_USBIP_FULL, "?"},  {CRATE_USBIP_FULL, "full"},   {CRATE_USBIP_LOW, "low"},        {CRATE_USBIP_HIGH, "high"},
                  {CRATE_USBIP_SUPER, "super"}, {CRATE_USBIP_SUPER_PLUS, "super+"}, {CRATE_USBIP_SUPER_PLUS, "super+ x2"}};
    size_t speed = info[1] < sizeof speeds / sizeof speeds[0] ? (size_t)info[1] : 0;

    pthread_mutex_lock(&d->lock);
    d->connection = c;
    pthread_mutex_unlock(&d->lock);
    IORegistryEntryGetRegistryEntryID(service, &d->entry);
    d->attached = false;
    describe(d, dev, conf, conf_length, speeds[speed].name);

    /* Linux may import it before its number is in the table: the lock makes
       start() wait until it is. */
    pthread_mutex_lock(&h->lock);
    int n = crate_usbip_server_add(h->server, speeds[speed].usbip, dev, dev_length, conf, conf_length, NULL);
    if (n > 0) {
        pthread_mutex_lock(&d->lock);
        d->number = (uint32_t)n;
        pthread_mutex_unlock(&d->lock);
        d->used = true;
    }
    pthread_mutex_unlock(&h->lock);
    if (n <= 0) {
        note(h, "the server refused the device");
        pthread_mutex_lock(&d->lock);
        d->connection = IO_OBJECT_NULL;
        pthread_mutex_unlock(&d->lock);
        IOServiceClose(c);
        return;
    }
    note(h, "device %d: %02x%02x:%02x%02x plugged in", n, dev[9], dev[8], dev[11], dev[10]);
    changed(h);
}

static void take_away(usb_host *h, struct device *d) {
    note(h, "device %u unplugged", d->number);
    /* The server forgets its transfers, and starts no new ones. */
    crate_usbip_server_remove(h->server, d->number);
    pthread_mutex_lock(&h->lock);
    pthread_mutex_lock(&d->lock);
    d->number = 0;
    pthread_mutex_unlock(&h->lock);
    io_connect_t c = d->connection;
    d->connection = IO_OBJECT_NULL;
    for (uint32_t i = 0; i < BUFFERS; i++) {
        if (d->maps[i]) {
            IOConnectUnmapMemory64(c, i, mach_task_self(), (mach_vm_address_t)(uintptr_t)d->maps[i]);
            d->maps[i] = NULL;
        }
    }
    pthread_mutex_unlock(&d->lock);
    IOServiceClose(c);
    pthread_mutex_lock(&h->lock);
    d->used = false;
    pthread_mutex_unlock(&h->lock);
    changed(h);
}

static void arrived(void *context, io_iterator_t iterator) {
    io_service_t s;
    while ((s = IOIteratorNext(iterator))) {
        add(context, s);
        IOObjectRelease(s);
    }
}

static void departed(void *context, io_iterator_t iterator) {
    usb_host *h = context;
    io_service_t s;
    while ((s = IOIteratorNext(iterator))) {
        uint64_t entry = 0;
        IORegistryEntryGetRegistryEntryID(s, &entry);
        for (int i = 0; i < MAX_DEVICES; i++) {
            if (h->devices[i].used && h->devices[i].entry == entry) {
                take_away(h, &h->devices[i]);
            }
        }
        IOObjectRelease(s);
    }
}

/* ---------------------------------------------------------------------- API */

usb_host *usb_host_start(uint16_t port, const usb_host_events *events, char *error, size_t error_size) {
    usb_host *h = calloc(1, sizeof *h);
    if (!h) {
        snprintf(error, error_size, "no memory");
        return NULL;
    }
    h->events = *events;
    pthread_mutex_init(&h->lock, NULL);
    for (int i = 0; i < MAX_DEVICES; i++) {
        pthread_mutex_init(&h->devices[i].lock, NULL);
    }
    crate_usbip_callbacks callbacks = {
        .size = sizeof callbacks,
        .context = h,
        .max_length = kCrateUSBBufferSize,
        .start = start,
        .abort = stop,
        .event = event,
    };
    if (crate_usbip_slots() > kCrateUSBSlots) {
        snprintf(error, error_size, "the server and the driver don't fit");
        free(h);
        return NULL;
    }
    h->server = crate_usbip_server_new(&callbacks, port, error, error_size);
    if (!h->server) {
        free(h);
        return NULL;
    }
    h->queue = dispatch_queue_create("crate-usb", DISPATCH_QUEUE_SERIAL);
    h->port = IONotificationPortCreate(kIOMainPortDefault);
    IONotificationPortSetDispatchQueue(h->port, h->queue);
    dispatch_async(h->queue, ^{
        /* Each call takes one reference to its dictionary. The first look at an
           iterator also arms it. */
        kern_return_t r = IOServiceAddMatchingNotification(h->port, kIOFirstMatchNotification, IOServiceNameMatching(CRATE_USB_SERVICE),
                                                           arrived, h, &h->arrivals);
        if (r == KERN_SUCCESS) {
            r = IOServiceAddMatchingNotification(h->port, kIOTerminatedNotification, IOServiceNameMatching(CRATE_USB_SERVICE),
                                                 departed, h, &h->departures);
        }
        if (r != KERN_SUCCESS) {
            note(h, "looking for devices: 0x%x", r);
            return;
        }
        departed(h, h->departures);
        arrived(h, h->arrivals);
    });
    return h;
}

bool usb_host_listening(usb_host *h) {
    pthread_mutex_lock(&h->lock);
    bool l = h->listening;
    pthread_mutex_unlock(&h->lock);
    return l;
}

size_t usb_host_count(usb_host *h) {
    size_t n = 0;
    pthread_mutex_lock(&h->lock);
    for (int i = 0; i < MAX_DEVICES; i++) {
        n += h->devices[i].used;
    }
    pthread_mutex_unlock(&h->lock);
    return n;
}

bool usb_host_describe(usb_host *h, size_t n, char *text, size_t size, bool *in_use) {
    bool found = false;
    pthread_mutex_lock(&h->lock);
    for (int i = 0; i < MAX_DEVICES && !found; i++) {
        if (h->devices[i].used && n-- == 0) {
            strlcpy(text, h->devices[i].text, size);
            *in_use = h->devices[i].attached;
            found = true;
        }
    }
    pthread_mutex_unlock(&h->lock);
    return found;
}
