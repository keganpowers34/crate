/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

/*
 * A USB/IP server for an app that has real USB devices: a Linux guest attaches
 * them over TCP (127.0.0.1 only; 10.0.2.2 from inside crate's network).
 *
 * The app adds a device with its descriptors, and gets the guest's transfers
 * through callbacks. Callbacks come on the server's threads, several at a time
 * for different pipes, in order for one pipe. They must not block for long and
 * must not call crate_usbip_server_free. Every other function may be called
 * from any thread, also from a callback.
 */
#ifndef CRATE_USBIP_H
#define CRATE_USBIP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct crate_usbip_server crate_usbip_server;

/* The port that USB/IP has by default. */
#define CRATE_USBIP_PORT 3240

typedef enum crate_usbip_speed {
    CRATE_USBIP_LOW = 1,
    CRATE_USBIP_FULL = 2,
    CRATE_USBIP_HIGH = 3,
    CRATE_USBIP_SUPER = 5,
    CRATE_USBIP_SUPER_PLUS = 6,
} crate_usbip_speed;

typedef enum crate_usbip_kind {
    CRATE_USBIP_CONTROL = 0,       /* setup; reads `length` bytes or writes `data` */
    CRATE_USBIP_SET_CONFIGURATION, /* value */
    CRATE_USBIP_SET_INTERFACE,     /* interface, value = alternate setting */
    CRATE_USBIP_CLEAR_HALT,        /* value = endpoint address */
    CRATE_USBIP_READ,              /* bulk or interrupt, up to `length` bytes from `pipe` */
    CRATE_USBIP_WRITE,             /* bulk or interrupt, `data` to `pipe`; may be empty */
} crate_usbip_kind;

typedef enum crate_usbip_status {
    CRATE_USBIP_OK = 0,
    CRATE_USBIP_CANCELLED, /* ended by an abort */
    CRATE_USBIP_STALL,
    CRATE_USBIP_GONE,
    CRATE_USBIP_TIMEOUT,
    CRATE_USBIP_OVERFLOW,
    CRATE_USBIP_NO_MEMORY,
    CRATE_USBIP_INVALID,
    CRATE_USBIP_UNSUPPORTED,
    CRATE_USBIP_IO,
} crate_usbip_status;

typedef enum crate_usbip_event {
    CRATE_USBIP_LISTENING = 0, /* value = port */
    CRATE_USBIP_LISTEN_FAILED, /* the server goes on trying */
    CRATE_USBIP_ATTACHED,      /* value = device */
    CRATE_USBIP_DETACHED,      /* value = device */
} crate_usbip_event;

typedef struct crate_usbip_transfer {
    uint64_t id;     /* for crate_usbip_server_complete */
    uint32_t device; /* from crate_usbip_server_add */
    uint32_t kind;   /* crate_usbip_kind */
    /* Below crate_usbip_slots(); no two unfinished transfers of a pipe have
       the same, so a buffer can be kept for each. */
    uint32_t slot;
    uint32_t length;     /* of data, or how much may be read; at most max_length */
    const uint8_t *data; /* until the callback returns; NULL if there is none */
    uint8_t setup[8];    /* as USB has it, wLength never more than `length` for a write */
    uint8_t pipe;        /* endpoint address, bit 7 set for reads; 0 for control */
    uint8_t value;
    uint8_t interface;
} crate_usbip_transfer;

typedef struct crate_usbip_callbacks {
    size_t size; /* sizeof(crate_usbip_callbacks) */
    void *context;
    /* The longest bulk or interrupt transfer the app takes; longer ones come
       in pieces. A multiple of 1024. */
    uint32_t max_length;
    /* Start a transfer and return. Every one must be completed, exactly once,
       from any thread, or from inside the call; those of one pipe in the
       order they end, by one thread at a time, or the guest gets data out of
       order. */
    void (*start)(void *context, const crate_usbip_transfer *transfer);
    /* End everything started on a pipe with CRATE_USBIP_CANCELLED. Must not
       end what is started after it returned. */
    void (*abort)(void *context, uint32_t device, uint8_t pipe);
    /* May be NULL. */
    void (*event)(void *context, uint32_t event, uint32_t value);
} crate_usbip_callbacks;

/* Starts listening on 127.0.0.1:port (0: any free port). NULL on failure, with
   the reason in `error` if there is room for it. */
crate_usbip_server *crate_usbip_server_new(const crate_usbip_callbacks *callbacks, uint16_t port,
                                           char *error, size_t error_size);

/* Unplugs everything and stops; when it returns no callback runs any more. */
void crate_usbip_server_free(crate_usbip_server *server);

uint16_t crate_usbip_server_port(const crate_usbip_server *server);

/* Plugs a device in: its device descriptor (18 bytes) and the whole
   configuration descriptor that is active. Returns its number, or -1. `busid`
   may be NULL, or has room for 32 bytes. */
int crate_usbip_server_add(crate_usbip_server *server, uint32_t speed, const uint8_t *device,
                           size_t device_length, const uint8_t *configuration,
                           size_t configuration_length, char *busid);

/* Unplugs a device: the guest loses it, and its transfers need no completion. */
void crate_usbip_server_remove(crate_usbip_server *server, uint32_t device);

/* Takes a device away from the guest, which may attach it again. */
void crate_usbip_server_disconnect(crate_usbip_server *server, uint32_t device);

/* Ends a transfer. `actual` is how much was read or written; `data` is what
   was read (copied), or NULL. Unknown ids are ignored. */
void crate_usbip_server_complete(crate_usbip_server *server, uint64_t id, uint32_t status,
                                 const uint8_t *data, uint32_t actual);

uint32_t crate_usbip_slots(void);
const char *crate_usbip_status_name(uint32_t status);

#ifdef __cplusplus
}
#endif

#endif
