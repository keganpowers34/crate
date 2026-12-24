/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

/*
 * Between the driver (Driver/) and the USB/IP server (crate-usbip): finds the
 * devices the driver has taken, gives them to the server, and moves the
 * guest's transfers.
 */
#ifndef USB_HOST_H
#define USB_HOST_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct usb_host usb_host;

typedef struct usb_host_events {
    void *context;
    /* Something in usb_host_describe changed. On any thread. */
    void (*changed)(void *context);
    /* One line for the log. On any thread. */
    void (*log)(void *context, const char *line);
} usb_host_events;

/* Starts looking for devices, and the server on 127.0.0.1:port. NULL on
   failure, with the reason in `error`. It lives until the app ends. */
usb_host *usb_host_start(uint16_t port, const usb_host_events *events, char *error, size_t error_size);

/* Whether the server listens now. */
bool usb_host_listening(usb_host *host);

/* The devices: how many there are, and the text about the n-th one (its names,
   ids, interfaces and endpoints; whether Linux has it). */
size_t usb_host_count(usb_host *host);
bool usb_host_describe(usb_host *host, size_t n, char *text, size_t size, bool *in_use);

#endif
