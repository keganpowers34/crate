/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

#include <os/log.h>
#include <DriverKit/IOLib.h>
#include <DriverKit/IOUserClient.h>
#include <DriverKit/OSCollections.h>
#include <USBDriverKit/USBDriverKit.h>

#include "CrateUSBDriver.h"

#define LOG(fmt, ...) os_log(OS_LOG_DEFAULT, "crate-usb: " fmt, ##__VA_ARGS__)

struct CrateUSBDriver_IVars {
    IOUSBHostDevice* device;
    IOService* client; /* not retained, only compared */
    uint8_t configuration;
    bool open;
};

bool CrateUSBDriver::init() {
    if (!super::init()) {
        return false;
    }
    ivars = IONewZero(CrateUSBDriver_IVars, 1);
    return ivars != nullptr;
}

void CrateUSBDriver::free() {
    if (ivars) {
        OSSafeReleaseNULL(ivars->device);
    }
    IOSafeDeleteNULL(ivars, CrateUSBDriver_IVars, 1);
    super::free();
}

kern_return_t IMPL(CrateUSBDriver, Start) {
    kern_return_t ret = Start(provider, SUPERDISPATCH);
    if (ret != kIOReturnSuccess) {
        return ret;
    }
    ivars->device = OSDynamicCast(IOUSBHostDevice, provider);
    if (!ivars->device) {
        LOG("the provider is no USB device");
        Stop(provider, SUPERDISPATCH);
        return kIOReturnNoDevice;
    }
    ivars->device->retain();
    ret = ivars->device->Open(this, 0, 0);
    if (ret != kIOReturnSuccess) {
        LOG("open: 0x%x", ret);
        Stop(provider, SUPERDISPATCH);
        return ret;
    }
    ivars->open = true;
    /* The first configuration, with its interfaces kept from other drivers. */
    const IOUSBConfigurationDescriptor* c = ivars->device->CopyConfigurationDescriptor((uint8_t)0);
    if (c) {
        ret = Configure(c->bConfigurationValue);
        IOUSBHostFreeDescriptor(c);
    } else {
        ret = kIOReturnNoResources;
    }
    if (ret != kIOReturnSuccess) {
        LOG("configure: 0x%x", ret);
        ivars->device->Close(this, 0);
        ivars->open = false;
        Stop(provider, SUPERDISPATCH);
        return ret;
    }
    LOG("started");
    return RegisterService();
}

kern_return_t IMPL(CrateUSBDriver, Stop) {
    if (ivars->open) {
        ivars->open = false;
        ivars->device->Close(this, 0);
    }
    LOG("stopped");
    return Stop(provider, SUPERDISPATCH);
}

kern_return_t IMPL(CrateUSBDriver, NewUserClient) {
    IOService* client = nullptr;
    kern_return_t ret = Create(this, "UserClientProperties", &client);
    if (ret != kIOReturnSuccess) {
        LOG("user client: 0x%x", ret);
        return ret;
    }
    *userClient = OSDynamicCast(IOUserClient, client);
    if (!*userClient) {
        client->release();
        return kIOReturnError;
    }
    return kIOReturnSuccess;
}

IOUSBHostDevice* CrateUSBDriver::Device() {
    return ivars->device;
}

uint8_t CrateUSBDriver::Configuration() {
    return ivars->configuration;
}

kern_return_t CrateUSBDriver::Configure(uint8_t value) {
    kern_return_t ret = ivars->device->SetConfiguration(value, false);
    if (ret == kIOReturnSuccess) {
        ivars->configuration = value;
    }
    return ret;
}

bool CrateUSBDriver::Claim(IOService* client) {
    if (ivars->client && ivars->client != client) {
        return false;
    }
    ivars->client = client;
    return true;
}

void CrateUSBDriver::Release(IOService* client) {
    if (ivars->client == client) {
        ivars->client = nullptr;
    }
}
