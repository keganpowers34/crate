/* This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/. */

#include <os/log.h>
#include <DriverKit/IOLib.h>
#include <DriverKit/OSCollections.h>
#include <USBDriverKit/USBDriverKit.h>

#include "CrateUSBClient.h"
#include "CrateUSBDriver.h"
#include "CrateUSBShared.h"

#define LOG(fmt, ...) os_log(OS_LOG_DEFAULT, "crate-usb: " fmt, ##__VA_ARGS__)

enum {
    kSlots = kCrateUSBPipes * kCrateUSBSlots,
    kInterfaces = 32,
    /* Linux gives up on a control request after 5 s and cancels it. */
    kControlTimeoutMs = 30000,
};

struct Slot {
    IOBufferMemoryDescriptor* buffer;
    OSAction* done;       /* ours, for the USB stack; its reference is the slot's index */
    OSAction* completion; /* the app's, while a transfer is going on */
    uint64_t tag;
};

struct CrateUSBClient_IVars {
    CrateUSBDriver* driver;
    IOUSBHostDevice* device;
    IOUSBHostInterface* interfaces[kInterfaces];
    uint8_t numbers[kInterfaces];
    uint32_t interfaceCount;
    IOUSBHostPipe* pipes[kCrateUSBPipes];
    Slot slots[kSlots];
    uint32_t cancelling;
    bool stopping;
};

bool CrateUSBClient::init() {
    if (!super::init()) {
        return false;
    }
    ivars = IONewZero(CrateUSBClient_IVars, 1);
    return ivars != nullptr;
}

void CrateUSBClient::free() {
    if (ivars) {
        for (Slot& s : ivars->slots) {
            OSSafeReleaseNULL(s.completion);
            OSSafeReleaseNULL(s.done);
            OSSafeReleaseNULL(s.buffer);
        }
        OSSafeReleaseNULL(ivars->device);
        OSSafeReleaseNULL(ivars->driver);
    }
    IOSafeDeleteNULL(ivars, CrateUSBClient_IVars, 1);
    super::free();
}

kern_return_t IMPL(CrateUSBClient, Start) {
    kern_return_t ret = Start(provider, SUPERDISPATCH);
    if (ret != kIOReturnSuccess) {
        return ret;
    }
    CrateUSBDriver* driver = OSDynamicCast(CrateUSBDriver, provider);
    if (!driver || !driver->Device() || !driver->Claim(this)) {
        Stop(provider, SUPERDISPATCH);
        return driver ? kIOReturnExclusiveAccess : kIOReturnBadArgument;
    }
    ivars->driver = driver;
    driver->retain();
    ivars->device = driver->Device();
    ivars->device->retain();
    ret = OpenInterfaces();
    if (ret != kIOReturnSuccess) {
        LOG("interfaces: 0x%x", ret);
        CloseInterfaces();
        driver->Release(this);
        Stop(provider, SUPERDISPATCH);
    }
    return ret;
}

/* The app closed the connection or ended, or the device is gone. The USB
   stack's callbacks have to be over before this object may go. */
kern_return_t IMPL(CrateUSBClient, Stop) {
    ivars->stopping = true;
    if (ivars->device) {
        Abort(0);
    }
    for (IOUSBHostPipe* p : ivars->pipes) {
        if (p) {
            p->Abort(kIOUSBAbortAsynchronous, kIOReturnAborted, nullptr);
        }
    }
    CloseInterfaces();
    if (ivars->driver) {
        ivars->driver->Release(this);
    }

    ivars->cancelling = 1;
    this->retain();
    provider->retain();
    void (^cancelled)(void) = ^{
        if (--ivars->cancelling == 0) {
            Stop(provider, SUPERDISPATCH);
            provider->release();
            this->release();
        }
    };
    for (Slot& s : ivars->slots) {
        if (s.done) {
            ivars->cancelling++;
            if (s.done->Cancel(cancelled) != kIOReturnSuccess) {
                ivars->cancelling--;
            }
        }
    }
    cancelled();
    return kIOReturnSuccess;
}

/* ------------------------------------------------------- calls from the app */

kern_return_t CrateUSBClient::ExternalMethod(uint64_t selector, IOUserClientMethodArguments* arguments,
                                             const IOUserClientMethodDispatch* dispatch, OSObject* target,
                                             void* reference) {
    if (ivars->stopping || !ivars->device) {
        return kIOReturnOffline;
    }
    switch (selector) {
        case kCrateUSBInfo:
            return Info(arguments);
        case kCrateUSBDescriptor:
            return Descriptor(arguments);
        case kCrateUSBStart:
            return Begin(arguments);
        case kCrateUSBAbort:
            if (!arguments->scalarInput || arguments->scalarInputCount != 1 || arguments->scalarInput[0] > 0xff) {
                return kIOReturnBadArgument;
            }
            return Abort((uint8_t)arguments->scalarInput[0]);
        default:
            return kIOReturnUnsupported;
    }
}

kern_return_t CrateUSBClient::Info(IOUserClientMethodArguments* a) {
    if (!a->scalarOutput || a->scalarOutputCount < 3) {
        return kIOReturnBadArgument;
    }
    uint8_t speed = 0;
    kern_return_t ret = ivars->device->GetSpeed(&speed);
    a->scalarOutput[0] = CRATE_USB_PROTOCOL;
    a->scalarOutput[1] = speed;
    a->scalarOutput[2] = ivars->driver->Configuration();
    a->scalarOutputCount = 3;
    return ret;
}

kern_return_t CrateUSBClient::Descriptor(IOUserClientMethodArguments* a) {
    if (!a->scalarInput || a->scalarInputCount != 3 || a->scalarInput[0] > 0xff || a->scalarInput[1] > 0xff ||
        a->scalarInput[2] > 0xffff || a->structureOutputDescriptor) {
        return kIOReturnBadArgument;
    }
    uint8_t* bytes = IONewZero(uint8_t, kCrateUSBDescriptorSize);
    if (!bytes) {
        return kIOReturnNoMemory;
    }
    uint16_t length = kCrateUSBDescriptorSize;
    kern_return_t ret = ivars->device->CopyDescriptor((uint8_t)a->scalarInput[0], &length, (uint8_t)a->scalarInput[1],
                                                      (uint16_t)a->scalarInput[2], kIOUSBDeviceRequestTypeStandard,
                                                      kIOUSBDeviceRequestRecipientDevice, bytes);
    if (ret == kIOReturnSuccess) {
        uint64_t size = length;
        if (size > kCrateUSBDescriptorSize) {
            size = kCrateUSBDescriptorSize;
        }
        if (size > a->structureOutputMaximumSize) {
            size = a->structureOutputMaximumSize;
        }
        a->structureOutput = OSData::withBytes(bytes, (uint32_t)size);
        ret = a->structureOutput ? kIOReturnSuccess : kIOReturnNoMemory;
    }
    IODelete(bytes, uint8_t, kCrateUSBDescriptorSize);
    return ret;
}

kern_return_t IMPL(CrateUSBClient, CopyClientMemoryForType) {
    if (type >= kSlots || ivars->stopping || !ivars->device) {
        return kIOReturnBadArgument;
    }
    IOBufferMemoryDescriptor* buffer = nullptr;
    kern_return_t ret = Buffer((uint32_t)type, &buffer);
    if (ret != kIOReturnSuccess) {
        return ret;
    }
    buffer->retain();
    *memory = buffer;
    return kIOReturnSuccess;
}

kern_return_t CrateUSBClient::Buffer(uint32_t index, IOBufferMemoryDescriptor** buffer) {
    Slot& s = ivars->slots[index];
    if (!s.buffer) {
        kern_return_t ret = ivars->device->CreateIOBuffer(kIOMemoryDirectionInOut, kCrateUSBBufferSize, &s.buffer);
        if (ret != kIOReturnSuccess) {
            LOG("buffer %u: 0x%x", index, ret);
            s.buffer = nullptr;
            return ret;
        }
        s.buffer->SetLength(kCrateUSBBufferSize);
    }
    *buffer = s.buffer;
    return kIOReturnSuccess;
}

/* ---------------------------------------------------------------- transfers */

kern_return_t CrateUSBClient::Begin(IOUserClientMethodArguments* a) {
    if (!a->completion || !a->scalarInput || a->scalarInputCount != 5) {
        return kIOReturnBadArgument;
    }
    const uint64_t* in = a->scalarInput;
    const uint8_t kind = in[1] & 0xff, pipe = (in[1] >> 8) & 0xff;
    const uint32_t slot = (in[1] >> 16) & 0xff;
    const uint8_t value = in[4] & 0xff, interface = (in[4] >> 8) & 0xff;
    const bool bulk = kind == kCrateUSBRead || kind == kCrateUSBWrite;
    if (slot >= kCrateUSBSlots || (pipe & 0x70) || in[2] > kCrateUSBBufferSize ||
        bulk != ((pipe & 0x0f) != 0) || (!bulk && pipe != 0) ||
        (bulk && (kind == kCrateUSBRead) != ((pipe & 0x80) != 0))) {
        return kIOReturnBadArgument;
    }
    const uint32_t length = (uint32_t)in[2], index = crate_usb_buffer(pipe, slot);
    Slot& s = ivars->slots[index];
    if (s.completion) {
        return kIOReturnBusy;
    }
    IOBufferMemoryDescriptor* buffer = nullptr;
    kern_return_t ret = Buffer(index, &buffer);
    if (ret == kIOReturnSuccess && !s.done) {
        ret = bulk ? CreateActionPipeDone(sizeof(uint32_t), &s.done) : CreateActionControlDone(sizeof(uint32_t), &s.done);
        if (ret == kIOReturnSuccess) {
            *(uint32_t*)s.done->GetReference() = index;
        } else {
            s.done = nullptr;
        }
    }
    if (ret != kIOReturnSuccess) {
        return ret;
    }
    s.tag = in[0];
    s.completion = a->completion;
    s.completion->retain();

    /* From here on, what goes wrong is the transfer's result. */
    bool pending = false;
    switch (kind) {
        case kCrateUSBRead:
        case kCrateUSBWrite: {
            IOUSBHostPipe* p = FindPipe(pipe);
            ret = p ? p->AsyncIO(buffer, length, s.done, 0) : kIOReturnNotFound;
            pending = ret == kIOReturnSuccess;
            break;
        }
        case kCrateUSBControl: {
            uint8_t setup[8];
            for (int i = 0; i < 8; i++) {
                setup[i] = (uint8_t)(in[3] >> (8 * i));
            }
            const uint16_t wLength = (uint16_t)(setup[6] | setup[7] << 8);
            if (wLength > length) {
                ret = kIOReturnBadArgument;
                break;
            }
            ret = ivars->device->AsyncDeviceRequest(ivars->driver, setup[0], setup[1], (uint16_t)(setup[2] | setup[3] << 8),
                                                    (uint16_t)(setup[4] | setup[5] << 8), wLength,
                                                    wLength ? buffer : nullptr, s.done, kControlTimeoutMs);
            pending = ret == kIOReturnSuccess;
            break;
        }
        case kCrateUSBSetConfiguration:
            ret = SelectConfiguration(value);
            break;
        case kCrateUSBSetInterface:
            ret = SelectInterface(interface, value);
            break;
        case kCrateUSBClearHalt: {
            IOUSBHostPipe* p = FindPipe(value);
            ret = p ? p->ClearStall(true) : kIOReturnNotFound;
            break;
        }
        default:
            ret = kIOReturnUnsupported;
    }
    if (!pending) {
        Finish(index, ret, 0);
    }
    return kIOReturnSuccess;
}

void CrateUSBClient::Finish(uint32_t index, IOReturn status, uint32_t actual) {
    Slot& s = ivars->slots[index];
    OSAction* completion = s.completion;
    if (!completion) {
        return;
    }
    s.completion = nullptr;
    if (!ivars->stopping) {
        IOUserClientAsyncArgumentsArray data = {};
        data[0] = s.tag;
        data[1] = actual > kCrateUSBBufferSize ? kCrateUSBBufferSize : actual;
        AsyncCompletion(completion, status, data, 2);
    }
    completion->release();
}

void IMPL(CrateUSBClient, PipeDone) {
    Finish(*(uint32_t*)action->GetReference(), status, actualByteCount);
}

void IMPL(CrateUSBClient, ControlDone) {
    Finish(*(uint32_t*)action->GetReference(), status, bytesTransferred);
}

/* Asynchronous: the aborted transfers complete later, on the queue this runs
   on. The app starts nothing new on the pipe until they have. */
kern_return_t CrateUSBClient::Abort(uint8_t pipe) {
    if (pipe == 0) {
        return ivars->device->AbortDeviceRequests(ivars->driver, kIOUSBAbortAsynchronous, kIOReturnAborted);
    }
    if ((pipe & 0x70) || (pipe & 0x0f) == 0) {
        return kIOReturnBadArgument;
    }
    IOUSBHostPipe* p = ivars->pipes[crate_usb_pipe_index(pipe)];
    return p ? p->Abort(kIOUSBAbortAsynchronous, kIOReturnAborted, nullptr) : kIOReturnSuccess;
}

/* ----------------------------------------------------- interfaces and pipes */

kern_return_t CrateUSBClient::OpenInterfaces() {
    uintptr_t iterator = 0;
    kern_return_t ret = ivars->device->CreateInterfaceIterator(&iterator);
    if (ret != kIOReturnSuccess) {
        return ret;
    }
    while (ivars->interfaceCount < kInterfaces) {
        IOUSBHostInterface* interface = nullptr;
        ret = ivars->device->CopyInterface(iterator, &interface);
        if (ret != kIOReturnSuccess || !interface) {
            break;
        }
        ret = interface->Open(ivars->driver, 0, nullptr);
        if (ret != kIOReturnSuccess) {
            LOG("open interface: 0x%x", ret);
            interface->release();
            break;
        }
        uint8_t number = 0xff;
        const IOUSBConfigurationDescriptor* c = interface->CopyConfigurationDescriptor();
        if (c) {
            const IOUSBInterfaceDescriptor* d = interface->GetInterfaceDescriptor(c);
            if (d) {
                number = d->bInterfaceNumber;
            }
            IOUSBHostFreeDescriptor(c);
        }
        ivars->interfaces[ivars->interfaceCount] = interface;
        ivars->numbers[ivars->interfaceCount] = number;
        ivars->interfaceCount++;
    }
    ivars->device->DestroyInterfaceIterator(iterator);
    /* The end of the list may be told as an error. */
    return ivars->interfaceCount > 0 ? kIOReturnSuccess : ret;
}

void CrateUSBClient::CloseInterfaces() {
    ForgetPipes();
    for (uint32_t i = 0; i < ivars->interfaceCount; i++) {
        ivars->interfaces[i]->Close(ivars->driver, 0);
        OSSafeReleaseNULL(ivars->interfaces[i]);
    }
    ivars->interfaceCount = 0;
}

void CrateUSBClient::ForgetPipes() {
    for (IOUSBHostPipe*& p : ivars->pipes) {
        OSSafeReleaseNULL(p);
    }
}

/* The pipe of whichever interface has the endpoint, as it is set now. */
IOUSBHostPipe* CrateUSBClient::FindPipe(uint8_t address) {
    if ((address & 0x70) || (address & 0x0f) == 0) {
        return nullptr;
    }
    IOUSBHostPipe*& p = ivars->pipes[crate_usb_pipe_index(address)];
    for (uint32_t i = 0; !p && i < ivars->interfaceCount; i++) {
        if (ivars->interfaces[i]->CopyPipe(address, &p) != kIOReturnSuccess) {
            p = nullptr;
        }
    }
    return p;
}

/* Linux sets the configuration every time it finds the device. The one that is
   set already isn't set again, since that would end the interfaces: they go
   back to their first setting instead, as they would. */
kern_return_t CrateUSBClient::SelectConfiguration(uint8_t value) {
    if (value == 0) {
        return kIOReturnSuccess; /* on the way out; nothing would come of it */
    }
    if (value != ivars->driver->Configuration()) {
        CloseInterfaces();
        kern_return_t ret = ivars->driver->Configure(value);
        return ret == kIOReturnSuccess ? OpenInterfaces() : ret;
    }
    ForgetPipes();
    for (uint32_t i = 0; i < ivars->interfaceCount; i++) {
        /* Some devices have one setting and stall the request. */
        kern_return_t ret = ivars->interfaces[i]->SelectAlternateSetting(0);
        if (ret != kIOReturnSuccess) {
            LOG("interface %u back to 0: 0x%x", ivars->numbers[i], ret);
        }
    }
    return kIOReturnSuccess;
}

kern_return_t CrateUSBClient::SelectInterface(uint8_t number, uint8_t alternate) {
    for (uint32_t i = 0; i < ivars->interfaceCount; i++) {
        if (ivars->numbers[i] == number) {
            ForgetPipes();
            return ivars->interfaces[i]->SelectAlternateSetting(alternate);
        }
    }
    return kIOReturnNotFound;
}
