// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Guest RAM as an anonymous private mapping: pages cost nothing until the
//! guest touches them, and pages a balloon reports free go back to the host.
//!
//! Giving pages back: Linux drops them with `MADV_DONTNEED` (the next touch
//! maps a zero page). On Darwin `MADV_DONTNEED` only deactivates pages and
//! leaves them in the task's footprint, which is what jetsam kills iOS apps
//! by; `MADV_FREE_REUSABLE` takes them out of it at once (the kernel frees
//! them when it likes; until then a touch may find the old bytes). That is
//! what libmalloc and WebKit use for freed memory. A guest never relies on
//! what a free page held, so either outcome is fine. When the guest uses a
//! page again it simply writes it, with no `MADV_FREE_REUSE` (crate never
//! hears of the reuse). Measured on macOS 15 (XNU 11417, x86_64): DONTNEED
//! leaves a touched 512 MiB in the footprint, FREE_REUSABLE takes it to 0;
//! pages rewritten afterwards keep their new contents under real memory
//! pressure (1 GiB, 0 of 262144 pages lost, while every untouched reusable
//! page was reclaimed), and count in the footprint again once the kernel
//! has paged them, so the accounting catches up rather than drifting.

use crate_core::memory::RamBlock;
use crate_core::{Error, Result};

pub struct AnonymousRam {
    ptr: *mut u8,
    len: usize,
    page: usize,
    /// The first madvise failure is logged, not every one.
    warned: std::sync::atomic::AtomicBool,
}

// SAFETY: the mapping belongs to this value and is only reached through raw
// pointers, whose users accept that guest memory is shared.
unsafe impl Send for AnonymousRam {}
// SAFETY: as for Send.
unsafe impl Sync for AnonymousRam {}

impl AnonymousRam {
    /// `len` is rounded up to the host's page size.
    pub fn new(len: usize) -> Result<Self> {
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let len = len.div_ceil(page) * page;
        // SAFETY: a fresh anonymous mapping aliases nothing.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(Error::NoMemory(format!(
                "mapping {} MiB of guest RAM: {}",
                len >> 20,
                std::io::Error::last_os_error()
            )));
        }
        Ok(AnonymousRam {
            ptr: ptr.cast(),
            len,
            page,
            warned: std::sync::atomic::AtomicBool::new(false),
        })
    }
}

impl Drop for AnonymousRam {
    fn drop(&mut self) {
        // SAFETY: mapped in `new` with this length and not unmapped since.
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

// SAFETY: the mapping never moves, spans `len` bytes and is page-aligned.
unsafe impl RamBlock for AnonymousRam {
    fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }
    fn len(&self) -> usize {
        self.len
    }
    fn discard_granule(&self) -> usize {
        self.page
    }
    fn discard(&self, offset: usize, len: usize) -> bool {
        if offset % self.page != 0
            || len % self.page != 0
            || offset.checked_add(len).is_none_or(|end| end > self.len)
        {
            return false;
        }
        #[cfg(target_vendor = "apple")]
        let advice = libc::MADV_FREE_REUSABLE;
        #[cfg(not(target_vendor = "apple"))]
        let advice = libc::MADV_DONTNEED;
        // SAFETY: the span is page-aligned and inside our own mapping; the
        // pages stay mapped, so every pointer into guest RAM stays valid.
        let rc = unsafe { libc::madvise(self.ptr.add(offset).cast(), len, advice) };
        if rc != 0 {
            if !self.warned.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate_core::warn!(
                    "giving {len:#x} bytes of guest RAM back failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            return false;
        }
        true
    }
}

/// Guest RAM as a shared mapping of a memfd (Linux), so its pages can be
/// mapped a second time elsewhere: the JIT's fastmem windows
/// (`CRATE_JIT_FASTMEM=1`) map a guest page at the guest's virtual address
/// within a window. Pages a balloon reports free are punched out of the file
/// (`fallocate` punching a hole), which every mapping of them then reads as
/// zeros.
#[cfg(target_os = "linux")]
pub struct MemfdRam {
    ptr: *mut u8,
    len: usize,
    page: usize,
    fd: i32,
    /// The mapping asked for transparent huge pages (`shmem_thp`): images
    /// are then copied in through it (2 MiB faults), not written to the
    /// file (4 KiB pages).
    huge: bool,
}

/// Whether shared memory may get transparent huge pages where asked for
/// (`MADV_HUGEPAGE`): Linux's `shmem_enabled` is not `never`/`deny`.
/// `CRATE_RAM_THP=0` turns the request off.
#[cfg(target_os = "linux")]
fn shmem_thp() -> bool {
    if std::env::var("CRATE_RAM_THP").is_ok_and(|v| v == "0") {
        return false;
    }
    std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/shmem_enabled")
        .ok()
        .and_then(|s| {
            let a = s.find('[')?;
            let b = s[a..].find(']')?;
            Some(!matches!(&s[a + 1..a + b], "never" | "deny"))
        })
        .unwrap_or(false)
}

#[cfg(target_os = "linux")]
// SAFETY: as for AnonymousRam.
unsafe impl Send for MemfdRam {}
#[cfg(target_os = "linux")]
// SAFETY: as for AnonymousRam.
unsafe impl Sync for MemfdRam {}

#[cfg(target_os = "linux")]
impl MemfdRam {
    pub fn new(len: usize) -> Result<Self> {
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let len = len.div_ceil(page) * page;
        let err = |what: &str| {
            Error::NoMemory(format!(
                "{what} for {} MiB of guest RAM: {}",
                len >> 20,
                std::io::Error::last_os_error()
            ))
        };
        // SAFETY: a valid NUL-terminated name.
        let fd = unsafe { libc::memfd_create(c"crate-ram".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return Err(err("memfd_create"));
        }
        // SAFETY: our own fresh descriptor.
        if unsafe { libc::ftruncate(fd, len as libc::off_t) } != 0 {
            // SAFETY: as above.
            unsafe { libc::close(fd) };
            return Err(err("ftruncate"));
        }
        // SAFETY: a fresh shared mapping of our own file aliases nothing.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_NORESERVE,
                fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            // SAFETY: as above.
            unsafe { libc::close(fd) };
            return Err(err("mmap"));
        }
        // Huge pages where the host gives shared memory them: a guest's
        // first touch of RAM then faults once per 2 MiB, as anonymous memory
        // with THP does, not once per 4 KiB page (most of fastmem's boot
        // cost). The fastmem windows map 4 KiB pieces of the file as before.
        // SAFETY: our own mapping.
        let huge = shmem_thp() && unsafe { libc::madvise(ptr, len, libc::MADV_HUGEPAGE) } == 0;
        Ok(MemfdRam {
            ptr: ptr.cast(),
            len,
            page,
            fd,
            huge,
        })
    }
}

#[cfg(target_os = "linux")]
impl Drop for MemfdRam {
    fn drop(&mut self) {
        // SAFETY: mapped and opened in `new`.
        unsafe {
            libc::munmap(self.ptr.cast(), self.len);
            libc::close(self.fd);
        }
    }
}

#[cfg(target_os = "linux")]
// SAFETY: the mapping never moves, spans `len` bytes and is page-aligned.
unsafe impl RamBlock for MemfdRam {
    fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }
    fn len(&self) -> usize {
        self.len
    }
    fn discard_granule(&self) -> usize {
        self.page
    }
    fn discard(&self, offset: usize, len: usize) -> bool {
        if offset % self.page != 0
            || len % self.page != 0
            || offset.checked_add(len).is_none_or(|end| end > self.len)
        {
            return false;
        }
        // Punched out of the file: every mapping of the pages (this one, the
        // fastmem windows) reads zeros from now on, and the memory is free.
        // SAFETY: our own descriptor, a range inside the file.
        unsafe {
            libc::fallocate(
                self.fd,
                libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                offset as libc::off_t,
                len as libc::off_t,
            ) == 0
        }
    }
    fn map_fd(&self) -> Option<(i32, u64)> {
        Some((self.fd, 0))
    }
    fn load(&self, offset: usize, data: &[u8]) -> bool {
        if self.huge && !std::env::var("CRATE_RAM_PWRITE").is_ok_and(|v| v == "1") {
            return false; // copied through the (huge) mapping
        }
        if offset
            .checked_add(data.len())
            .is_none_or(|end| end > self.len)
        {
            return false;
        }
        let mut done = 0;
        while done < data.len() {
            // SAFETY: our own descriptor; the source is the slice's rest.
            let n = unsafe {
                libc::pwrite(
                    self.fd,
                    data[done..].as_ptr().cast(),
                    data.len() - done,
                    (offset + done) as libc::off_t,
                )
            };
            if n <= 0 {
                return false; // the caller copies it all (again)
            }
            done += n as usize;
        }
        true
    }
}

/// Guest RAM as a named Mach memory entry (Apple systems), mapped once here
/// and, by the JIT's fastmem, a host page at a time into its windows
/// (`vm_map` of the same object: every mapping shares its pages). Measured
/// on macOS 15 (x86_64): the object's touched pages count in the task's
/// footprint like anonymous memory, and `MADV_FREE_REUSABLE` on this mapping
/// takes them out of it (a window that maps a discarded page reads its old
/// bytes or zeros, both guest RAM).
#[cfg(target_vendor = "apple")]
pub struct MachRam {
    ptr: *mut u8,
    len: usize,
    page: usize,
    entry: crate_mach::MemEntry,
    warned: std::sync::atomic::AtomicBool,
}

#[cfg(target_vendor = "apple")]
// SAFETY: as for AnonymousRam.
unsafe impl Send for MachRam {}
#[cfg(target_vendor = "apple")]
// SAFETY: as for AnonymousRam.
unsafe impl Sync for MachRam {}

#[cfg(target_vendor = "apple")]
impl MachRam {
    pub fn new(len: usize) -> Result<Self> {
        let page = crate_mach::page_size() as usize;
        let len = len.div_ceil(page) * page;
        let entry = crate_mach::MemEntry::new(len as u64).map_err(|kr| {
            Error::NoMemory(format!(
                "a memory entry for {} MiB of guest RAM: kern_return {kr:#x}",
                len >> 20
            ))
        })?;
        let at = crate_mach::map_entry(entry.port, 0, len as u64, None, true).map_err(|kr| {
            Error::NoMemory(format!(
                "mapping {} MiB of guest RAM (memory entry): kern_return {kr:#x}",
                len >> 20
            ))
        })?;
        Ok(MachRam {
            ptr: at as *mut u8,
            len,
            page,
            entry,
            warned: std::sync::atomic::AtomicBool::new(false),
        })
    }
}

#[cfg(target_vendor = "apple")]
impl Drop for MachRam {
    fn drop(&mut self) {
        // The entry's own right goes with `entry`.
        crate_mach::release(self.ptr as u64, self.len as u64);
    }
}

#[cfg(target_vendor = "apple")]
// SAFETY: the mapping never moves, spans `len` bytes and is page-aligned.
unsafe impl RamBlock for MachRam {
    fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }
    fn len(&self) -> usize {
        self.len
    }
    fn discard_granule(&self) -> usize {
        self.page
    }
    fn discard(&self, offset: usize, len: usize) -> bool {
        if offset % self.page != 0
            || len % self.page != 0
            || offset.checked_add(len).is_none_or(|end| end > self.len)
        {
            return false;
        }
        // As AnonymousRam: out of the footprint at once.
        // SAFETY: page-aligned, inside our own mapping, which stays mapped.
        let rc =
            unsafe { libc::madvise(self.ptr.add(offset).cast(), len, libc::MADV_FREE_REUSABLE) };
        if rc != 0 {
            if !self.warned.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate_core::warn!(
                    "giving {len:#x} bytes of guest RAM back failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            return false;
        }
        true
    }
    fn mach_entry(&self) -> Option<(u32, u64)> {
        Some((self.entry.port, 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_vendor = "apple")]
    #[test]
    fn mach_ram_maps_twice_and_discards() {
        let ram = MachRam::new(1 << 20).unwrap();
        let (port, off) = ram.mach_entry().unwrap();
        assert_eq!(off, 0);
        let page = ram.discard_granule() as u64;
        let w = crate_mach::map_entry(port, page, page, None, true).unwrap();
        // SAFETY: both mapped, writable.
        unsafe {
            std::ptr::write_volatile(ram.as_ptr().add(page as usize + 8).cast::<u64>(), 77);
            assert_eq!(std::ptr::read_volatile((w + 8) as *const u64), 77);
        }
        assert!(ram.discard(page as usize, page as usize));
        crate_mach::release(w, page);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memfd_ram_maps_twice_and_discards() {
        let ram = MemfdRam::new(1 << 20).unwrap();
        let (fd, off) = ram.map_fd().unwrap();
        // SAFETY: a second shared mapping of our own file.
        let alias = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                (off + 8192) as libc::off_t,
            )
        } as *const u8;
        assert_ne!(alias as *mut libc::c_void, libc::MAP_FAILED);
        // SAFETY: inside both mappings.
        unsafe {
            *ram.as_ptr().add(8192 + 5) = 0x5a;
            assert_eq!(*alias.add(5), 0x5a);
            assert!(ram.discard(8192, 4096));
            assert_eq!(*alias.add(5), 0, "a discarded page reads zero everywhere");
            libc::munmap(alias as *mut libc::c_void, 4096);
        }
    }

    #[test]
    fn discarded_pages_stay_usable() {
        let ram = AnonymousRam::new(1 << 20).unwrap();
        let page = ram.discard_granule();
        assert!(page >= 4096);
        // SAFETY: inside the mapping.
        unsafe { std::ptr::write_bytes(ram.as_ptr(), 0x5a, 1 << 20) };
        assert!(ram.discard(page, 2 * page));
        assert!(!ram.discard(1, page), "unaligned");
        assert!(!ram.discard(0, (1 << 20) + page), "past the end");
        // SAFETY: inside the mapping, which stays mapped.
        unsafe {
            assert_eq!(*ram.as_ptr(), 0x5a);
            let b = *ram.as_ptr().add(page);
            assert!(b == 0 || b == 0x5a, "zero or the old bytes");
            #[cfg(target_os = "linux")]
            assert_eq!(b, 0, "Linux maps a zero page");
            *ram.as_ptr().add(page) = 7;
            assert_eq!(*ram.as_ptr().add(page), 7);
            assert_eq!(*ram.as_ptr().add(3 * page), 0x5a);
        }
    }

    /// What jetsam reads: the task's phys_footprint (task_info TASK_VM_INFO,
    /// word 18 of task_vm_info; libc has neither).
    #[cfg(target_vendor = "apple")]
    fn footprint() -> u64 {
        const TASK_VM_INFO: libc::c_int = 22;
        let mut info = [0u64; 64];
        let mut count = (std::mem::size_of_val(&info) / 4) as libc::mach_msg_type_number_t;
        // SAFETY: task_info writes at most `count` 32-bit words.
        let rc = unsafe {
            #[allow(deprecated)]
            let task = libc::mach_task_self();
            libc::task_info(
                task,
                TASK_VM_INFO as _,
                info.as_mut_ptr().cast(),
                &mut count,
            )
        };
        assert_eq!(rc, 0);
        assert!(count >= 19 * 2, "no phys_footprint in task_vm_info");
        info[18]
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn discarding_lowers_the_footprint() {
        let len = 64 << 20;
        let ram = AnonymousRam::new(len).unwrap();
        // SAFETY: inside the mapping.
        unsafe { std::ptr::write_bytes(ram.as_ptr(), 0x5a, len) };
        let touched = footprint();
        assert!(ram.discard(0, len));
        let released = footprint();
        assert!(
            touched - released >= (len as u64) * 9 / 10,
            "footprint {touched} -> {released}"
        );
    }
}
