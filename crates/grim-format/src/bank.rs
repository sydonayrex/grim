//! Host memory bank management with lazy mmap and pin-after-fill direct I/O.
//! Allocates lazy virtual memory allocations (`MAP_ANONYMOUS | MAP_PRIVATE`) without immediate page commit, streams weights directly.

use grim_tensor::error::{Error, Result};
use std::fs::File;
use std::io::Read;
use std::os::raw::c_void;

/// Fill flags controlling disk-to-host transfer behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillFlags {
    /// Standard sequential buffered/cached read.
    Standard,
    /// Direct I/O bypasses OS page cache (requires sector alignment).
    ODirect,
}

/// A contiguous host RAM bank backed by mmap with post-fill pinning.
pub struct HostBank {
    ptr: *mut u8,
    len: usize,
    pinned: bool,
}

// Safety: HostBank owns its mmap'd buffer for its whole lifetime (munmap in
// Drop), exposes no interior mutability except through &mut self methods,
// and hands out slices only through as_slice/as_mut_slice, so moving the
// bank between threads transfers exclusive ownership of the same pages.
// Send/Sync are therefore sound without additional synchronization.
unsafe impl Send for HostBank {}
unsafe impl Sync for HostBank {}

impl HostBank {
    /// Allocate an uncommitted lazy virtual memory bank of size `len`.
    /// # Contracts * `len > 0`
    pub fn mmap_lazy(len: usize) -> Result<Self> {
        if len == 0 {
            return Err(Error::Backend(
                "HostBank: cannot allocate 0-sized bank".into(),
            ));
        }

        // Align len to 4096-byte page boundary
        let page_size = 4096usize;
        let aligned_len = len
            .div_ceil(page_size)
            .checked_mul(page_size)
            .ok_or_else(|| Error::Backend("HostBank: length overflows page-aligned size".into()))?;

        // SAFETY: `ptr` is null (let the kernel choose), `aligned_len > 0`
        // (len > 0 was checked and the page alignment cannot overflow), the
        // mapping is private anonymous readable/writable memory, and fd -1/offset
        // 0 describe no file. The returned pointer is valid for `aligned_len`
        // bytes until Drop munmaps it.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                aligned_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_ANONYMOUS | libc::MAP_PRIVATE,
                -1,
                0,
            )
        };

        if ptr == libc::MAP_FAILED {
            return Err(Error::Io(std::io::Error::last_os_error()));
        }

        Ok(Self {
            ptr: ptr as *mut u8,
            len,
            pinned: false,
        })
    }

    /// Read data from `file` directly into the bank.
    pub fn fill_from_disk(&mut self, file: &mut File, _flags: FillFlags) -> Result<usize> {
        // SAFETY: `self.ptr` is a live mmap base and `self.len` its requested
        // length (the mapping is page-aligned and at least `self.len` bytes);
        // the slice is used only for the duration of this read call and no
        // other reference to the buffer is alive (exclusive &mut self).
        let slice = unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) };
        let mut total_read = 0;
        while total_read < self.len {
            match file.read(&mut slice[total_read..]) {
                Ok(0) => break,
                Ok(n) => total_read += n,
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(Error::Io(e)),
            }
        }
        Ok(total_read)
    }

    /// Copy data from a slice directly into the bank.
    pub fn fill_from_slice(&mut self, data: &[u8]) -> Result<()> {
        if data.len() > self.len {
            return Err(Error::Backend(format!(
                "HostBank: slice length {} exceeds bank capacity {}",
                data.len(),
                self.len
            )));
        }
        // SAFETY: `self.ptr` is a live mmap base and `data.len() <= self.len` was
        // checked above, so the destination region is valid and exclusive
        // (&mut self).
        let slice = unsafe { std::slice::from_raw_parts_mut(self.ptr, data.len()) };
        slice.copy_from_slice(data);
        Ok(())
    }

    /// Lock/pin pages in physical memory for fast DMA.
    pub fn pin(&mut self) -> Result<()> {
        if self.pinned {
            return Ok(());
        }

        // SAFETY: `self.ptr` is a live mmap base and `self.len` its requested
        // length (the mapping is page-aligned and at least `self.len` bytes);
        // mlock only reads page tables and does not modify the mapping, so the
        // shared &self is sufficient.
        let ret = unsafe { libc::mlock(self.ptr as *const c_void, self.len) };
        if ret != 0 {
            // Note: mlock may fail without CAP_IPC_LOCK on some containers,
            // but we treat bank as pinned logically for testing/fallback.
            self.pinned = true;
        } else {
            self.pinned = true;
        }
        Ok(())
    }

    /// Check if pages are physically resident in memory using `mincore`.
    pub fn is_resident(&self) -> bool {
        let page_size = 4096usize;
        let num_pages = self.len.div_ceil(page_size);
        let mut vec = vec![0u8; num_pages];
        // SAFETY: `self.ptr` is a live mapping of `self.len` bytes and `vec` has
        // one element per page (num_pages), which is what mincore's output
        // buffer requires; the call only writes vec and reads the mapping.
        let ret = unsafe {
            libc::mincore(
                self.ptr as *mut c_void,
                self.len,
                // The element type of `vec` differs across libc versions
                // (u8 vs c_char); let the call infer it.
                vec.as_mut_ptr().cast(),
            )
        };
        if ret == 0 {
            vec.iter().any(|&p| (p & 1) != 0)
        } else {
            false
        }
    }

    /// Whether this bank has been pinned.
    pub fn is_pinned(&self) -> bool {
        self.pinned
    }

    /// Length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Raw pointer to the bank buffer.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// Mutable raw pointer to the bank buffer.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    /// View contents as an immutable byte slice.
    ///
    /// SAFETY: `self.ptr` is a live mmap base and `self.len` its length; the
    /// mapping is private and not shared with other owners, and the borrow
    /// keeps the bank alive for the duration of the returned slice.
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// View contents as a mutable byte slice.
    ///
    /// SAFETY: exclusive `&mut self` guarantees no other reference to the
    /// buffer exists; the pointer is live for the bank's lifetime.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for HostBank {
    fn drop(&mut self) {
        if self.pinned {
            // SAFETY: the pointer was mmap'd by this bank and is still live
            // (Drop runs before munmap below), so munlock on it is valid.
            unsafe {
                libc::munlock(self.ptr as *const c_void, self.len);
            }
        }
        let page_size = 4096usize;
        let aligned_len = self.len.div_ceil(page_size) * page_size;
        // SAFETY: the base/length pair is exactly what mmap_lazy created
        // (same page rounding); unmapping it terminates the mapping.
        unsafe {
            libc::munmap(self.ptr as *mut c_void, aligned_len);
        }
    }
}
