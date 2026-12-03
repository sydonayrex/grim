//! WS-5a: Post-repack `madvise(MADV_DONTNEED)` clean mmap page drop.
//!
//! After repacking or copying a tensor out of a file-backed `memmap2::Mmap`,
//! drops clean page-cache pages immediately so host RSS does not spike to 2x
//! model size. Verifies `/proc/self/maps` shows a single `r--s` file-backed VMA
//! (`inode != 0`) and rounds inward to page boundaries so adjacent tensors
//! sharing a page are never touched. Rollback: `GRIM_MMAP_DROP=0`.

/// Compute inward page-aligned bounds `[a, b)` strictly inside `[base, base + len)`.
/// Returns `None` if no full page fits inside the range.
pub fn inward_page_bounds(base: usize, len: usize, page_size: usize) -> Option<(usize, usize)> {
    if len == 0 || page_size == 0 || !page_size.is_power_of_two() {
        return None;
    }
    let end = base.checked_add(len)?;
    let mask = page_size - 1;
    let a = base.checked_add(mask)? & !mask;
    let b = end & !mask;
    if b > a {
        Some((a, b))
    } else {
        None
    }
}

fn mmap_drop_enabled() -> bool {
    !matches!(
        std::env::var("GRIM_MMAP_DROP").as_deref(),
        Ok("0") | Ok("false") | Ok("off")
    )
}

#[cfg(target_os = "linux")]
fn is_single_clean_file_mapping(start: usize, end: usize) -> bool {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return false;
    };
    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else { continue };
        let Some(perms) = parts.next() else { continue };
        let _offset = parts.next();
        let _dev = parts.next();
        let Some(inode_str) = parts.next() else { continue };

        let Some((lo_s, hi_s)) = range.split_once('-') else { continue };
        let (Ok(lo), Ok(hi)) = (usize::from_str_radix(lo_s, 16), usize::from_str_radix(hi_s, 16))
        else {
            continue;
        };
        if start >= lo && start < hi {
            if end > hi {
                return false;
            }
            let inode: u64 = inode_str.parse().unwrap_or(0);
            let bytes = perms.as_bytes();
            return inode != 0
                && bytes.len() >= 4
                && bytes[0] == b'r'
                && bytes[1] == b'-'
                && bytes[3] == b's';
        }
    }
    false
}

/// Advise the kernel to drop clean file-backed mmap pages in `[ptr, ptr + len)`.
/// Returns the number of bytes advised (`0` on non-Linux, rollback, or non-file-backed memory).
pub fn drop_clean_mmap_pages(ptr: *const u8, len: usize) -> usize {
    if ptr.is_null() || len == 0 || !mmap_drop_enabled() {
        return 0;
    }
    #[cfg(target_os = "linux")]
    {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page <= 0 {
            return 0;
        }
        let base = ptr as usize;
        let Some((a, b)) = inward_page_bounds(base, len, page as usize) else {
            return 0;
        };
        if !is_single_clean_file_mapping(base, base + len) {
            return 0;
        }
        let rc = unsafe { libc::madvise(a as *mut libc::c_void, b - a, libc::MADV_DONTNEED) };
        if rc == 0 { b - a } else { 0 }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr, len);
        0
    }
}
