//! TDD tests for WS-5a: Post-repack `madvise(MADV_DONTNEED)` clean mmap page drop.

use grim_format::mmap_drop::{drop_clean_mmap_pages, inward_page_bounds};
use std::io::Write;

#[test]
fn file_backed_mmap_drops_clean_pages_and_refaults_identical_bytes() {
    let path = std::env::temp_dir().join(format!("grim_mmap_drop_test_{}.bin", std::process::id()));
    let payload: Vec<u8> = (0..(64 * 1024)).map(|i| (i % 251) as u8).collect();
    {
        let mut f = std::fs::File::create(&path).expect("create temp file");
        f.write_all(&payload).expect("write payload");
    }
    let f = std::fs::File::open(&path).expect("open temp file");
    let mmap = unsafe { memmap2::Mmap::map(&f).expect("mmap temp file") };
    assert_eq!(&mmap[..], &payload[..]);

    let dropped = drop_clean_mmap_pages(mmap.as_ptr(), mmap.len());
    #[cfg(target_os = "linux")]
    assert!(
        dropped >= 60 * 1024,
        "expected >= 60 KiB advised on 64 KiB file-backed mmap, got {dropped}"
    );
    // Refault from disk must yield byte-identical data.
    assert_eq!(&mmap[..], &payload[..]);

    drop(mmap);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn anonymous_heap_buffer_is_never_advised() {
    let buf = vec![0xABu8; 64 * 1024];
    let dropped = drop_clean_mmap_pages(buf.as_ptr(), buf.len());
    assert_eq!(dropped, 0, "anonymous memory must never be advised MADV_DONTNEED");
    assert!(buf.iter().all(|&b| b == 0xAB));
}

#[test]
fn sub_page_and_null_ranges_are_safe_noops() {
    assert_eq!(drop_clean_mmap_pages(std::ptr::null(), 4096), 0);
    let buf = [1u8; 128];
    assert_eq!(drop_clean_mmap_pages(buf.as_ptr(), 0), 0);
    assert_eq!(drop_clean_mmap_pages(buf.as_ptr(), buf.len()), 0);
}

#[test]
fn seeded_property_inward_page_bounds_over_1000_trials() {
    let mut state: u64 = 0x5EED_5A00_0000_0005;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let page = 4096usize;
    for _ in 0..1_000 {
        let base = (next_u64() as usize) & 0x00FF_FFFF;
        let len = (next_u64() as usize) & 0x000F_FFFF;
        if let Some((a, b)) = inward_page_bounds(base, len, page) {
            assert!(a >= base);
            assert!(b <= base + len);
            assert_eq!(a % page, 0);
            assert_eq!(b % page, 0);
            assert!(b > a);
            assert!(b - a <= len);
        }
    }
}
