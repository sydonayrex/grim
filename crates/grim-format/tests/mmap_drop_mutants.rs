//! Mutation-killing boundary tests for WS-5a `inward_page_bounds`.

use grim_format::mmap_drop::inward_page_bounds;

#[test]
fn mutation_kill_inward_page_bounds_exact_edges() {
    let p = 4096;
    // Exact 1 aligned page -> Some((0, 4096))
    assert_eq!(inward_page_bounds(0, p, p), Some((0, p)));
    // Offset by 1 byte -> no full page inside [1, 4097) -> None
    assert_eq!(inward_page_bounds(1, p, p), None);
    // [1, 8192) -> 1 full page [4096, 8192)
    assert_eq!(inward_page_bounds(1, 2 * p - 1, p), Some((p, 2 * p)));
    // [1, 8191) -> end=8192-1=8191 -> b=4096 == a=4096 -> None (kills b >= a mutation)
    assert_eq!(inward_page_bounds(1, 2 * p - 2, p), None);
    // Non-power-of-two page size rejected -> None
    assert_eq!(inward_page_bounds(0, 8192, 3000), None);
}
