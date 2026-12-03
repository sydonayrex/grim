//! Tests for hrx P2.2 bounded-window shared-backing `WindowPipeline`.

use grim_memory::window_pipeline::WindowPipeline;

#[test]
fn bounded_window_ring_refcounts_and_reclaims_on_last_reader() {
    let mut pipe = WindowPipeline::new(2, 64 * 1024 * 1024);
    assert_eq!(pipe.total_window_bytes(), 128 * 1024 * 1024);
    assert_eq!(pipe.free_slots(), 2);

    let s0 = pipe.acquire_write().expect("slot 0");
    let s1 = pipe.acquire_write().expect("slot 1");
    assert_eq!(pipe.acquire_write(), None, "ring full -> backpressure");

    pipe.publish(s0, 2).expect("publish s0 for 2 readers");
    pipe.publish(s1, 1).expect("publish s1 for 1 reader");
    assert_eq!(pipe.free_slots(), 0);

    // First reader releases s0 -> still 1 reader left, not free yet.
    assert_eq!(pipe.release_read(s0).expect("r1"), false);
    assert_eq!(pipe.free_slots(), 0);

    // Second reader releases s0 -> returns to Free!
    assert_eq!(pipe.release_read(s0).expect("r2"), true);
    assert_eq!(pipe.free_slots(), 1);
    assert_eq!(pipe.acquire_write(), Some(s0));
}

#[test]
fn mutation_kill_invalid_transitions_and_zero_readers() {
    let mut pipe = WindowPipeline::new(1, 1024);
    // Releasing Free slot or invalid ID must error.
    assert!(pipe.release_read(0).is_err());
    assert!(pipe.release_read(99).is_err());
    assert!(pipe.publish(0, 1).is_err());

    // Publishing with 0 readers immediately returns slot to Free.
    let s = pipe.acquire_write().expect("acquire");
    pipe.publish(s, 0).expect("publish 0 readers");
    assert_eq!(pipe.free_slots(), 1);
}
