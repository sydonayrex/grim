//! Mutation-killing & property tests for hrx P2.1 SSA `ValueFacts` propagation.

use grim_graph::facts::ValueFacts;

#[test]
fn facts_propagate_power_of_two_and_divisibility_through_min_and_mul() {
    // Mirrors Loom's `facts-and-specialization.md` example:
    // capped_width = min(pow2_in_[1, 16], 8) -> power_of_two = true, max = 8
    // group_width = capped_width * 2 -> power_of_two = true, multiple_of = 2, range 2..=16
    let req = ValueFacts::assumed_range(1, 16, 1, true);
    let cap = ValueFacts::constant(8);
    let scale = ValueFacts::constant(2);

    let capped = req.join_min(&cap);
    assert!(capped.power_of_two);
    assert_eq!(capped.min, 1);
    assert_eq!(capped.max, 8);

    let group_w = capped.mul(&scale);
    assert!(group_w.power_of_two);
    assert!(group_w.is_known_multiple_of(2));
    assert!(!group_w.is_known_multiple_of(4));
    assert_eq!(group_w.min, 2);
    assert_eq!(group_w.max, 16);
    assert_eq!(group_w.specialization_key(), "r2..16m2p1enone");
}

#[test]
fn mutation_kill_non_power_of_two_clears_flag_and_gcd_divisibility() {
    let a = ValueFacts::assumed_range(12, 48, 12, false);
    let b = ValueFacts::assumed_range(18, 36, 18, false);
    let m = a.join_min(&b);
    assert!(!m.power_of_two);
    // gcd(12, 18) = 6 -> known multiple of 6, NOT 12.
    assert!(m.is_known_multiple_of(6));
    assert!(!m.is_known_multiple_of(12));
}
