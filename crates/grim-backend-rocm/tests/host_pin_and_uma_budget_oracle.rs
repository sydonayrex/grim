use grim_backend_rocm::memory::hugepage::{
    HostPinAction, cgroup_v2_pin_room, compute_cgroup_v2_reclaimable_bytes, compute_host_pin_budget,
    decide_host_pin, parse_meminfo_host_ram, should_madvise_hugepage_from_proc,
    should_skip_uma_host_pin,
};

#[test]
fn oracle_meminfo_parse_and_two_tier_pin_decision() {
    let gib = 1024 * 1024 * 1024u64;
    let meminfo = "MemTotal:       67108864 kB\nMemFree:         1048576 kB\nMemAvailable:   52428800 kB\n";
    let (total, avail) = parse_meminfo_host_ram(meminfo).expect("both fields present");
    assert_eq!(total, 64 * gib);
    assert_eq!(avail, 50 * gib);
    // A missing MemAvailable must refuse to guess, not default to zero.
    assert!(parse_meminfo_host_ram("MemTotal: 67108864 kB\n").is_none());

    let budget = compute_host_pin_budget(64 * gib, 50 * gib, None, false);
    // soft_budget = 50 - 12.8 = 37.2 GiB, hard_budget = 50 - 6.4 = 43.6 GiB.
    assert_eq!(decide_host_pin(1 * gib, &budget), HostPinAction::Pin);
    assert_eq!(
        decide_host_pin(budget.soft_budget_bytes + 1, &budget),
        HostPinAction::Skip
    );
    assert_eq!(
        decide_host_pin(budget.hard_budget_bytes + 1, &budget),
        HostPinAction::Refuse
    );
    // Boundaries are inclusive on the admitted side.
    assert_eq!(
        decide_host_pin(budget.soft_budget_bytes, &budget),
        HostPinAction::Pin
    );
    assert_eq!(
        decide_host_pin(budget.hard_budget_bytes, &budget),
        HostPinAction::Skip
    );
}

#[test]
fn oracle_cgroup_v2_pin_room_subtracts_reclaimable_file_cache() {
    let mib = 1024 * 1024u64;
    let stat = "\
anon 104857600
file 524288000
inactive_file 209715200
file_dirty 52428800
file_writeback 0
";
    // reclaimable = 200 MiB - 50 MiB = 150 MiB
    assert_eq!(compute_cgroup_v2_reclaimable_bytes(stat), 150 * mib);
    // room = 1024 MiB - (600 MiB - 150 MiB) = 574 MiB
    let room = cgroup_v2_pin_room(
        &format!("{}", 1024 * mib),
        &format!("{}", 600 * mib),
        stat,
    );
    assert_eq!(room, Some(574 * mib));
    // An unlimited cgroup has no extra constraint.
    assert_eq!(cgroup_v2_pin_room("max", "12345", stat), None);
}

#[test]
fn oracle_buddyinfo_and_thp_guard_prevents_compaction_freeze() {
    let buddy_plenty =
        "Node 0, zone   Normal      1      2      3      4      5      6      7      8      9    100     50\n";
    let buddy_fragmented =
        "Node 0, zone   Normal     99     88     77     66     55     44     33     22     11      2      0\n";

    assert!(!should_madvise_hugepage_from_proc(
        "[always] madvise never",
        buddy_plenty,
        64 * 1024 * 1024
    ));
    assert!(should_madvise_hugepage_from_proc(
        "always [madvise] never",
        buddy_plenty,
        64 * 1024 * 1024
    ));
    assert!(!should_madvise_hugepage_from_proc(
        "always [madvise] never",
        buddy_fragmented,
        64 * 1024 * 1024
    ));
}

#[test]
fn oracle_uma_unpinned_and_soft_hard_pin_budget() {
    assert!(should_skip_uma_host_pin("gfx1103", true));
    assert!(should_skip_uma_host_pin("gfx1151", true));
    assert!(!should_skip_uma_host_pin("gfx1201", false));

    let gib = 1024 * 1024 * 1024u64;
    let discrete = compute_host_pin_budget(64 * gib, 50 * gib, None, false);
    assert_eq!(discrete.soft_reserve_bytes, (64 * gib) / 5);
    assert_eq!(discrete.hard_reserve_bytes, (64 * gib) / 10);
    assert_eq!(discrete.soft_budget_bytes, 50 * gib - (64 * gib) / 5);
    assert_eq!(discrete.hard_budget_bytes, 50 * gib - (64 * gib) / 10);

    let uma = compute_host_pin_budget(128 * gib, 110 * gib, None, true);
    assert_eq!(uma.uma_reserve_bytes, (128 * gib) / 12);
}

#[test]
fn oracle_cgroup_v2_reclaimable_subtracts_dirty_and_writeback() {
    let stat = "\
anon 104857600
file 524288000
inactive_file 400000000
file_dirty 50000000
file_writeback 25000000
";
    assert_eq!(compute_cgroup_v2_reclaimable_bytes(stat), 325_000_000);
}
