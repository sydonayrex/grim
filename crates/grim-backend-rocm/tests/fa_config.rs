use grim_backend_rocm::device::attention::fa_config::{fa_config, fa_ncols2};

#[test]
fn ncols2_is_the_largest_power_of_two_dividing_gqa_ratio() {
    for (ratio, want) in [(4, 4), (6, 2), (8, 8), (16, 16), (12, 4), (2, 2), (1, 1)] {
        assert_eq!(fa_ncols2("gfx1201", ratio), want, "ratio {ratio}");
    }
}

#[test]
fn ncols2_never_exceeds_the_ratio() {
    for ratio in 1..=32 {
        assert!(fa_ncols2("gfx1201", ratio) <= ratio);
        assert_eq!(ratio % fa_ncols2("gfx1201", ratio), 0);
    }
}

#[test]
fn rdna4_config_never_uses_256_threads_and_has_one_stage() {
    for ncols in [1, 2, 4, 8, 16, 32, 64] {
        let c = fa_config("gfx1201", ncols);
        assert!(c.nthreads == 64 || c.nthreads == 128, "ncols {ncols}");
        assert_eq!(c.nstages, 1, "ncols {ncols}");
        assert_eq!(c.occupancy, 2, "ncols {ncols}");
        assert!(c.q_in_reg, "ncols {ncols}");
    }
}

#[test]
fn unknown_arch_is_conservative_and_total() {
    for a in ["", "gfx0000", "garbage"] {
        let c = fa_config(a, 8);
        assert_eq!(c.nthreads, 64, "{a}");
        assert_eq!(c.nstages, 1, "{a}");
        assert_eq!(fa_ncols2(a, 8), 1, "{a}");
    }
}
