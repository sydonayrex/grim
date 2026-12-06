//! Layout constants for the unified Charon dispatch.

/// Hard cap on tokens per decode block (register slot tables in the kernel
/// hold 16; the 32 KiB dynamic-LDS budget caps it further at launch time).
pub const MAX_SLOTS_PER_BLOCK: usize = 16;

/// Dynamic LDS bytes the aggregate compute module is willing to use (nothing
/// in the backend opts into >32 KiB today).
pub const MAX_DYNAMIC_LDS_BYTES: usize = 32 * 1024;
