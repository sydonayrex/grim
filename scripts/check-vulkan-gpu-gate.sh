#!/usr/bin/env bash
# Gate: Vulkan tests must go through grim_backend_vulkan's GPU-test helpers
# (gpu_test_enabled / gpu_test_skip / gpu_require_enabled) instead of reading
# GRIM_* GPU env vars directly.
set -euo pipefail
cd "$(dirname "$0")/.."

pattern='std::env::var\("GRIM_(GPU_TEST|RUN_GPU_TESTS?|REQUIRE_GPU)'
if grep -rn -E "$pattern" crates/grim-backend-vulkan/tests crates/grim-backend-vulkan/src; then
    echo "error: read GPU-test env vars through grim_backend_vulkan::{gpu_test_enabled,gpu_test_skip,gpu_require_enabled}" >&2
    exit 1
fi
echo "ok: no direct GPU-test env reads in grim-backend-vulkan"
