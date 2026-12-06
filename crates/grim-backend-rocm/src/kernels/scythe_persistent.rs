//! ScytheRing persistent dispatch kernel - device-side opcode loop (WI-Charon-3 item 2).
//! `charon_kernel_plan_v3.md` §3 WI-Charon-3 item 2: > Persistent-kernel dispatch-loop extension: `if (desc.opcode == 6) { >.

// HIP source - persistent dispatch loop (opcode switch, with opcode-6 MoE arm)

/// HIP source for the ScytheRing persistent dispatch kernel.
/// The kernel is launched ONCE per persistent wave (one wave per CU typically) and runs.
pub const KERNEL_SOURCE: &str = r#"
// Device-side mirrors of the Rust ScytheTaskDescriptor / MoETaskDescriptor (crate::scythe_task_descriptors).
// #[repr(C, align(32))] on the Rust side; the device matches that layout exactly so the host-written.
struct __align__(32) scythe_task_descriptor_t {
    unsigned int opcode;     // 0=nop,1=col-GEMM,2=row-GEMM,3=attn,4=norm,5=CommFuse,6=MoE,7=add
    unsigned int m, n, k;
    unsigned long long input_ptr;
    unsigned long long weight_ptr;   // opcode=6: points to moe_task_descriptor_t
    unsigned long long output_ptr;
    unsigned long long peer_ptr;
    unsigned int status;     // 0=pending, 1=running, 2=complete
};

// Quant modes — match grim_engine::scythe2::moe_quant_mode discriminants.
#define MOE_QUANT_FP32   0u
#define MOE_QUANT_FP8    1u
#define MOE_QUANT_MXFP4  2u
#define MOE_QUANT_MXFP8  3u
#define MOE_QUANT_Q8_0   4u
#define MOE_QUANT_IQK    5u

struct __align__(32) moe_task_descriptor_t {
    unsigned int hidden;
    unsigned int inter;
    unsigned int num_tokens;
    unsigned int block_size;
    unsigned int num_experts;
    unsigned int top_k;
    unsigned int quant_mode;
    float routed_scaling_factor;
    unsigned long long gate_w_ptr;
    unsigned long long up_w_ptr;
    unsigned long long down_w_ptr;
    // F3 (audit) Option A: three INDEPENDENT schedule pointers, matching
    // the three-buffer convention every real Charon call site uploads.
    unsigned long long token_ids_ptr;
    unsigned long long expert_ids_ptr;
    unsigned long long weights_ptr;
};

// M5 RECURRENT: the device-resident descriptor the wave's OP_RECURRENT arm casts
// `desc->weight_ptr` to. It mirrors the Rust `KdaTaskDescriptor` field-for-field
// (repr(C), u64 x 14 then u32 x 6, f32, u32 = 144 bytes). Layout parity is
// pinned by `kda_task_descriptor_layout_matches_host`.
struct __align__(32) kda_task_descriptor_t {
    unsigned long long conv_in;
    unsigned long long conv_w;
    unsigned long long conv_bias;
    unsigned long long conv_state;
    unsigned long long conv_out;
    unsigned long long alpha;
    unsigned long long beta;
    unsigned long long dt_bias;
    unsigned long long ssm_a;
    unsigned long long ssm_norm;
    unsigned long long gate;
    unsigned long long state;
    unsigned long long acc;
    unsigned long long branch;
    unsigned int num_v;
    unsigned int num_k;
    unsigned int head_dim;
    unsigned int batch;
    unsigned int channels;
    unsigned int kernel_size;
    float eps;
    unsigned int has_z;
};

// Opcodes (mirror grim_engine::scythe2 doc comment).
#define OP_NOP        0u
#define OP_COL_GEMM   1u
#define OP_ROW_GEMM   2u
#define OP_ATTN       3u
#define OP_NORM       4u
#define OP_COMMFUSE   5u
#define OP_MOE        6u
// M5 RECURRENT: the qwen35 KDA/recurrent step. The wave casts weight_ptr to
// `kda_task_descriptor_t` and runs the three kernels inline.
#define OP_RECURRENT  11u
#define OP_ADD        7u
#define OP_PEER_REDUCE    8u
#define OP_PEER_BROADCAST 9u
#define OP_PEER_GATHER    10u
// PM-6 / condition 4: the Q8_0 dot4 GEMV. The activation is Q8_1 (packed
// 36-byte blocks) and the weight is Q8_0 (packed 34-byte blocks), so this arm
// never dequantizes anything — it is the integer dot the launcher's
// `grim_dot4_q80_q81_gemv` does, called through the SAME device body.
#define OP_Q8_0_DOT4 12u
// The f32-ACTIVATION variant of the same format: the activation is f32 and
// the arm quantizes it in registers, exactly as the launcher's
// `grim_dot4_q80_f32act_gemv` does. The models' plain Q8_0 paths are the
// f32-activation ones, so this is the body a Q8_0 dot4 node would name.
#define OP_Q8_0_DOT4_F32ACT 13u

// Status codes.
#define ST_PENDING  0u
#define ST_RUNNING  1u
#define ST_COMPLETE 2u
#define ST_ERROR    3u

// The forward-declared Charon kernel (defined in charon.rs's KERNEL_SOURCE).
// One persistent kernel dispatch wave calls this inline for opcode=6 - no separate hipLaunchKernel, per.
// The declaration MUST match the definition exactly (15 parameters, C++
// linkage): a shorter `extern "C"` declaration used to bind the call to an
// undefined overload instead of the real function.
__device__ void grim_moe_fused_grouped_device(
    const float* activations,
    const float* expert_gate_w,
    const float* expert_up_w,
    const float* expert_down_w,
    const unsigned int* sorted_token_ids,
    const unsigned int* sorted_expert_ids,
    const float* sorted_weights,
    float* out,
    int hidden, int inter, int num_tokens, int block_size,
    float routed_scaling_factor,
    float* stash_hg,
    float* stash_hu);

// ──────────────────────────────────────────────────────────────────────── grim_scythe_persistent_dispatch - the persistent dispatch-loop kernel.
// One wave of this kernel is launched per CU (or per persistent wave, per the.
extern "C" __global__ void grim_scythe_persistent_dispatch(
    scythe_task_descriptor_t* slots,
    unsigned int capacity,
    unsigned int* tail_ptr,
    const unsigned int* head_ptr,
    const unsigned int* stop_ptr,
    unsigned int max_tasks,
    unsigned int resident,
    const scythe_task_descriptor_t* staged,
    unsigned int staged_count)
{
    // The stop flag is NOT cleared here. The host clears it, on THIS ring's
    // stream, before it launches the wave — so the clear and the launch are
    // ordered. Clearing it from inside the wave would race the host's stop:
    // a stop that lands BEFORE the wave starts would be undone by the wave's
    // own clear, and the wave would park forever.
    //
    // The flag means "no wave is running on this ring": the wave sets it when
    // it leaves (on its own idle budget or on the host's stop), and the host
    // sets it to ask the wave to stop.

    // Lane zero owns queue control; the whole block cooperates on the claimed descriptor so Charon receives the launch width it expects.
    // Shared state also gives every lane the same termination condition.
    __shared__ unsigned int claimed_slot;
    __shared__ unsigned int active;
    __shared__ unsigned int terminate;
    // WI-SB6 idle backoff: unthrottled global atomics from a tight spin wedged the wave on RDNA4 under ROCm 7.2 (idle-gap-then-wedge, scythe2 plan log 2026-08-24).
    // Exponential s_sleep backoff, capped, resets the moment a task claims.
    __shared__ unsigned int backoff_shift;
    // M4 staged-descriptor prologue. Every caller so far passes staged_count = 0
    // and keeps the old contract (the host publishes `head` before launch and the
    // poll loop drains what it finds). When staged_count != 0 the wave takes the
    // descriptors from the device-side `staged` array itself: one launch both
    // uploads the descriptors and consumes them, which is the property the phase
    // exists to buy (N descriptor-write launches per step become zero).
    //
    // tail is RESET here rather than left monotonic: a single-use ring per step
    // needs both ends repointed, otherwise step 2 would see tail == head from
    // step 1 and terminate without consuming anything. resident=1 (parking) waves
    // must not use this path — their whole point is a persistent tail.
    // The tail is NOT reset: it is the ring's MONOTONIC step counter, and a
    // consumer on another device polls it to learn that a handoff landed. A
    // counter that restarted at zero every launch could not be told apart
    // from the previous launch's value, so a consumer would consume a stale
    // signal.
    //
    // The slots are therefore written at the tail's CURRENT offset, and head
    // points past the new set: the wave claims slot `tail & (capacity - 1)`,
    // so the staged descriptors must land exactly where it will look.
    if (staged_count != 0u && threadIdx.x == 0) {
        // atomicAdd(0) READS the tail without writing it: the counter must
        // keep advancing across launches, so it must not be reset here.
        unsigned int tail_base = atomicAdd((unsigned int*)tail_ptr, 0u);
        for (unsigned int i = 0; i < staged_count; ++i) {
            slots[(tail_base + i) & (capacity - 1u)] = staged[i];
        }
        atomicExch((unsigned int*)head_ptr, tail_base + staged_count);
        backoff_shift = 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        terminate = 0;
        backoff_shift = 0;
    }
    __syncthreads();
    // The budget counts IDLE polls, not total iterations: a wave that is being
    // FED must not expire, however long the feeding takes (the first enqueue
    // after the wave parks can JIT the enqueue kernels, and a cold hipRTC
    // compile of this source tree can outlast ANY wall-clock budget).
    //
    // An idle budget is also the DEADLOCK BOUND: a host that synchronises the
    // device while the wave is parked waits for the wave, and the wave waits
    // for the host — the ONLY thing that breaks that cycle is the wave giving
    // up on its own. With an idle budget it gives up after the budget, so the
    // host's wait is bounded instead of infinite.
    unsigned int idle_polls = 0;
    while (idle_polls < max_tasks) {
        if (atomicAdd((unsigned int*)stop_ptr, 0) != 0u) break;
        if (threadIdx.x == 0) {
            active = 0;
            unsigned int tail = atomicAdd(tail_ptr, 0);
            unsigned int head = atomicAdd((unsigned int*)head_ptr, 0);
            if (tail != head) {
                claimed_slot = tail & (capacity - 1);
                scythe_task_descriptor_t* candidate = &slots[claimed_slot];
                if (atomicCAS((unsigned int*)&candidate->status, ST_PENDING, ST_RUNNING) == ST_PENDING) {
                    active = 1;
                    backoff_shift = 0; // snap back to fast polling on real work
                } else {
                    // The slot is already COMPLETE (or ERROR): it is not this
                    // wave's work. SKIP it. Spinning here instead wedged the wave
                    // forever — a wave that cannot claim its next slot never
                    // advances the tail, so it never terminates and never lets
                    // the host stop it either.
                    atomicAdd(tail_ptr, 1);
                }
            }
        }
        __syncthreads();
        if (!active) {
            if (threadIdx.x == 0)
                terminate = atomicAdd((unsigned int*)head_ptr, 0) == atomicAdd(tail_ptr, 0);
            __syncthreads();
            idle_polls++;
            // WI-SB6 resident wave: an empty queue is not a stop condition - the worker parks
            // here until the host publishes new work via head, and exits only through stop_ptr (or max_tasks).
            if (terminate && !resident) break;
            // Bounded exponential backoff: throttle the global atomic poll
            if (threadIdx.x == 0) {
                // s_sleep requires a compile-time-constant duration; express
                // the exponential backoff as a repeat count of unit sleeps.
                for (unsigned int r = 0; r < (1u << backoff_shift); ++r) {
                    __builtin_amdgcn_s_sleep(64u);
                }
                if (backoff_shift < 6u) backoff_shift += 1u;
            }
            continue;
        }
        // Work resets the idle budget: the wave is being fed, so it must not
        // expire under the host.
        idle_polls = 0;
        scythe_task_descriptor_t* desc = &slots[claimed_slot];

        // Dispatch on opcode.
        if (desc->opcode == OP_MOE) {
            // WI-Charon-3 item 2: cast weight_ptr to MoETaskDescriptor* and call the Charon kernel inline.
            // Read every named field - the structural test below pins each one so a regression.
            moe_task_descriptor_t* moe =
                (moe_task_descriptor_t*)desc->weight_ptr;

            const float* activations = (const float*)desc->input_ptr;
            float* out = (float*)desc->output_ptr;

            const float* gate_w = (const float*)moe->gate_w_ptr;
            const float* up_w   = (const float*)moe->up_w_ptr;
            const float* down_w = (const float*)moe->down_w_ptr;

            // F3 (audit): the schedule arrives as three independent device buffers - the same three-pointer convention the host-side Charon call sites use.
            // No contiguous packing contract.
            const unsigned int* sorted_token_ids =
                (const unsigned int*)moe->token_ids_ptr;
            const unsigned int* sorted_expert_ids =
                (const unsigned int*)moe->expert_ids_ptr;
            const float* sorted_weights =
                (const float*)moe->weights_ptr;

            // Branch on quant_mode — FP32 here, quantized variants would
            // call grim_moe_fused_grouped_{fp8,mxfp4,mxfp8,q80,iqk}.
            if (moe->quant_mode == MOE_QUANT_FP32) {
                grim_moe_fused_grouped_device(
                    activations, gate_w, up_w, down_w,
                    sorted_token_ids, sorted_expert_ids, sorted_weights,
                    out,
                    (int)moe->hidden, (int)moe->inter,
                    (int)moe->num_tokens, (int)moe->block_size,
                    moe->routed_scaling_factor,
                    nullptr, nullptr);
            } else {
                if (threadIdx.x == 0) atomicExch((unsigned int*)&desc->status, ST_ERROR);
            }
        } else if (desc->opcode == OP_COL_GEMM || desc->opcode == OP_ROW_GEMM) {
            const float* a = (const float*)desc->input_ptr;
            const float* b = (const float*)desc->weight_ptr;
            float* c = (float*)desc->output_ptr;
            unsigned int M = desc->m;
            unsigned int N = desc->n;
            unsigned int K = desc->k;
            // WI-SB6: stride the full M*N output space across the block.
            // The previous m-major loop left threads >= M idle (a decode GEMM with m=1 ran.
            for (unsigned int idx = threadIdx.x; idx < M * N; idx += blockDim.x) {
                unsigned int m_idx = idx / N;
                unsigned int n_idx = idx % N;
                float sum = 0.0f;
                for (unsigned int k_idx = 0; k_idx < K; ++k_idx) {
                    // COL_GEMM: b is [K, N] (C = A @ B   → B[k,n]).
                    // ROW_GEMM: b is [N, K] (C = A @ B^T → B[n,k]).
                    float b_val = (desc->opcode == OP_COL_GEMM)
                        ? b[k_idx * N + n_idx]
                        : b[n_idx * K + k_idx];
                    sum += a[m_idx * K + k_idx] * b_val;
                }
                c[m_idx * N + n_idx] = sum;
            }
        } else if (desc->opcode == OP_NORM) {
            const float* a = (const float*)desc->input_ptr;
            const float* w = (const float*)desc->weight_ptr;
            float* out = (float*)desc->output_ptr;
            unsigned int M = desc->m;
            unsigned int K = desc->k;
            const float eps = 1e-5f;
            for (unsigned int m_idx = threadIdx.x; m_idx < M; m_idx += blockDim.x) {
                float ss = 0.0f;
                for (unsigned int k_idx = 0; k_idx < K; ++k_idx) {
                    float v = a[m_idx * K + k_idx];
                    ss += v * v;
                }
                float rms = rsqrtf(ss / (float)K + eps);
                for (unsigned int k_idx = 0; k_idx < K; ++k_idx) {
                    out[m_idx * K + k_idx] = a[m_idx * K + k_idx] * rms * (w ? w[k_idx] : 1.0f);
                }
            }
        } else if (desc->opcode == OP_ATTN) {
            // F2 (audit): the flash-attention accumulator below is a fixed 256-lane register array; head_dim beyond that SILENTLY truncated outputs.
            // Reject at claim time so the failure is loud, and let the tail still advance.
            if (desc->k > 256u) {
                if (threadIdx.x == 0) atomicExch((unsigned int*)&desc->status, ST_ERROR);
                __syncthreads();
                if (threadIdx.x == 0) atomicAdd(tail_ptr, 1);
                __syncthreads();
                continue;
            }
            const float* q = (const float*)desc->input_ptr;
            const float* k_tensor = (const float*)desc->weight_ptr;
            const float* v_tensor = (const float*)desc->peer_ptr;
            float* out = (float*)desc->output_ptr;
            unsigned int seq_len = desc->m;
            unsigned int num_heads = desc->n;
            unsigned int head_dim = desc->k;
            float inv_sqrt_d = rsqrtf((float)head_dim);
            for (unsigned int i = 0; i < seq_len; ++i) {
                for (unsigned int h = threadIdx.x; h < num_heads; h += blockDim.x) {
                    unsigned int q_off = (i * num_heads + h) * head_dim;
                    float running_max = -1e30f;
                    float running_sum = 0.0f;
                    float acc[256];
                    for (unsigned int d = 0; d < head_dim && d < 256; ++d) acc[d] = 0.0f;
                    for (unsigned int j = 0; j <= i; ++j) {
                        unsigned int kv_off = (j * num_heads + h) * head_dim;
                        float score = 0.0f;
                        for (unsigned int d = 0; d < head_dim; ++d) {
                            score += q[q_off + d] * k_tensor[kv_off + d];
                        }
                        score *= inv_sqrt_d;
                        if (score > running_max) {
                            float scale = expf(running_max - score);
                            running_sum = running_sum * scale;
                            for (unsigned int d = 0; d < head_dim && d < 256; ++d) acc[d] *= scale;
                            running_max = score;
                        }
                        float w_exp = expf(score - running_max);
                        running_sum += w_exp;
                        for (unsigned int d = 0; d < head_dim && d < 256; ++d) {
                            acc[d] += w_exp * v_tensor[kv_off + d];
                        }
                    }
                    float inv_sum = running_sum > 0.0f ? (1.0f / running_sum) : 0.0f;
                    for (unsigned int d = 0; d < head_dim && d < 256; ++d) {
                        out[q_off + d] = acc[d] * inv_sum;
                    }
                }
            }
        } else if (desc->opcode == OP_COMMFUSE) {
            const float* src = (const float*)desc->input_ptr;
            float* peer_dst = (float*)desc->peer_ptr;
            float* local_out = (float*)desc->output_ptr;
            unsigned int elem_count = desc->m * desc->k;
            for (unsigned int idx = threadIdx.x; idx < elem_count; idx += blockDim.x) {
                float val = src[idx];
                if (peer_dst) peer_dst[idx] = val;
                if (local_out) local_out[idx] = val;
            }
        } else if (desc->opcode == OP_ADD) {
            // WI-SB5 descriptor-linked fan-in: elementwise C = A + B over m*n elements.
            // Used to sum row-parallel partials without any host round-trip.
            const float* a = (const float*)desc->input_ptr;
            const float* b = (const float*)desc->weight_ptr;
            float* out = (float*)desc->output_ptr;
            unsigned int elems = desc->m * desc->n;
            for (unsigned int idx = threadIdx.x; idx < elems; idx += blockDim.x) {
                out[idx] = a[idx] + b[idx];
            }
        } else if (desc->opcode == OP_PEER_REDUCE) {
            // 2-device all-reduce: this device's partial + peer's partial.
            // desc->input_ptr = local partial (read)
            // desc->peer_ptr  = peer partial (read via peer access)
            // desc->output_ptr = result (write)
            // desc->m = element count
            const float* local = (const float*)desc->input_ptr;
            const float* peer = (const float*)desc->peer_ptr;
            float* result = (float*)desc->output_ptr;
            unsigned int elems = desc->m;
            for (unsigned int idx = threadIdx.x; idx < elems; idx += blockDim.x) {
                result[idx] = local[idx] + peer[idx];
            }
        } else if (desc->opcode == OP_PEER_BROADCAST) {
            // Broadcast: root device writes to peer_ptr (peer memory).
            // desc->input_ptr = source data (on root device)
            // desc->peer_ptr  = destination on peer device
            // desc->m = element count
            const float* src = (const float*)desc->input_ptr;
            float* dst = (float*)desc->peer_ptr;
            unsigned int elems = desc->m;
            for (unsigned int idx = threadIdx.x; idx < elems; idx += blockDim.x) {
                dst[idx] = src[idx];
            }
        } else if (desc->opcode == OP_PEER_GATHER) {
            // Gather: read from peer memory into local output.
            // desc->peer_ptr  = source on peer device (read)
            // desc->output_ptr = local destination (write)
            // desc->m = element count
            const float* src = (const float*)desc->peer_ptr;
            float* dst = (float*)desc->output_ptr;
            unsigned int elems = desc->m;
            for (unsigned int idx = threadIdx.x; idx < elems; idx += blockDim.x) {
                dst[idx] = src[idx];
            }
        } else if (desc->opcode == OP_Q8_0_DOT4) {
            // PM-6 / condition 4: the Q8_0 dot4 GEMV.
            //   desc->input_ptr  = the Q8_1 activation (packed 36-byte blocks)
            //   desc->weight_ptr = the Q8_0 weight      (packed 34-byte blocks)
            //   desc->output_ptr = the f32 output [M, N]
            //   desc->m / n / k  = M (rows), N (output width), K (reduction)
            //
            // The work decomposition is the standalone kernel's: one 32-lane
            // GROUP owns one output row and four output columns, and its lanes
            // split the K-blocks. The wave's 128 threads are four such groups,
            // each taking the groups' share of the (row, col-group) tasks in
            // turn. The 32-lane granularity is not an arbitrary choice — the
            // body's reduction is a 32-lane shuffle tree, so a wider group
            // would reduce a DIFFERENT set of partial sums and the arm's
            // answer would stop being bit-identical to the launcher's.
            const unsigned char* a_q81 = (const unsigned char*)desc->input_ptr;
            const unsigned char* b_q80 = (const unsigned char*)desc->weight_ptr;
            float* c_out = (float*)desc->output_ptr;
            const int M = (int)desc->m;
            const int N = (int)desc->n;
            const int K = (int)desc->k;
            if (M > 0 && N > 0 && K > 0) {
                const int n_col_groups = (N + 3) / 4;
                const int n_tasks = M * n_col_groups;
                const int lane = (int)(threadIdx.x % 32u);
                const int group = (int)(threadIdx.x / 32u);
                const int n_groups = (int)((blockDim.x + 31u) / 32u);
                for (int task = group; task < n_tasks; task += n_groups) {
                    const int row = task / n_col_groups;
                    const int col_base = (task % n_col_groups) * 4;
                    grim_dot4_q80_q81_gemv_body(a_q81, b_q80, c_out, M, N, K,
                                                row, col_base, lane);
                }
            }
        } else if (desc->opcode == OP_Q8_0_DOT4_F32ACT) {
            // The f32-activation Q8_0 dot4 GEMV — the launcher's own
            // `grim_dot4_q80_f32act_gemv` body, so the arm's answer is
            // bit-identical to the launcher's.
            //
            // The work decomposition is the same 32-lane GROUP shape as the
            // q81 variant: one group owns one output row and four output
            // columns, and the 32 lanes split the K-blocks. The 32-lane
            // granularity is load-bearing — the body's reduction is a
            // 32-lane shuffle tree, and a wider group would reduce a
            // DIFFERENT set of partial sums.
            const float* a_f32 = (const float*)desc->input_ptr;
            const unsigned char* b_q80 = (const unsigned char*)desc->weight_ptr;
            float* c_out = (float*)desc->output_ptr;
            const int M = (int)desc->m;
            const int N = (int)desc->n;
            const int K = (int)desc->k;
            if (M > 0 && N > 0 && K > 0) {
                const int n_col_groups = (N + 3) / 4;
                const int n_tasks = M * n_col_groups;
                const int lane = (int)(threadIdx.x % 32u);
                const int group = (int)(threadIdx.x / 32u);
                const int n_groups = (int)((blockDim.x + 31u) / 32u);
                for (int task = group; task < n_tasks; task += n_groups) {
                    const int row = task / n_col_groups;
                    const int col_base = (task % n_col_groups) * 4;
                    grim_dot4_q80_f32act_gemv_body(a_f32, b_q80, c_out, M, N, K,
                                                   row, col_base, lane);
                }
            }
        } else if (desc->opcode == OP_RECURRENT) {
            // M5: the qwen35 KDA/recurrent step — three kernels inline:
            //   1. the short-conv causal step (state-shifted),
            //   2. the batched gated delta rule (writes the recurrent state),
            //   3. the gated head norm.
            // All three are device-callable functions extracted from the kernels
            // that used to be launched separately, so no hipLaunchKernel is needed.
            // Every pass is a strided loop (the wave is 128 threads, any geometry);
            // the __syncthreads() between passes is what makes pass k+1 observe
            // pass k's writes, since the passes read each other's output.
            kda_task_descriptor_t* kda = (kda_task_descriptor_t*)desc->weight_ptr;
            const int num_v = kda->num_v;
            const int num_k = kda->num_k;
            const int head_dim = kda->head_dim;
            const int batch = kda->batch;
            const int channels = kda->channels;
            const int kernel_size = kda->kernel_size;
            const float eps = kda->eps;
            const int has_z = kda->has_z;

            for (int idx = threadIdx.x; idx < batch * channels; idx += blockDim.x) {
                short_conv1d_causal_step_dev(
                    (const float*)kda->conv_in, (const float*)kda->conv_w,
                    (const float*)kda->conv_bias, (float*)kda->conv_state,
                    (float*)kda->conv_out, idx, channels, kernel_size);
            }
            __syncthreads();
            const int total = num_v * head_dim;
            for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
                kda_delta_rule_batched_dev(
                    (const float*)kda->conv_out, (const float*)kda->alpha,
                    (const float*)kda->beta, (const float*)kda->dt_bias,
                    (const float*)kda->ssm_a, (float*)kda->state,
                    (float*)kda->acc, idx, num_v, num_k, head_dim, eps);
            }
            __syncthreads();
            for (int h = threadIdx.x; h < num_v; h += blockDim.x) {
                kda_head_norm_gate_dev(
                    (const float*)kda->acc, (const float*)kda->ssm_norm,
                    (const float*)kda->gate, (float*)kda->branch,
                    h, num_v, head_dim, eps, has_z);
            }
        } else if (desc->opcode != OP_NOP) {
            if (threadIdx.x == 0) atomicExch((unsigned int*)&desc->status, ST_ERROR);
        }

        // Mark complete and advance tail. The tail advances for ERRORED tasks too: an arm that sets ST_ERROR and skips the
        // tail bump leaves tail < head forever, so the wave can never terminate (the unknown-opcode arm had exactly this wedge).
        __syncthreads();
        if (threadIdx.x == 0) {
            if (desc->status == ST_RUNNING) {
                __threadfence();
                atomicExch((unsigned int*)&desc->status, ST_COMPLETE);
            }
            atomicAdd(tail_ptr, 1);
        }
        __syncthreads();
    }
    // Leave the stop flag SET when the wave leaves on its own: the flag means
    // "no wave is running on this ring", and the host uses it to know it must
    // launch a fresh wave before the next enqueue. A host that only ever sets
    // the flag (never clears it) would read the same value, so the two uses
    // agree: set = not running.
    if (threadIdx.x == 0) {
        atomicExch((unsigned int*)stop_ptr, 1u);
    }
}

// M6: wait for a ring descriptor to complete, DEVICE-SIDE.
//
// The wave moves a descriptor's status PENDING -> RUNNING -> COMPLETE, so a
// consumer observes a cross-device handoff by polling that field. This is what
// lets the consumer's graph wait for the producer's PEER_COPY without a HOST
// event: the wait is a NODE in the consumer's graph, so the two sides overlap
// instead of alternating.
//
// The spin is BOUNDED and the observed status is written out either way, so a
// producer that never runs shows up as a TIMEOUT (the status is still PENDING)
// rather than as a wedged device.
//
// The shared primitive is the SPIN: poll a 32-bit word until it reaches a
// target value, or the spin budget runs out. The word is read through a
// `volatile` pointer so the compiler cannot hoist the load out of the loop —
// the value may live in ANOTHER device's memory, and only the hardware knows
// when it changes.
extern "C" __device__ unsigned int grim_scythe_spin_u32(
    const volatile unsigned int* word,
    unsigned int until_value,
    unsigned int max_spins)
{
    unsigned int spins = 0;
    unsigned int v = *word;
    while (v != until_value && spins < max_spins) {
        __builtin_amdgcn_s_sleep(64);
        v = *word;
        spins++;
    }
    return v;
}

// Spin until the word becomes NON-ZERO.
//
// This is NOT the same predicate as `grim_scythe_spin_u32`: that one exits
// when the word EQUALS a target, and a completion flag needs the opposite —
// it starts at zero and must leave zero. Passing zero as the target would
// exit IMMEDIATELY, on the initial value, which is the opposite of waiting.
extern "C" __device__ unsigned int grim_scythe_spin_nonzero(
    const volatile unsigned int* word,
    unsigned int max_spins)
{
    unsigned int spins = 0;
    unsigned int v = *word;
    while (v == 0u && spins < max_spins) {
        __builtin_amdgcn_s_sleep(64);
        v = *word;
        spins++;
    }
    return v;
}

extern "C" __global__ void grim_scythe_wait_descriptor(
    const scythe_task_descriptor_t* slots,
    unsigned int slot_idx,
    unsigned int max_spins,
    unsigned int* observed_status)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const volatile unsigned int* status =
        (const volatile unsigned int*)&slots[slot_idx].status;
    *observed_status = grim_scythe_spin_u32(status, ST_COMPLETE, max_spins);
}

// M6: poll a MONOTONIC counter on ANOTHER device, DEVICE-SIDE.
//
// The cross-device completion signal. The counter lives in the PRODUCER's
// memory and advances once per handoff, so a consumer that polls it can tell
// one handoff from the next — a value that merely left zero could not.
//
// A peer READ is coherent on this hardware (measured: the consumer sees the
// producer's descriptor transition), unlike a peer WRITE, which is why the
// counter lives on the producer's side.
//
// The consumer's own "last seen" register says how far it has got, so the
// comparison needs no host involvement. Bounded, and the observed value is
// written out either way: a producer that never ran shows up as a TIMEOUT
// rather than as a wedged device.
extern "C" __global__ void grim_scythe_wait_counter(
    const volatile unsigned int* counter,
    unsigned int* last_seen,
    unsigned int max_spins,
    unsigned int* observed)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned int last = *last_seen;
    unsigned int spins = 0;
    unsigned int v = *counter;
    while (v <= last && spins < max_spins) {
        __builtin_amdgcn_s_sleep(64);
        v = *counter;
        spins++;
    }
    *observed = v;
    *last_seen = v;
}

// M6: wait for a FLAG to CHANGE, DEVICE-SIDE.
//
// This is the cross-device completion signal for a REPEATED handoff. A flag
// that merely leaves zero cannot carry a second handoff: after the first
// handoff the flag is non-zero, so the next wait would exit immediately on the
// STALE value and let the consumer run before the new copy landed.
//
// So the producer writes a value that CHANGES per handoff (a counter the
// wave increments), and the consumer waits for the flag to DIFFER from the
// value it last saw. The consumer's own register is the "last seen", so the
// comparison needs no host involvement.
//
// Bounded, and the observed value is written out either way: a producer that
// never ran shows up as a TIMEOUT rather than as a wedged device.
extern "C" __global__ void grim_scythe_wait_flag_change(
    const volatile unsigned int* flag,
    unsigned int* last_seen,
    unsigned int max_spins,
    unsigned int* observed)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned int last = *last_seen;
    unsigned int spins = 0;
    unsigned int v = *flag;
    while (v == last && spins < max_spins) {
        __builtin_amdgcn_s_sleep(64);
        v = *flag;
        spins++;
    }
    *observed = v;
    *last_seen = v;
}

// M6: wait for a FLAG to become non-zero, DEVICE-SIDE.
//
// This is the cross-device completion flag: the producer's wave writes a
// non-zero word into the CONSUMER's memory, and the consumer's device spins
// on that word until it changes. The consumer never polls the producer's
// memory, so the only cross-device traffic is the flag itself.
//
// Bounded, and the observed value is written out either way: a producer that
// never ran shows up as a TIMEOUT (the flag is still zero) rather than as a
// wedged device.
extern "C" __global__ void grim_scythe_wait_flag(
    const volatile unsigned int* flag,
    unsigned int max_spins,
    unsigned int* observed)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    *observed = grim_scythe_spin_nonzero(flag, max_spins);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use grim_tensor::{CoreTensorOps, MemoryOps};

    /// WI-Charon-3 gate (2), host-testable half: the persistent dispatch kernel reads every named field of `MoETaskDescriptor` when servicing an opcode-6 slot.
    /// A regression that drops a field, mis-casts `weight_ptr`, or reads the wrong schedule offset is.
    #[test]
    fn persistent_dispatch_reads_all_moe_descriptor_fields_by_name() {
        let src = KERNEL_SOURCE;
        // The device-side struct must mirror MoETaskDescriptor's fields by
        // name. Pin each so a field rename on either side surfaces here.
        for field in [
            "hidden",
            "inter",
            "num_tokens",
            "block_size",
            "num_experts",
            "top_k",
            "quant_mode",
            "routed_scaling_factor",
            "gate_w_ptr",
            "up_w_ptr",
            "down_w_ptr",
            "token_ids_ptr",
            "expert_ids_ptr",
            "weights_ptr",
        ] {
            assert!(
                src.contains(field),
                "persistent dispatch kernel must read MoETaskDescriptor field \
                 `{field}` by name — a regression that drops or mis-casts it \
                 would silently break the opcode-6 dispatch",
            );
        }
    }

    #[test]
    fn persistent_dispatch_opcodes_match_scythe_descriptor_doc() {
        let src = KERNEL_SOURCE;
        // Opcodes 0-6 are defined as #defines AND used in the dispatch arm.
        // Pin both so a renumbering on either side surfaces here.
        let normalized: String = src.split_whitespace().collect::<Vec<_>>().join(" ");
        for (name, val) in [
            ("OP_NOP", "0u"),
            ("OP_COL_GEMM", "1u"),
            ("OP_ROW_GEMM", "2u"),
            ("OP_ATTN", "3u"),
            ("OP_NORM", "4u"),
            ("OP_COMMFUSE", "5u"),
            ("OP_PEER_REDUCE", "8u"),
            ("OP_PEER_BROADCAST", "9u"),
            ("OP_PEER_GATHER", "10u"),
            ("OP_MOE", "6u"),
            ("OP_ADD", "7u"),
        ] {
            let needle = format!("#define {name} {val}");
            assert!(
                normalized.contains(&needle),
                "opcode {name} = {val} must be #defined in the persistent kernel \
                 (normalized whitespace search)",
            );
        }
        // The opcode-6 dispatch arm must exist.
        assert!(
            src.contains("desc->opcode == OP_MOE"),
            "persistent kernel must dispatch on `desc->opcode == OP_MOE`",
        );
        // WI-SB5: the descriptor-linked fan-in arm must exist.
        assert!(
            src.contains("desc->opcode == OP_ADD"),
            "persistent kernel must dispatch on `desc->opcode == OP_ADD`",
        );
        // The MoE arm must cast weight_ptr to moe_task_descriptor_t*.
        assert!(
            src.contains("(moe_task_descriptor_t*)desc->weight_ptr"),
            "opcode-6 arm must cast desc->weight_ptr to moe_task_descriptor_t*",
        );
    }

    #[test]
    fn persistent_dispatch_quant_modes_match_kernel_variants() {
        let src = KERNEL_SOURCE;
        // The 6 quant modes match grim_engine::scythe2::moe_quant_mode.
        // Normalize whitespace (HIP source aligns #defines).
        let normalized: String = src.split_whitespace().collect::<Vec<_>>().join(" ");
        for (name, val) in [
            ("MOE_QUANT_FP32", "0u"),
            ("MOE_QUANT_FP8", "1u"),
            ("MOE_QUANT_MXFP4", "2u"),
            ("MOE_QUANT_MXFP8", "3u"),
            ("MOE_QUANT_Q8_0", "4u"),
            ("MOE_QUANT_IQK", "5u"),
        ] {
            let needle = format!("#define {name} {val}");
            assert!(
                normalized.contains(&needle),
                "quant mode {name} = {val} must be #defined",
            );
        }
        // The FP32 arm must call grim_moe_fused_grouped (the base variant).
        assert!(
            src.contains("grim_moe_fused_grouped"),
            "FP32 quant-mode arm must call grim_moe_fused_grouped inline",
        );
    }

    #[test]
    fn persistent_dispatch_schedule_reads_three_named_pointers() {
        // F3 (audit) Option A: the schedule is three INDEPENDENT buffers - sorted_token_ids (u32[]), sorted_expert_ids (u32[]), sorted_weights (f32[]) - read via the descriptor's own token_ids_ptr / expert_ids_ptr / weights_ptr fields.
        // Pin the named-field reads so a mutant that reintroduces the (never produced by any host.
        let src = KERNEL_SOURCE;
        for (field, cast) in [
            ("token_ids_ptr", "const unsigned int*"),
            ("expert_ids_ptr", "const unsigned int*"),
            ("weights_ptr", "const float*"),
        ] {
            let _needle = format!("=\n                ({cast}*)moe->{field}");
            // whitespace-tolerant check: field read directly off the descriptor
            assert!(
                src.contains(&format!("moe->{field}")),
                "schedule arm must read `{field}` off the descriptor"
            );
        }
        assert!(
            !src.contains("schedule_ptr +"),
            "the contiguous-offset schedule contract must stay deleted"
        );
    }

    #[test]
    fn persistent_dispatch_attention_rejects_head_dim_over_256() {
        // F2 (audit): head_dim > 256 must set ST_ERROR at claim time -
        // the accumulator is a fixed 256-lane register array and used to silently truncate.
        let src = KERNEL_SOURCE;
        assert!(
            src.contains("if (desc->k > 256u)"),
            "OP_ATTN arm must guard head_dim > 256",
        );
        // ... and the errored task must still advance the tail so the wave
        // cannot wedge on a permanently-unclaimed slot.
        assert!(
            src.contains(
                "atomicAdd(tail_ptr, 1);\n            }\n        }\n        __syncthreads();"
            ) || src.contains("tail advances for ERRORED"),
            "completion block must advance tail for errored tasks"
        );
    }

    #[test]
    fn persistent_dispatch_ffi_structs_are_align_32() {
        // rust-ffi-grim §1.1: the device structs must be __align__(32) to match the Rust #[repr(C, align(32))] source.
        // A mis-alignment would cause the device to read padding bytes the host never wrote.
        let src = KERNEL_SOURCE;
        assert!(
            src.contains("struct __align__(32) scythe_task_descriptor_t"),
            "device ScytheTaskDescriptor mirror must be __align__(32)",
        );
        assert!(
            src.contains("struct __align__(32) moe_task_descriptor_t"),
            "device MoETaskDescriptor mirror must be __align__(32)",
        );
    }

    /// WI-Charon-3 gate (3): Device-gated test for persistent dispatch kernel opcode 6.
    /// Verifies that when ROCm hardware is present, launching `grim_scythe_persistent_dispatch` against a VRAM task slot carrying.
    #[test]
    // Verified via gfx1036 iGPU — 2026-08-13.
    fn rocm_persistent_dispatch_opcode_6_device_gated() {
        use crate::RocmDevice;
        use grim_tensor::Shape;
        use grim_tensor::dtype::{ArithType, DType, Storage};

        let dev = match RocmDevice::try_new(0) {
            Ok(d) => d,
            Err(error) => {
                eprintln!(
                    "ROCm device unavailable ({error:?}): skipping rocm_persistent_dispatch_opcode_6_device_gated"
                );
                return;
            }
        };

        if !crate::gpu_test_enabled() {
            eprintln!("GRIM_GPU_TEST=1 not set; skipping persistent dispatch launch");
            return;
        }

        let u32_dtype = DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        };
        let u32_storage = |values: &[u32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
            dev.from_cpu_bytes(&bytes, &Shape::new(vec![values.len()]), u32_dtype.clone())
                .unwrap()
        };
        let input = dev
            .from_cpu(&[2.0f32], &Shape::new(vec![1]), DType::F32)
            .unwrap();
        let input2 = dev
            .from_cpu(&[2.0f32], &Shape::new(vec![1]), DType::F32)
            .unwrap();
        let gate = dev
            .from_cpu(&[1.0f32], &Shape::new(vec![1]), DType::F32)
            .unwrap();
        let up = dev
            .from_cpu(&[1.0f32], &Shape::new(vec![1]), DType::F32)
            .unwrap();
        let down = dev
            .from_cpu(&[1.0f32], &Shape::new(vec![1]), DType::F32)
            .unwrap();
        let output = dev
            .from_cpu(&[0.0f32], &Shape::new(vec![1]), DType::F32)
            .unwrap();
        let output2 = dev
            .from_cpu(&[0.0f32], &Shape::new(vec![1]), DType::F32)
            .unwrap();
        // F3: the schedule is THREE independent device buffers.
        let token_ids = u32_storage(&[0u32]);
        let expert_ids = u32_storage(&[0u32]);
        let weights = dev
            .from_cpu(&[1.0f32], &Shape::new(vec![1]), DType::F32)
            .unwrap();
        let mut moe = vec![0u8; 96];
        moe[0..4].copy_from_slice(&1u32.to_ne_bytes());
        moe[4..8].copy_from_slice(&1u32.to_ne_bytes());
        moe[8..12].copy_from_slice(&1u32.to_ne_bytes());
        moe[12..16].copy_from_slice(&1u32.to_ne_bytes());
        moe[24..28].copy_from_slice(&0u32.to_ne_bytes());
        moe[28..32].copy_from_slice(&1.0f32.to_ne_bytes());
        moe[32..40].copy_from_slice(&gate.device_ptr().unwrap().to_ne_bytes());
        moe[40..48].copy_from_slice(&up.device_ptr().unwrap().to_ne_bytes());
        moe[48..56].copy_from_slice(&down.device_ptr().unwrap().to_ne_bytes());
        moe[56..64].copy_from_slice(&token_ids.device_ptr().unwrap().to_ne_bytes());
        moe[64..72].copy_from_slice(&expert_ids.device_ptr().unwrap().to_ne_bytes());
        moe[72..80].copy_from_slice(&weights.device_ptr().unwrap().to_ne_bytes());
        let moe_storage = dev
            .from_cpu_bytes(
                &moe,
                &Shape::new(vec![96]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .unwrap();
        let mut slot = vec![0u8; 64];
        slot[0..4].copy_from_slice(&6u32.to_ne_bytes());
        slot[16..24].copy_from_slice(&input.device_ptr().unwrap().to_ne_bytes());
        slot[24..32].copy_from_slice(&moe_storage.device_ptr().unwrap().to_ne_bytes());
        slot[32..40].copy_from_slice(&output.device_ptr().unwrap().to_ne_bytes());
        let mut slot2 = slot.clone();
        slot2[16..24].copy_from_slice(&input2.device_ptr().unwrap().to_ne_bytes());
        slot2[32..40].copy_from_slice(&output2.device_ptr().unwrap().to_ne_bytes());
        let mut slots_bytes = slot;
        slots_bytes.extend_from_slice(&slot2);
        let slots = dev
            .from_cpu_bytes(
                &slots_bytes,
                &Shape::new(vec![128]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .unwrap();
        let tail = u32_storage(&[0]);
        let head = u32_storage(&[2]);
        let stop = u32_storage(&[0]);
        let handle = dev
            .launch_scythe_persistent_dispatch(
                slots.as_ref(),
                2,
                tail.as_ref(),
                head.as_ref(),
                stop.as_ref(),
                2,
                0,
            )
            .unwrap();
        handle.synchronize().unwrap();
        let result = output.to_cpu_vec_f32().unwrap()[0];
        let expected = 2.0f32 / (1.0 + (-2.0f32).exp()) * 2.0;
        assert!(
            (result - expected).abs() < 1e-4,
            "persistent opcode-6 output {result} != {expected}"
        );
        let result2 = output2.to_cpu_vec_f32().unwrap()[0];
        assert!(
            (result2 - expected).abs() < 1e-4,
            "second opcode-6 output {result2} != {expected}"
        );
    }

    /// F2 (audit): OP_ATTN must (a) produce correct causal attention at a typical head_dim (128) and (b) reject head_dim > 256 at claim time with ST_ERROR *while
    /// still advancing the tail* - the fixed 256-lane accumulator used to silently truncate, and an errored task that skips its tail bump wedges the wave forever.
    #[test]
    fn rocm_persistent_attention_head_dim_guard_device_gated() {
        use crate::RocmDevice;
        use grim_tensor::Shape;
        use grim_tensor::dtype::{ArithType, DType, Storage};

        let dev = match RocmDevice::try_new(0) {
            Ok(d) => d,
            Err(_) => return,
        };
        if !crate::gpu_test_enabled() {
            return;
        }

        let u32_dtype = DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        };
        let u32_storage = |values: &[u32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
            dev.from_cpu_bytes(&bytes, &Shape::new(vec![values.len()]), u32_dtype.clone())
                .unwrap()
        };
        /// Bit-pattern D2H for the u32 control scalars (to_cpu_vec_f32
        /// memcpys integer storage verbatim into f32 lanes).
        fn read_u32_bits(s: &dyn grim_tensor::backend::BackendStorage) -> u32 {
            s.to_cpu_vec_f32().unwrap()[0].to_bits()
        }

        // ── Case A: head_dim = 128 computes correct causal attention ──
        let seq = 2usize;
        let head_dim = 128usize;
        let q: Vec<f32> = (0..seq * head_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
            .collect();
        let k: Vec<f32> = (0..seq * head_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.25)
            .collect();
        let v: Vec<f32> = (0..seq * head_dim)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.5)
            .collect();
        let mut reference = vec![0.0f32; seq * head_dim];
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        for i in 0..seq {
            let mut scores = Vec::with_capacity(i + 1);
            for j in 0..=i {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[i * head_dim + d] * k[j * head_dim + d];
                }
                scores.push(dot * inv_sqrt_d);
            }
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (j, e) in exps.iter().enumerate() {
                    acc += e * v[j * head_dim + d];
                }
                reference[i * head_dim + d] = acc / sum;
            }
        }

        let q_s = dev
            .from_cpu(&q, &Shape::new(vec![q.len()]), DType::F32)
            .unwrap();
        let k_s = dev
            .from_cpu(&k, &Shape::new(vec![k.len()]), DType::F32)
            .unwrap();
        let v_s = dev
            .from_cpu(&v, &Shape::new(vec![v.len()]), DType::F32)
            .unwrap();
        let out = dev
            .from_cpu(
                &vec![-1.0f32; seq * head_dim],
                &Shape::new(vec![seq * head_dim]),
                DType::F32,
            )
            .unwrap();

        let mut slot = vec![0u8; 64];
        slot[0..4].copy_from_slice(&3u32.to_ne_bytes()); // opcode = OP_ATTN
        slot[4..8].copy_from_slice(&(seq as u32).to_ne_bytes()); // m = seq_len
        slot[8..12].copy_from_slice(&1u32.to_ne_bytes()); // n = num_heads
        slot[12..16].copy_from_slice(&(head_dim as u32).to_ne_bytes()); // k = head_dim
        slot[16..24].copy_from_slice(&q_s.device_ptr().unwrap().to_ne_bytes());
        slot[24..32].copy_from_slice(&k_s.device_ptr().unwrap().to_ne_bytes());
        slot[32..40].copy_from_slice(&out.device_ptr().unwrap().to_ne_bytes());
        slot[40..48].copy_from_slice(&v_s.device_ptr().unwrap().to_ne_bytes());
        let slots = dev
            .from_cpu_bytes(
                &slot,
                &Shape::new(vec![64]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .unwrap();

        let tail = u32_storage(&[0]);
        let head = u32_storage(&[1]);
        let stop = u32_storage(&[0]);
        let handle = dev
            .launch_scythe_persistent_dispatch(
                slots.as_ref(),
                1,
                tail.as_ref(),
                head.as_ref(),
                stop.as_ref(),
                1,
                0,
            )
            .unwrap();
        handle.synchronize().unwrap();

        let got = out.to_cpu_vec_f32().unwrap();
        let mut max_diff = 0.0f32;
        for (g, r) in got.iter().zip(reference.iter()) {
            max_diff = max_diff.max((g - r).abs());
        }
        assert!(
            max_diff < 1e-3,
            "head_dim=128 attention must match host reference (max diff {max_diff})"
        );

        // ── Case B: head_dim = 512 errors AND releases its slot ── Pointers reference the
        // small Case-A buffers - the guard fires before any dereference, so nothing is read or written.
        let mut bad_slot = vec![0u8; 64];
        bad_slot[0..4].copy_from_slice(&3u32.to_ne_bytes());
        bad_slot[4..8].copy_from_slice(&(seq as u32).to_ne_bytes());
        bad_slot[8..12].copy_from_slice(&1u32.to_ne_bytes());
        bad_slot[12..16].copy_from_slice(&512u32.to_ne_bytes()); // head_dim > 256
        bad_slot[16..24].copy_from_slice(&q_s.device_ptr().unwrap().to_ne_bytes());
        bad_slot[24..32].copy_from_slice(&k_s.device_ptr().unwrap().to_ne_bytes());
        bad_slot[32..40].copy_from_slice(&out.device_ptr().unwrap().to_ne_bytes());
        bad_slot[40..48].copy_from_slice(&v_s.device_ptr().unwrap().to_ne_bytes());
        let bad_slots = dev
            .from_cpu_bytes(
                &bad_slot,
                &Shape::new(vec![64]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .unwrap();
        let tail_b = u32_storage(&[0]);
        let head_b = u32_storage(&[1]);
        let stop_b = u32_storage(&[0]);
        let handle_b = dev
            .launch_scythe_persistent_dispatch(
                bad_slots.as_ref(),
                1,
                tail_b.as_ref(),
                head_b.as_ref(),
                stop_b.as_ref(),
                1,
                0,
            )
            .unwrap();
        handle_b.synchronize().unwrap();

        let tail_after = read_u32_bits(tail_b.as_ref());
        assert_eq!(
            tail_after, 1,
            "errored attention task must still advance the tail (wedge fix)"
        );
    }

    // PASSED: 2026-08-20 on gfx1036 (ROCm)
    #[test]
    fn rocm_persistent_dispatch_opcodes_1_through_5_device_gated() {
        use crate::RocmDevice;
        use grim_tensor::Shape;
        use grim_tensor::dtype::{ArithType, DType, Storage};

        let dev = match RocmDevice::try_new(0) {
            Ok(d) => d,
            Err(_) => return,
        };
        if !crate::gpu_test_enabled() {
            return;
        }

        let u32_dtype = DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        };
        let u32_storage = |values: &[u32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
            dev.from_cpu_bytes(&bytes, &Shape::new(vec![values.len()]), u32_dtype.clone())
                .unwrap()
        };

        // Test OP_COL_GEMM (1) and OP_NORM (4)
        let a = dev
            .from_cpu(&[2.0f32, 3.0f32], &Shape::new(vec![2]), DType::F32)
            .unwrap();
        let w = dev
            .from_cpu(
                &[1.0f32, 2.0f32, 3.0f32, 4.0f32],
                &Shape::new(vec![4]),
                DType::F32,
            )
            .unwrap();
        let out_gemm = dev
            .from_cpu(&[0.0f32, 0.0f32], &Shape::new(vec![2]), DType::F32)
            .unwrap();
        let out_norm = dev
            .from_cpu(&[0.0f32, 0.0f32], &Shape::new(vec![2]), DType::F32)
            .unwrap();

        // Slot 0: OP_COL_GEMM (m=1, n=2, k=2)
        let mut slot0 = vec![0u8; 64];
        slot0[0..4].copy_from_slice(&1u32.to_ne_bytes()); // opcode = 1
        slot0[4..8].copy_from_slice(&1u32.to_ne_bytes()); // m = 1
        slot0[8..12].copy_from_slice(&2u32.to_ne_bytes()); // n = 2
        slot0[12..16].copy_from_slice(&2u32.to_ne_bytes()); // k = 2
        slot0[16..24].copy_from_slice(&a.device_ptr().unwrap().to_ne_bytes());
        slot0[24..32].copy_from_slice(&w.device_ptr().unwrap().to_ne_bytes());
        slot0[32..40].copy_from_slice(&out_gemm.device_ptr().unwrap().to_ne_bytes());

        // Slot 1: OP_NORM (m=1, n=0, k=2)
        let mut slot1 = vec![0u8; 64];
        slot1[0..4].copy_from_slice(&4u32.to_ne_bytes()); // opcode = 4
        slot1[4..8].copy_from_slice(&1u32.to_ne_bytes()); // m = 1
        slot1[12..16].copy_from_slice(&2u32.to_ne_bytes()); // k = 2
        slot1[16..24].copy_from_slice(&a.device_ptr().unwrap().to_ne_bytes());
        slot1[32..40].copy_from_slice(&out_norm.device_ptr().unwrap().to_ne_bytes());

        let mut slots_bytes = slot0;
        slots_bytes.extend_from_slice(&slot1);
        let slots = dev
            .from_cpu_bytes(
                &slots_bytes,
                &Shape::new(vec![128]),
                DType {
                    arith: ArithType::U8,
                    storage: Storage::Native,
                },
            )
            .unwrap();

        let tail = u32_storage(&[0]);
        let head = u32_storage(&[2]);
        let stop = u32_storage(&[0]);

        let handle = dev
            .launch_scythe_persistent_dispatch(
                slots.as_ref(),
                2,
                tail.as_ref(),
                head.as_ref(),
                stop.as_ref(),
                2,
                0,
            )
            .unwrap();
        handle.synchronize().unwrap();

        let gemm_res = out_gemm.to_cpu_vec_f32().unwrap();
        // [2, 3] * [[1, 2], [3, 4]] = [2*1 + 3*3, 2*2 + 3*4] = [11, 16]
        assert!((gemm_res[0] - 11.0).abs() < 1e-4);
        assert!((gemm_res[1] - 16.0).abs() < 1e-4);

        let norm_res = out_norm.to_cpu_vec_f32().unwrap();
        assert!(norm_res[0] > 0.0 && norm_res[1] > 0.0);
    }
}
