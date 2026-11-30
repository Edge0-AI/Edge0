// Cache the prefill GEMM's existing FP16 weight operand once per layer.
// The expert bytes, scales, dequantization and the K tile of the GEMM stay the same.
struct LatentPromptQ3Args { uint width, ff, row_bytes, expert_bytes; };

// The SSD-streaming arena (as in moe_mm.metal): with function constant 20, expert e's slot is smap[e] in the chunks
// experts, W1..W3; an expert of the layer that is not in the arena (smap ~0: no token of the chunk routes to it) is
// not staged.
#ifndef STRATA_ARENA_METAL
#define STRATA_ARENA_METAL
constant bool kArenaFc [[function_constant(20)]];
constant bool kArena = is_function_constant_defined(kArenaFc) && kArenaFc;
static inline device const uchar* arena_slot(uint v, device const uchar* W, device const uchar* W1, device const uchar* W2,
                                             device const uchar* W3) {
    const uint c = v >> 28;
    device const uchar* b = c == 0 ? W : (c == 1 ? W1 : (c == 2 ? W2 : W3));
    return b + (ulong)(v & 0x0FFFFFFFu) * 16384ul;
}
#endif

template <int F>
kernel void latent_prompt_stage(device const uchar* experts [[buffer(0)]],
                                device half* weights [[buffer(1)]],
                                constant LatentPromptQ3Args& a [[buffer(2)]],
                                device const uint* smap [[buffer(3)]], device const uchar* W1 [[buffer(4)]],
                                device const uchar* W2 [[buffer(5)]], device const uchar* W3 [[buffer(6)]],
                                uint2 gid [[thread_position_in_grid]]) {
    const uint units = a.width / 32;
    if (gid.x >= 2 * a.ff * units) return;
    const uint row = gid.x / units, unit = gid.x % units;
    const uint expert = gid.y;
    if (kArena && smap[expert] == 0xFFFFFFFFu) return;   // (the whole threadgroup: one expert per grid row)
    const device uchar* base = kArena ? arena_slot(smap[expert], experts, W1, W2, W3) : experts + ulong(expert) * a.expert_bytes;
    const device uchar* source = base + row * a.row_bytes;
    device half* output = weights + ulong(expert * 2 * a.ff + row) * a.width;
    threadgroup uint table[1];
    float values[32];
    int lo, hi;
    DW<F>::run(source, unit, 0, values, lo, hi, table);
    for (uint j = 0; j < 16; j += 4) {
        *(device half4*)(output + lo + j) = half4(values[j], values[j + 1], values[j + 2], values[j + 3]);
        *(device half4*)(output + hi + j) = half4(values[16 + j], values[16 + j + 1], values[16 + j + 2], values[16 + j + 3]);
    }
}

// F is the experts' format: NVFP4 scales the two sums by the expert's {s_gate, s_up} (buffer 5, the expert file; with the
// arena, the expert's slot: buffers 6..9 as in latent_prompt_stage).
// Uses 32x128 tile + MPP dynamic_length_v<int> + 4 simdgroups (128 threads), reusing one 16 KB TG buffer for gate then up.
template <int F>
kernel void latent_prompt_gu_f16(device const half* weights [[buffer(0)]],
                                 device const half* input [[buffer(1)]],
                                 device half* middle [[buffer(2)]],
                                 device const int2* tiles [[buffer(3)]],
                                 constant MmArgs& a [[buffer(4)]],
                                 device const uchar* experts [[buffer(5)]],
                                 device const uint* smap [[buffer(6)]], device const uchar* W1 [[buffer(7)]],
                                 device const uchar* W2 [[buffer(8)]], device const uchar* W3 [[buffer(9)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int rows = 32, cols = 128;
    threadgroup float out_buf[rows * cols];
    const int2 tile = tiles[tg.y];
    const int row0 = tile.y, f0 = int(tg.x) * cols;
    device half* gate = (device half*)weights + ulong(tile.x * 2 * a.n_ff) * a.n_embd;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> x(
        (device half*)input, dextents<int32_t, 2>(a.n_embd, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> g(gate, dextents<int32_t, 2>(a.n_embd, a.n_ff));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> u(
        gate + ulong(a.n_ff) * a.n_embd, dextents<int32_t, 2>(a.n_embd, a.n_ff));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(out_buf, dextents<int32_t, 2>(cols, rows));
    constexpr auto desc = matmul2d_descriptor(rows, cols, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    float2 scale = float2(1.0f);
    if (F == T_NVFP4) {
        device const uchar* E = kArena ? arena_slot(smap[tile.x], experts, W1, W2, W3) : experts + ulong(tile.x) * a.gu_stride;
        device const float* tail = expert_tail(E, a);
        scale = float2(tail[0], tail[1]);
    }
    auto mA = x.slice(0, row0);
    auto mG = g.slice(0, f0);
    op.run(mA, mG, tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < rows * cols; i += 128) {
        float value = out_buf[i];
        if (F == T_NVFP4) value *= scale.x;
        middle[ulong(row0 + i / cols) * a.n_ff + f0 + i % cols] = half(value / (1.0f + exp(-value)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mU = u.slice(0, f0);
    op.run(mA, mU, tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < rows * cols; i += 128) {
        float up = out_buf[i];
        if (F == T_NVFP4) up *= scale.y;
        const ulong idx = ulong(row0 + i / cols) * a.n_ff + f0 + i % cols;
        middle[idx] = half(float(middle[idx]) * up);
    }
}

struct LatentPromptDnStageArgs { uint width, ff, row_bytes, expert_bytes, down_off; };

template <int F>
kernel void latent_prompt_stage_dn(device const uchar* experts [[buffer(0)]],
                                   device half* weights [[buffer(1)]],
                                   constant LatentPromptDnStageArgs& a [[buffer(2)]],
                                   uint2 gid [[thread_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint table[fmt<F>::TAB];
    load_tab<F>(table, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint units = a.ff / 32;
    if (gid.x >= a.width * units) return;
    const uint row = gid.x / units, unit = gid.x % units;
    const uint expert = gid.y;
    const device uchar* source = experts + ulong(expert) * a.expert_bytes + a.down_off + ulong(row) * a.row_bytes;
    device half* output = weights + ulong(expert * a.width + row) * a.ff;
    float values[32];
    int lo, hi;
    DW<F>::run(source, unit, 0, values, lo, hi, table);
    for (uint j = 0; j < 16; j += 4) {
        *(device half4*)(output + lo + j) = half4(values[j], values[j + 1], values[j + 2], values[j + 3]);
        *(device half4*)(output + hi + j) = half4(values[16 + j], values[16 + j + 1], values[16 + j + 2], values[16 + j + 3]);
    }
}

template <int F>
kernel void latent_prompt_dn_f16(device const half* weights [[buffer(0)]],
                                 device const half* middle [[buffer(1)]],
                                 device float* out_ye [[buffer(2)]],
                                 device const int2* tiles [[buffer(3)]],
                                 constant MmArgs& a [[buffer(4)]],
                                 device const uchar* experts [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int rows = 32, cols = 128;
    threadgroup float out_y[rows * cols];
    const int2 tile = tiles[tg.y];
    const int row0 = tile.y, d0 = int(tg.x) * cols;
    device half* dn = (device half*)weights + ulong(tile.x * a.n_embd) * a.n_ff;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> h(
        (device half*)middle, dextents<int32_t, 2>(a.n_ff, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> w(dn, dextents<int32_t, 2>(a.n_ff, a.n_embd));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(out_y, dextents<int32_t, 2>(cols, rows));
    constexpr auto desc = matmul2d_descriptor(rows, cols, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mH = h.slice(0, row0);
    auto mW = w.slice(0, d0);
    op.run(mH, mW, tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = 1.0f;
    if (F == T_NVFP4) {
        device const float* tail = expert_tail(experts + ulong(tile.x) * a.d_stride, a);
        scale = tail[2];
    }
    for (int i = int(tid); i < rows * cols; i += 128) {
        out_ye[ulong(row0 + i / cols) * a.n_embd + d0 + i % cols] = out_y[i] * scale;
    }
}

template [[host_name("latent_prompt_q3_stage")]] kernel decltype(latent_prompt_stage<T_Q3_K>) latent_prompt_stage<T_Q3_K>;
template [[host_name("latent_prompt_nv_stage")]] kernel decltype(latent_prompt_stage<T_NVFP4>) latent_prompt_stage<T_NVFP4>;
template [[host_name("latent_prompt_gu_f16")]] kernel decltype(latent_prompt_gu_f16<T_Q3_K>) latent_prompt_gu_f16<T_Q3_K>;
template [[host_name("latent_prompt_gu_f16_nv")]] kernel decltype(latent_prompt_gu_f16<T_NVFP4>) latent_prompt_gu_f16<T_NVFP4>;
template [[host_name("latent_prompt_iq4_stage_dn")]] kernel decltype(latent_prompt_stage_dn<T_IQ4_NL>) latent_prompt_stage_dn<T_IQ4_NL>;
template [[host_name("latent_prompt_nv_stage_dn")]] kernel decltype(latent_prompt_stage_dn<T_NVFP4>) latent_prompt_stage_dn<T_NVFP4>;
template [[host_name("latent_prompt_dn_f16")]] kernel decltype(latent_prompt_dn_f16<T_IQ4_NL>) latent_prompt_dn_f16<T_IQ4_NL>;
template [[host_name("latent_prompt_dn_f16_nv")]] kernel decltype(latent_prompt_dn_f16<T_NVFP4>) latent_prompt_dn_f16<T_NVFP4>;
