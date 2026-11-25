// The latent routed FFN. Reuse the quantized-row decoders from quant/units.metal.
struct LatentRoutedArgs {
    uint n_tok, groups, hidden, latent, ff, topk, plan_token_entry;
    uint u_row, gu_row, down_row, up_off, down_off, expert_bytes, tail_off;
};

// The SSD-streaming arena (metal/src/engine/stream.cpp; the same block is in moe.metal and moe_mm.metal): with function
// constant 20 set, expert e of the layer lies in an arena slot, smap[e] = (chunk << 28) | its 16 KiB page in that chunk;
// the chunks are the experts buffer and W1..W3.  The slot holds the expert's blob as experts.bin does (gate rows, up rows
// at up_off, down rows at down_off), so only the expert's base address changes.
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

kernel void latent_colscale(device float* projected [[buffer(0)]],
                            device const float* inverse [[buffer(1)]],
                            constant LatentRoutedArgs& a [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    if (i < a.n_tok * a.groups * a.latent) projected[i] *= inverse[i % a.latent];
}

template <int Lanes>
static inline float latent_q3k_dot(device const uchar* row, device const float* x,
                                   uint width, ushort lane, threadgroup const uint* table) {
    float sum = 0.0f;
    for (uint unit = lane; unit < width / 32; unit += Lanes) {
        float codes[32];
        float4 scale;
        Dec<T_Q3_K>::run(row, unit, codes, scale, table);
        float low = 0.0f, high = 0.0f;
        for (uint j = 0; j < 16; ++j) {
            // Dec leaves odd elements in the high byte of each packed ushort.
            const float unpack = (j & 1) ? 1.0f / 256.0f : 1.0f;
            low = fma(codes[j] * unpack - 4.0f, x[32 * unit + j], low);
            high = fma(codes[j + 16] * unpack - 4.0f, x[32 * unit + j + 16], high);
        }
        sum = fma(scale.x, low, fma(scale.y, high, sum));
    }
    return lane_sum<Lanes>(sum);
}

template <int Format, int Lanes = 32>
static inline float latent_32_dot(device const uchar* row, device const float* x,
                                  uint width, ushort lane, threadgroup const uint* table) {
    float sum = 0.0f;
    for (uint unit = lane; unit < width / 32; unit += Lanes) {
        float codes[32];
        const float scale = deq<Format>(row + unit * fmt<Format>::BB, 0, codes, table);
        float dot = 0.0f;
        for (uint j = 0; j < 32; ++j) dot = fma(codes[j], x[32 * unit + j], dot);
        sum = fma(scale, dot, sum);
    }
    return lane_sum<Lanes>(sum);
}

template <int Lanes>
kernel void latent_gate_up(device const uchar* experts [[buffer(0)]],
                           device const int* labels [[buffer(1)]],
                           device const int* ids [[buffer(2)]],
                           device const float* projected [[buffer(3)]],
                           device float* middle [[buffer(4)]],
                           constant LatentRoutedArgs& a [[buffer(5)]],
                           device const uint* smap [[buffer(6)]], device const uchar* W1 [[buffer(7)]],
                           device const uchar* W2 [[buffer(8)]], device const uchar* W3 [[buffer(9)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint table[1];   // Q3_K's decoder does not use a lookup table
    const uint entry = tg.y, row = (4 * tg.x + sg) * (32 / Lanes) + lane / Lanes;
    if (row >= a.ff) return;
    const uint expert = ids[entry], group = labels[expert];
    const uint token = entry / a.topk;
    device const float* x = projected + (token * a.groups + group) * a.latent;
    device const uchar* base = kArena ? arena_slot(smap[expert], experts, W1, W2, W3) : experts + ulong(expert) * a.expert_bytes;
    device const uchar* gate = base + row * a.gu_row;
    const float g = latent_q3k_dot<Lanes>(gate, x, a.latent, lane % Lanes, table);
    const float u = latent_q3k_dot<Lanes>(gate + a.up_off, x, a.latent, lane % Lanes, table);
    if (lane % Lanes == 0) middle[entry * a.ff + row] = (g / (1.0f + exp(-g))) * u;
}

template <int Lanes>
kernel void latent_down(device const uchar* experts [[buffer(0)]],
                        device const int* ids [[buffer(1)]],
                        device const float* middle [[buffer(2)]],
                        device float* output [[buffer(3)]],
                        constant LatentRoutedArgs& a [[buffer(4)]],
                        device const uint* smap [[buffer(5)]], device const uchar* W1 [[buffer(6)]],
                        device const uchar* W2 [[buffer(7)]], device const uchar* W3 [[buffer(8)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]],
                        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint table[fmt<T_IQ4_NL>::TAB];
    load_tab<T_IQ4_NL>(table, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint entry = tg.y, row = (4 * tg.x + sg) * (32 / Lanes) + lane / Lanes;
    if (row >= a.latent) return;
    const uint expert = ids[entry];
    device const uchar* base = kArena ? arena_slot(smap[expert], experts, W1, W2, W3) : experts + ulong(expert) * a.expert_bytes;
    device const uchar* w = base + a.down_off + row * a.down_row;
    const float v = latent_32_dot<T_IQ4_NL, Lanes>(w, middle + entry * a.ff, a.ff, lane % Lanes, table);
    if (lane % Lanes == 0) output[entry * a.latent + row] = v;
}

template <int Format>
kernel void latent_u(device const uchar* weights [[buffer(0)]],
                     device const int* labels [[buffer(1)]],
                     device const int* ids [[buffer(2)]],
                     device const float* route_weight [[buffer(3)]],
                     device const int* plan [[buffer(4)]],
                     device const float* latent_rows [[buffer(5)]],
                     device float* output [[buffer(6)]],
                     constant LatentRoutedArgs& a [[buffer(7)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint table[1];   // Q4_0's and Q8_0's decoders do not use a lookup table
    const uint entry = tg.y, row = 4 * tg.x + sg;
    if (row >= a.hidden) return;
    const uint group = labels[ids[entry]];
    const uint slot = plan[a.plan_token_entry + entry];
    device const uchar* w = weights + (group * a.hidden + row) * a.u_row;
    const float v = latent_32_dot<Format>(w, latent_rows + entry * a.latent, a.latent, lane, table);
    if (lane == 0) output[slot * a.hidden + row] = v * route_weight[entry];
}

// U is linear. Pool route-weighted expert outputs within a group before
// applying that group's U, then sum the projected groups with the shared expert.
kernel void latent_group_reduce(device const int* labels [[buffer(0)]],
                                 device const int* ids [[buffer(1)]],
                                 device const float* route_weight [[buffer(2)]],
                                 device const float* latent_rows [[buffer(3)]],
                                 device float* group_rows [[buffer(4)]],
                                 device uint* active [[buffer(5)]],
                                 constant LatentRoutedArgs& a [[buffer(6)]],
                                 uint i [[thread_position_in_grid]]) {
    const uint slot = i / a.latent;
    if (slot >= a.n_tok * a.groups) return;
    const uint column = i % a.latent, token = slot / a.groups, group = slot % a.groups;
    float sum = 0.0f;
    bool used = false;
    for (uint rank = 0; rank < a.topk; ++rank) {
        const uint entry = token * a.topk + rank;
        if (uint(labels[ids[entry]]) == group) {
            sum = fma(route_weight[entry], latent_rows[entry * a.latent + column], sum);
            used = true;
        }
    }
    group_rows[i] = sum;
    if (column == 0) active[slot] = used;
}

template <int Format, int Lanes>
kernel void latent_group_u(device const uchar* weights [[buffer(0)]],
                           device const float* group_rows [[buffer(1)]],
                           device const uint* active [[buffer(2)]],
                           device float* output [[buffer(3)]],
                           constant LatentRoutedArgs& a [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint table[1];
    const uint slot = tg.y, row = (4 * tg.x + sg) * (32 / Lanes) + lane / Lanes;
    if (row >= a.hidden) return;
    float y = 0.0f;
    if (active[slot]) {
        const uint group = slot % a.groups;
        device const uchar* w = weights + (group * a.hidden + row) * a.u_row;
        y = latent_32_dot<Format, Lanes>(w, group_rows + slot * a.latent, a.latent, lane % Lanes, table);
    }
    if (lane % Lanes == 0) output[slot * a.hidden + row] = y;
}

// Multi-token U projection: grid.y = groups (8). Reads U[group][row] ONCE and
// applies it to all active tokens in the verify window (n_tok <= 8), cutting U
// DRAM traffic by up to n_tok x with exact fp32 accumulation.
template <int Format, int Lanes>
kernel void latent_group_u_mt(device const uchar* weights [[buffer(0)]],
                              device const float* group_rows [[buffer(1)]],
                              device const uint* active [[buffer(2)]],
                              device float* output [[buffer(3)]],
                              constant LatentRoutedArgs& a [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint group = tg.y;
    const uint row = (4 * tg.x + sg) * (32 / Lanes) + lane / Lanes;
    if (row >= a.hidden) return;
    const uint li = lane % Lanes;
    const uint ntok = a.n_tok;
    uint active_mask = 0u;
    for (uint t = 0; t < ntok; ++t) {
        if (active[t * a.groups + group]) active_mask |= (1u << t);
    }
    if (active_mask == 0u) {
        if (li == 0) {
            for (uint t = 0; t < ntok; ++t) output[(t * a.groups + group) * a.hidden + row] = 0.0f;
        }
        return;
    }
    float acc[8];
    for (uint t = 0; t < ntok; ++t) acc[t] = 0.0f;
    device const uchar* w = weights + ulong(group * a.hidden + row) * a.u_row;
    const uint n_units = a.latent / 32;
    if (Format == T_Q8_0) {
        for (uint unit = li; unit < n_units; unit += Lanes) {
            device const uchar* b = w + unit * 34;
            const float sc = float(*(device const half*)b);
            device const ushort* p = (device const ushort*)(b + 2);
            half4 q[8];
            for (uint k = 0; k < 8; ++k) {
                const char2 c0 = as_type<char2>(p[2 * k]);
                const char2 c1 = as_type<char2>(p[2 * k + 1]);
                q[k] = half4(half(c0.x), half(c0.y), half(c1.x), half(c1.y));
            }
            for (uint t = 0; t < ntok; ++t) {
                if (!(active_mask & (1u << t))) continue;
                device const float4* xp4 = (device const float4*)(group_rows + (t * a.groups + group) * a.latent + unit * 32);
                float4 s = float4(0.0f);
                for (uint k = 0; k < 8; ++k) s = fma(float4(q[k]), xp4[k], s);
                acc[t] = fma(sc, (s.x + s.y) + (s.z + s.w), acc[t]);
            }
        }
    } else {
        threadgroup uint table[1];
        for (uint unit = li; unit < n_units; unit += Lanes) {
            float codes[32];
            const float sc = deq<Format>(w + unit * fmt<Format>::BB, 0, codes, table);
            for (uint t = 0; t < ntok; ++t) {
                if (!(active_mask & (1u << t))) continue;
                device const float* x = group_rows + (t * a.groups + group) * a.latent + unit * 32;
                float dot = 0.0f;
                for (uint j = 0; j < 32; ++j) dot = fma(codes[j], x[j], dot);
                acc[t] = fma(sc, dot, acc[t]);
            }
        }
    }
    for (uint t = 0; t < ntok; ++t) {
        const float v = (active_mask & (1u << t)) ? lane_sum<Lanes>(acc[t]) : 0.0f;
        if (li == 0) output[(t * a.groups + group) * a.hidden + row] = v;
    }
}

template [[host_name("latent_gate_up")]] kernel decltype(latent_gate_up<32>) latent_gate_up<32>;
template [[host_name("latent_down")]] kernel decltype(latent_down<32>) latent_down<32>;
// Split SIMD-groups into independent rows to avoid inactive lanes in narrow dots.
template [[host_name("latent_gate_up_8")]] kernel decltype(latent_gate_up<8>) latent_gate_up<8>;
template [[host_name("latent_gate_up_4")]] kernel decltype(latent_gate_up<4>) latent_gate_up<4>;
template [[host_name("latent_down_4")]] kernel decltype(latent_down<4>) latent_down<4>;
// D/U is Q4_0 or Q8_0 (STRATA_LATENT_DENSE_FMT).
#define LATENT_U(F, S) \
    template [[host_name("latent_u" S)]] kernel decltype(latent_u<F>) latent_u<F>; \
    template [[host_name("latent_group_u" S)]] kernel decltype(latent_group_u<F, 32>) latent_group_u<F, 32>; \
    template [[host_name("latent_group_u" S "_8")]] kernel decltype(latent_group_u<F, 8>) latent_group_u<F, 8>; \
    template [[host_name("latent_group_u" S "_4")]] kernel decltype(latent_group_u<F, 4>) latent_group_u<F, 4>; \
    template [[host_name("latent_group_u_mt" S "_8")]] kernel decltype(latent_group_u_mt<F, 8>) latent_group_u_mt<F, 8>; \
    template [[host_name("latent_group_u_mt" S "_4")]] kernel decltype(latent_group_u_mt<F, 4>) latent_group_u_mt<F, 4>;
LATENT_U(T_Q4_0, "")
LATENT_U(T_Q8_0, "_q8")

// ---- NVFP4 experts (the block layout is in quant.metal) ---------------------------------------------------------
// The folder has no column scale; each expert's blob ends in {s_gate, s_up, s_down, 0} (float32), applied to the
// projection outputs: gate and up before the SwiGLU, down after it.
// One unit = 32 values = two sub-blocks, so the lane tiling is that of the kernels above.
//
// A code byte holds two values.  As for IQ4_NL, a threadgroup table maps the byte to both (half2 in a word), and the
// bytes are read as 32-bit words: rows, blocks and blobs are all multiples of 4 bytes.  On an M5 Max that is 13% off
// both kernels against a constant 16-entry table read byte by byte; the values and the order of the sums are the same.
constant int NV_TAB_WORDS = 256;
static inline void nv_load_tab(threadgroup uint* tab, ushort tid, ushort nth) {
    for (uint i = tid; i < 256; i += nth) tab[i] = as_type<uint>(half2(half(NV_K[i & 15u]), half(NV_K[i >> 4])));
}

template <int Lanes>
static inline float latent_nv_dot(device const uchar* row, device const float* x, uint width, ushort lane,
                                  threadgroup const uint* tab) {
    float sum = 0.0f;
    for (uint unit = lane; unit < width / 32; unit += Lanes) {
        device const uchar* b = row + (unit >> 1) * 36;
        const uint s = (unit & 1u) * 2u;
        device const uint* q = (device const uint*)(b + 4 + 8 * s);
        const uint scales = *(device const uint*)b >> (8u * s);
        device const float* xu = x + 32 * unit;
        float low = 0.0f, high = 0.0f;
        for (uint k = 0; k < 2; ++k) {
            uint c0 = q[k], c1 = q[2 + k];
            for (uint j = 4 * k; j < 4 * k + 4; ++j) {
                const float2 v0 = float2(as_type<half2>(tab[c0 & 255u])), v1 = float2(as_type<half2>(tab[c1 & 255u]));
                c0 >>= 8;
                c1 >>= 8;
                low = fma(v0.x, xu[j], low);
                low = fma(v0.y, xu[j + 8], low);
                high = fma(v1.x, xu[16 + j], high);
                high = fma(v1.y, xu[24 + j], high);
            }
        }
        sum = fma(nv_scale(scales & 255u), low, fma(nv_scale((scales >> 8) & 255u), high, sum));
    }
    return lane_sum<Lanes>(sum);
}

template <int Lanes>
kernel void latent_gate_up_nv(device const uchar* experts [[buffer(0)]],
                              device const int* labels [[buffer(1)]],
                              device const int* ids [[buffer(2)]],
                              device const float* projected [[buffer(3)]],
                              device float* middle [[buffer(4)]],
                              constant LatentRoutedArgs& a [[buffer(5)]],
                              device const uint* smap [[buffer(6)]], device const uchar* W1 [[buffer(7)]],
                              device const uchar* W2 [[buffer(8)]], device const uchar* W3 [[buffer(9)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]],
                              ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint table[NV_TAB_WORDS];
    nv_load_tab(table, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint entry = tg.y, row = (4 * tg.x + sg) * (32 / Lanes) + lane / Lanes;
    if (row >= a.ff) return;
    const uint expert = ids[entry], group = labels[expert];
    const uint token = entry / a.topk;
    device const float* x = projected + (token * a.groups + group) * a.latent;
    device const uchar* blob = kArena ? arena_slot(smap[expert], experts, W1, W2, W3) : experts + ulong(expert) * a.expert_bytes;
    device const float* tail = (device const float*)(blob + a.tail_off);
    device const uchar* gate = blob + row * a.gu_row;
    const float g = latent_nv_dot<Lanes>(gate, x, a.latent, lane % Lanes, table) * tail[0];
    const float u = latent_nv_dot<Lanes>(gate + a.up_off, x, a.latent, lane % Lanes, table) * tail[1];
    if (lane % Lanes == 0) middle[entry * a.ff + row] = (g / (1.0f + exp(-g))) * u;
}

template <int Lanes>
kernel void latent_down_nv(device const uchar* experts [[buffer(0)]],
                           device const int* ids [[buffer(1)]],
                           device const float* middle [[buffer(2)]],
                           device float* output [[buffer(3)]],
                           constant LatentRoutedArgs& a [[buffer(4)]],
                           device const uint* smap [[buffer(5)]], device const uchar* W1 [[buffer(6)]],
                           device const uchar* W2 [[buffer(7)]], device const uchar* W3 [[buffer(8)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint table[NV_TAB_WORDS];
    nv_load_tab(table, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint entry = tg.y, row = (4 * tg.x + sg) * (32 / Lanes) + lane / Lanes;
    if (row >= a.latent) return;
    const uint expert = ids[entry];
    device const uchar* blob = kArena ? arena_slot(smap[expert], experts, W1, W2, W3) : experts + ulong(expert) * a.expert_bytes;
    device const float* tail = (device const float*)(blob + a.tail_off);
    const float v = latent_nv_dot<Lanes>(blob + a.down_off + row * a.down_row, middle + entry * a.ff, a.ff, lane % Lanes, table);
    if (lane % Lanes == 0) output[entry * a.latent + row] = v * tail[2];
}

template [[host_name("latent_gate_up_nv")]] kernel decltype(latent_gate_up_nv<32>) latent_gate_up_nv<32>;
template [[host_name("latent_gate_up_nv_8")]] kernel decltype(latent_gate_up_nv<8>) latent_gate_up_nv<8>;
template [[host_name("latent_down_nv")]] kernel decltype(latent_down_nv<32>) latent_down_nv<32>;
template [[host_name("latent_down_nv_4")]] kernel decltype(latent_down_nv<4>) latent_down_nv<4>;

kernel void latent_group_combine(device const float* grouped [[buffer(0)]],
                                 device const float* shared [[buffer(1)]],
                                 device const float* shared_gate [[buffer(2)]],
                                 device float* output [[buffer(3)]],
                                 constant LatentRoutedArgs& a [[buffer(4)]],
                                 uint i [[thread_position_in_grid]]) {
    const uint token = i / a.hidden, row = i % a.hidden;
    if (token >= a.n_tok) return;
    float sum = 0.0f;
    for (uint group = 0; group < a.groups; ++group)
        sum += grouped[(token * a.groups + group) * a.hidden + row];
    const float g = 1.0f / (1.0f + exp(-shared_gate[token]));
    output[i] = fma(g, shared[i], sum);
}
