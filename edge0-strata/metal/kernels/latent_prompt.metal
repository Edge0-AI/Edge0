// D/U scratch rows are group-major. Expert rows use the prompt planner's
// padded order; each tile identifies one expert and each valid row one token.
struct LatentPromptArgs {
    uint tokens, groups, hidden, width, topk, tile_rows;
};

kernel void latent_prompt_gather(device const float* d [[buffer(0)]],
                                 device const float* inverse [[buffer(1)]],
                                 device const int* labels [[buffer(2)]],
                                 device const int2* tiles [[buffer(3)]],
                                 device const int* tokens [[buffer(4)]],
                                 device half* x [[buffer(5)]],
                                 constant LatentPromptArgs& a [[buffer(6)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]]) {
    const int token = tokens[row];
    device half* out = x + ulong(row) * a.width;
    if (token < 0) {
        for (uint k = tid; k < a.width; k += 256) out[k] = half(0.0f);
        return;
    }
    const uint group = labels[tiles[row / a.tile_rows].x];
    device const float* in = d + (ulong(group) * a.tokens + uint(token)) * a.width;
    for (uint k = tid; k < a.width; k += 256) out[k] = half(in[k] * inverse[k]);
}

kernel void latent_prompt_pool(device const float* down [[buffer(0)]],
                               device const int* positions [[buffer(1)]],
                               device const int* ids [[buffer(2)]],
                               device const float* weights [[buffer(3)]],
                               device const int* labels [[buffer(4)]],
                               device half* pooled [[buffer(5)]],
                               constant LatentPromptArgs& a [[buffer(6)]],
                               uint i [[thread_position_in_grid]]) {
    const uint row = i / a.width, k = i % a.width;
    if (row >= a.groups * a.tokens) return;
    const uint group = row / a.tokens, entry = (row % a.tokens) * a.topk;
    float sum = 0.0f;
    for (uint j = entry; j < entry + a.topk; ++j)
        if (uint(labels[ids[j]]) == group)
            sum = fma(weights[j], down[ulong(positions[j]) * a.width + k], sum);
    pooled[i] = half(sum);
}

kernel void latent_prompt_sum(device const float* projected [[buffer(0)]],
                              device float* routed [[buffer(1)]],
                              constant LatentPromptArgs& a [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
    const uint stride = a.tokens * a.hidden;
    if (i >= stride) return;
    float sum = 0.0f;
    for (uint group = 0; group < a.groups; ++group) sum += projected[group * stride + i];
    routed[i] = sum;
}

// ---- Sparse group-compacted D/U kernels (zero CPU sync, indirect GPU dispatch) ----

// 1. Per-token group hit bitmask (grid ceil(tokens/256), tg 256)
kernel void latent_group_mask(device const int* ids [[buffer(0)]],
                              device const int* labels [[buffer(1)]],
                              device uint* gmask [[buffer(2)]],
                              constant LatentPromptArgs& a [[buffer(3)]],
                              uint t [[thread_position_in_grid]]) {
    if (t >= a.tokens) return;
    uint mask = 0;
    const uint base = t * a.topk;
    for (uint k = 0; k < a.topk; ++k) mask |= (1u << uint(labels[ids[base + k]]));
    gmask[t] = mask;
}

// 2. Per-group compact token list, inverse position table, and indirect dispatch grids (grid groups, tg 256)
kernel void latent_group_plan(device const uint* gmask [[buffer(0)]],
                              device int* gtok [[buffer(1)]],
                              device int* gpos [[buffer(2)]],
                              device uint* gcnt [[buffer(3)]],
                              device uint* gind [[buffer(4)]],
                              constant LatentPromptArgs& a [[buffer(5)]],
                              uint g [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sg_tot[8];
    const uint bit = 1u << g;
    const ulong off = ulong(g) * a.tokens;
    uint base = 0;
    for (uint blk = 0; blk < a.tokens; blk += 256) {
        const uint t = blk + tid;
        const uint hit = (t < a.tokens && (gmask[t] & bit) != 0) ? 1u : 0u;
        const uint sp = simd_prefix_exclusive_sum(hit);
        if (lane == 31) sg_tot[sg] = sp + hit;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_off = 0, blk_tot = 0;
        for (uint s = 0; s < 8; ++s) {
            if (s < sg) sg_off += sg_tot[s];
            blk_tot += sg_tot[s];
        }
        if (t < a.tokens) {
            if (hit) {
                const uint r = base + sg_off + sp;
                gtok[off + r] = int(t);
                gpos[off + t] = int(r);
            } else {
                gpos[off + t] = -1;
            }
        }
        base += blk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        gcnt[g] = base;
        device uint* ind = gind + g * 12;
        const uint gy = (base + 63) / 64;
        ind[0] = (a.width + 63) / 64;  ind[1] = gy;   ind[2] = 1;  // D gemm (64x64)
        ind[3] = (a.hidden + 63) / 64; ind[4] = gy;   ind[5] = 1;  // U gemm (64x64)
        ind[6] = base;                 ind[7] = 1;    ind[8] = 1;  // compact_x / pool_sparse (1 tg per active row)
        ind[9] = 0;                    ind[10] = 0;   ind[11] = 0;
    }
}

// 3. Compact mixh rows for one group g into contiguous [M_g, hidden] halfs (indirect grid M_g, tg 256)
kernel void latent_d_compact_x(device const half* mixh [[buffer(0)]],
                               device const int* gtok [[buffer(1)]],
                               device half* xc [[buffer(2)]],
                               constant LatentPromptArgs& a [[buffer(3)]],
                               uint r [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = uint(gtok[r]);
    device const half4* src = (device const half4*)(mixh + ulong(t) * a.hidden);
    device half4* dst = (device half4*)(xc + ulong(r) * a.hidden);
    const uint n4 = a.hidden >> 2;
    for (uint k = tid; k < n4; k += 256) dst[k] = src[k];
}

// 4. Sparse gather from compact D outputs using gpos[group, token]
kernel void latent_prompt_gather_sparse(device const float* d [[buffer(0)]],
                                        device const float* inverse [[buffer(1)]],
                                        device const int* labels [[buffer(2)]],
                                        device const int2* tiles [[buffer(3)]],
                                        device const int* tokens [[buffer(4)]],
                                        device const int* gpos [[buffer(5)]],
                                        device half* x [[buffer(6)]],
                                        constant LatentPromptArgs& a [[buffer(7)]],
                                        uint row [[threadgroup_position_in_grid]],
                                        ushort tid [[thread_index_in_threadgroup]]) {
    const int token = tokens[row];
    device half* out = x + ulong(row) * a.width;
    if (token < 0) {
        for (uint k = tid; k < a.width; k += 256) out[k] = half(0.0f);
        return;
    }
    const uint group = uint(labels[tiles[row / a.tile_rows].x]);
    const uint r = uint(gpos[ulong(group) * a.tokens + uint(token)]);
    device const float* in = d + (ulong(group) * a.tokens + r) * a.width;
    for (uint k = tid; k < a.width; k += 256) out[k] = half(in[k] * inverse[k]);
}

// 5. Sparse pool for one group g (indirect grid M_g, tg 256)
// a.tile_rows carries the group index g for this dispatch.
kernel void latent_prompt_pool_sparse(device const float* down [[buffer(0)]],
                                      device const int* positions [[buffer(1)]],
                                      device const int* ids [[buffer(2)]],
                                      device const float* weights [[buffer(3)]],
                                      device const int* labels [[buffer(4)]],
                                      device const int* gtok [[buffer(5)]],
                                      device half* pooled [[buffer(6)]],
                                      constant LatentPromptArgs& a [[buffer(7)]],
                                      uint r [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]]) {
    const uint group = a.tile_rows;
    const uint t = uint(gtok[r]);
    const uint entry = t * a.topk;
    device half* dst = pooled + ulong(r) * a.width;
    for (uint k = tid; k < a.width; k += 256) {
        float sum = 0.0f;
        for (uint j = entry; j < entry + a.topk; ++j)
            if (uint(labels[ids[j]]) == group)
                sum = fma(weights[j], down[ulong(positions[j]) * a.width + k], sum);
        dst[k] = half(sum);
    }
}

// 6. Sparse sum of U outputs across hit groups only
kernel void latent_prompt_sum_sparse(device const float* projected [[buffer(0)]],
                                     device const int* gpos [[buffer(1)]],
                                     device float* routed [[buffer(2)]],
                                     constant LatentPromptArgs& a [[buffer(3)]],
                                     uint i [[thread_position_in_grid]]) {
    const uint stride = a.tokens * a.hidden;
    if (i >= stride) return;
    const uint t = i / a.hidden, k = i % a.hidden;
    float sum = 0.0f;
    for (uint group = 0; group < a.groups; ++group) {
        const int r = gpos[ulong(group) * a.tokens + t];
        if (r >= 0) sum += projected[(ulong(group) * a.tokens + uint(r)) * a.hidden + k];
    }
    routed[i] = sum;
}

// 7. Indirect-M variant of gemm_f16 (reads M = counts[a.pad] on GPU; kept here to avoid touching dense_mm.metal)
template <int TM, int TN, int SG>
kernel void gemm_f16_ind(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device float* Y [[buffer(2)]],
                         device const uint* counts [[buffer(3)]], constant GemmArgs& a [[buffer(4)]],
                         uint3 tg [[threadgroup_position_in_grid]]) {
    const int M = int(counts[a.pad]);
    if (int(tg.y) * TM >= M) return;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.N, M));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int(tg.y) * TM);
    auto mB = tB.slice(0, int(tg.x) * TN);
    auto mY = tY.slice(int(tg.x) * TN, int(tg.y) * TM);
    op.run(mA, mB, mY);
}
template [[host_name("gemm_f16_ind_64_64_4")]] kernel decltype(gemm_f16_ind<64, 64, 4>) gemm_f16_ind<64, 64, 4>;
