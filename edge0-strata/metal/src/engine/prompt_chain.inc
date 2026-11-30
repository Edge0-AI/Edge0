// metal/src/engine/prompt_chain.inc (included by window.cpp) - the prompt through mac-kern's prompt kernels
// (metal/tests/prompt_chain.cpp's chain, 6f6c555b), into the decode window's own state: chunks of C rows, every
// dense matrix dequantized to fp16 and multiplied on the matrix units, the routed experts as grouped GEMMs, the GDN
// state by the parallel prompt scan, QSA K/V and indexer keys into the window's caches.  Added for the engine:
// the PLE block after layer 0 (GEMMs + msl/ple.metal), every row's final residual (the drafter's prompt rows), the
// window's history parity, RoPE table and pending fold.  No head: the last prompt token runs as a decode window.
//
// The 8-row-window prompt path stays as the fallback: STRATA_METAL_PROMPT=window, and prompts shorter than
// STRATA_METAL_PROMPT_MIN rows (default 32).  STRATA_METAL_PROMPT_CHUNK = C (default 2048).  The kernel variants
// follow prompt_chain's defaults: matrix-unit register operands where the GPU has the M5's right-input layout
// (COOP_K4, function constant 7), else the older expert and attention kernels (the M4).

namespace {
constexpr int PC_QB = 2051, PC_QCHUNKS = 33, PC_STAGE_GU_MIN = 2048;
struct PcDqArgs { uint32_t n_in, n_out, row_bytes, perm; };
struct PcGemmArgs { int M, N, K, pad; };
struct PcEpiArgs { uint32_t n_tok, n_embd, hc, hc_lr; };
struct PcGdnPArgs { uint32_t n_tok, h_k, h_v, channels; float eps; uint32_t f32; };
struct PcMmPlanArgs { uint32_t n_ent, topk, n_expert, tm, n_blocks; };
struct PcMmArgs { uint64_t gate_off, up_off, down_off, gu_stride, d_stride; uint32_t gu_row, d_row, n_embd, n_ff; };
struct PcLatentArgs { uint32_t tokens, groups, hidden, width, topk, tile_rows; };
int pc_unit_of(int t) {
    return t == ref::Q2_0 || t == ref::IQ3_S || t == ref::BF16 || t == ref::F32 || t == 18 || t == 16 || t == 17 || t == 22 ? 16 : 32;
}
}  // namespace

bool Window::coop_k4() {
    if (const char* e = std::getenv("COOP_K4")) return std::atoi(e) != 0;
    const int lib = cx_->compile({"mm_bench.metal"}, "#define NO_GGML_COMMON 1\n");
    mtl::Pipeline p = cx_->pipeline(lib, "coop_layout_16_64_32");
    mtl::Buffer out = cx_->alloc(4 * 3 * 32 * 128 * 4);
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(out)};
    d.tg[0] = 32;
    cx_->run({d});
    const int* o = out.as<int>();
    bool k4 = true;
    for (int l = 0; l < 32 && k4; ++l) {
        const int* q = o + l * 128 * 4;
        const int cap = q[2];
        for (int i = 0; i + 3 < cap && k4; i += 4)
            for (int j = 1; j < 4; ++j)
                if (q[(i + j) * 4] != q[i * 4] + j || q[(i + j) * 4 + 1] != q[i * 4 + 1]) { k4 = false; break; }
    }
    cx_->free(out);
    return k4;
}

bool Window::pc_setup(int C) {
    PromptBufs& b = pb_;
    if (b.C >= C || (stream_ && b.C > 0)) return true;   // (streaming: placed once, at the size that fits)
    const double t0 = now_ms();
    const char* tune = std::getenv("STRATA_METAL_LATENT_PROMPT_TUNE");
    const bool tuned = latent_on_ && tune && std::strcmp(tune, "1") == 0;
    if (b.C == 0) {
        std::vector<std::string> kernels{"quant.metal", "units.metal", "mma.metal", "dense_mm.metal", "moe_mm.metal",
                                         "gr.metal", "gemv.metal", "prompt.metal"};
        if (latent_on_) kernels.push_back("latent_prompt.metal");
        if (tuned) kernels.push_back("latent_prompt_q3_stage.metal");
        b.lib = cx_->compile(kernels);
        b.lgdn = cx_->compile({"gdn.metal", "gdn_prompt.metal"}, "#define NO_GGML_COMMON 1\n");
        b.lqsa = cx_->compile({"qsa.metal", "qsa_prompt.metal"}, "#define NO_GGML_COMMON 1\n");
        b.k4 = coop_k4();
    }
    b = PromptBufs{b.lib, b.lgdn, b.lqsa, b.k4};   // (re)allocated below for the larger chunk
    pc_idle_ = false;
    b.v3e = !latent_on_ && b.k4 && T("blk.0.ffn_gate_exps.weight").type < 144;
    const int MB = (int) max_cells_ / 4 + 2;
    b.expert_tm = tuned ? 32 : 16;
    const int expert_width = latent_on_ ? (int) latent_args_.latent : N;
    // The buffers.  Resident: allocated.  Streaming (the latent layout, SSD streaming): measured first, then placed in a
    // region of the expert arena (ExpertStream::region; its slots are held only while a prompt runs, as the GGUF path's
    // prompt_gemm_init does), so a prompt costs no decode memory.  A chunk whose buffers the arena cannot take
    // (region_fits: no arena buffer is that big, or a size class would be left with fewer than a layer's experts) is
    // halved, down to 1024 rows; 1024 rows that still do not fit get their own allocation (ExpertStream::region).
    uint64_t need = 0;
    uint8_t* region = nullptr;
    bool measure = false;
    auto AB = [&](size_t bytes) -> mtl::Buffer {
        if (!stream_) return cx_->alloc(bytes);
        const size_t r = (bytes + 16383) / 16384 * 16384;
        if (measure) { need += r; return mtl::Buffer{}; }
        mtl::Buffer o = cx_->wrap(region, r);
        region += r;
        return o;
    };
    auto F32 = [&](size_t n) { return AB(4 * n); };
    auto F16 = [&](size_t n) { return AB(2 * n); };
    auto make = [&](int rows) {
    b.C = rows;
    const size_t MT = (size_t) rows;
    b.maxrows = (int) MT * TOPK + NEXP * b.expert_tm;
    const int nblk_max = ((int) MT * TOPK + 1023) / 1024;
    b.R = F32(MT * HC * N); b.bo = F32(MT * N); b.inj[0] = F32(MT * HC); b.inj[1] = F32(MT * HC); b.xn = F32(MT * HC * N);
    b.xnh = F16(MT * HC * N); b.V = F32(MT * (LR + HC)); b.loh = F16(MT * LR); b.mixed = F32(MT * N); b.mixh = F16(MT * N);
    b.fused = gdn_fused_inputs(cx_->device_name());
    if (b.fused) {   // the four GDN input projections as one GEMM: [qkv | z | alpha | beta] rows of 16480 floats
        b.yf = F32(MT * 16480);
        b.qkv = F32(1); b.z = F32(1); b.al = F32(1); b.be = F32(1);
    } else {
        b.qkv = F32(MT * 10240); b.z = F32(MT * 6144); b.al = F32(MT * 48); b.be = F32(MT * 48);
    }
    b.yg = F32(MT * 6144);
    b.ygh = F16(MT * 6144); b.gqn = F32(MT * 16 * 128); b.gkn = F32(MT * 16 * 128); b.gvc = F32(MT * 6144);
    b.ggb = F32(MT * 48 * 2); b.gkq = F32(MT * 16); b.go = F32(MT * 6144);
    b.qfull = F32(MT * 12288); b.kcur = F32(MT * 512); b.vcur = F32(MT * 512); b.iqr = F32(MT * 512); b.ikr = F32(MT * 128);
    b.qcur = F32(MT * 24 * 256); b.qcurh = F16(MT * 24 * 256); b.qidx = F32(MT * 4 * 128); b.scores = F32(MT * MB);
    b.qids = AB(4 * MT * PC_QB); b.part = F32(MT * PC_QCHUNKS * 24 * 258); b.XQ = F32(4 * MT * 6144 + MT * 384);
    b.xqh = F16(MT * 6144);
    b.logits = F32(MT * NEXP); b.ids = AB(4 * MT * TOPK); b.wts = F32(MT * TOPK);
    b.bcnt = AB(4 * (size_t) nblk_max * NEXP); b.boff = AB(4 * (size_t) nblk_max * NEXP);
    b.eoff = AB(4 * NEXP); b.tiles = AB(8 * (size_t) (b.maxrows / b.expert_tm + 1)); b.meta = AB(64);
    b.stok = AB(4 * (size_t) b.maxrows); b.sw = F32(b.maxrows); b.pos = AB(4 * MT * TOPK);
    b.XS = F16((size_t) b.maxrows * expert_width); b.HS = F16((size_t) b.maxrows * NFF);
    b.YE = F32((size_t) b.maxrows * expert_width);
    if (latent_on_) {
        const size_t groups = latent_args_.groups;
        b.lat_w = F16(groups * expert_width * N);
        b.lat_proj = F32(groups * MT * N);
        b.lat_pooled = F16(groups * MT * expert_width);
        b.lat_gmask = AB(4 * MT);
        b.lat_gtok = AB(4 * groups * MT);
        b.lat_gpos = AB(4 * groups * MT);
        b.lat_gcnt = AB(4 * groups);
        b.lat_gind = AB(4 * 12 * groups);
        b.lat_xc = F16(MT * N);
        // One layer of gate/up operands is reused across chunks and layers.
        if (tuned) b.lat_gu16 = F16(2ull * NEXP * NFF * expert_width);
    }
    b.yr = F32(MT * N); b.gsh = F32(MT * NFF); b.ush = F32(MT * NFF); b.hh = F16(MT * NFF); b.ys = F32(MT * N); b.sgv = F32(MT);
    b.WD = F16((size_t) (LR + HC) * HC * N); b.WU = F16((size_t) HC * N * LR);
    if (b.fused) {
        b.Wcat = F16((size_t) 16480 * N);
        b.Wqkv = F16(1); b.Wz = F16(1); b.Wal = F16(1); b.Wbe = F16(1);
    } else {
        b.Wqkv = F16((size_t) 10240 * N); b.Wz = F16((size_t) 6144 * N); b.Wal = F16((size_t) 48 * N); b.Wbe = F16((size_t) 48 * N);
    }
    b.Wout = F16((size_t) N * 6144);
    b.Wq = F16((size_t) 12288 * N); b.Wk = F16((size_t) 512 * N); b.Wv = F16((size_t) 512 * N); b.Wiq = F16((size_t) 512 * N);
    b.Wik = F16((size_t) 128 * N); b.Wr = F16((size_t) NEXP * N); b.Wsg = F16((size_t) N); b.Wshg = F16((size_t) NFF * N);
    b.Wshu = F16((size_t) NFF * N); b.Wshd = F16((size_t) N * NFF);
    // the PLE block's rows and projections
    b.pemb = F32(MT * N); b.pembh = F16(MT * N); b.pkey = F32(MT * 10240); b.pval = F32(MT * N); b.keyn = F32(MT * 10240);
    b.qn = F32(MT * 10240); b.gated = F32(MT * 10240); b.normW = F32(MT * 10240);
    if (had_on_) b.mixr = F32(MT * N);
    b.Wpk = F16((size_t) 10240 * N); b.Wpv = F16((size_t) N * N);
    };
    int C_eff = C;
    if (stream_) {
        for (;;) {
            need = 0;
            measure = true;
            make(C_eff);
            if (C_eff <= 1024 || st_->region_fits(need)) break;
            C_eff = std::max(1024, C_eff / 2 / 64 * 64);
        }
        measure = false;
        region = st_->region(need);
        if (region == nullptr) return false;
        std::fprintf(stderr, "strata metal stream: latent prompt chunks of %d rows (%d configured): %.2f GB of prompt buffers, %s\n",
                     C_eff, C, need / 1e9, st_->region_fits(need) ? "in the expert arena while a prompt runs"
                                                                     : "their own allocation (the arena has no room for them)");
    }
    make(C_eff);
    // the expert GEMM tiles (prompt_chain's defaults): v3 gate/up 16,32,32,4 and down 16,64,32,2 with the M5 layout,
    // else v2
    b.gu3[0] = 16; b.gu3[1] = 32; b.gu3[2] = 32; b.gu3[3] = 4;
    b.dn3[0] = 16; b.dn3[1] = 64; b.dn3[2] = 32; b.dn3[3] = 2;
    b.meta.as<uint32_t>()[2] = b.v3e ? NFF / (b.gu3[1] * b.gu3[3]) : NFF / 64;
    b.meta.as<uint32_t>()[5] = b.v3e ? N / (b.dn3[1] * b.dn3[3]) : expert_width / 64;
    std::fprintf(stderr, "strata metal: prompt kernels (mac-kern's prompt chain) for chunks of %d rows, %s, dev=%s fused=%d latent=%d groups=%u width=%u du_type=%d, ready in %.0f ms\n",
                 b.C, b.k4 ? "matrix-unit register operands (COOP_K4)" : "the older expert / attention kernels (no M5 layout)",
                 cx_->device_name().c_str(), (int) b.fused, (int) latent_on_, latent_args_.groups, latent_args_.latent,
                 latent_du_type_, now_ms() - t0);
    return true;
}

static bool prompt_wall_timing() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_METAL_PROMPT_WALL_TIMING");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// one chunk of nT rows at cells pos0.. (the window state is exactly at pos0 before, at pos0 + nT after)
bool Window::pc_chunk(const int64_t* tokens, int nT, int64_t pos0, std::string& err) {
    PromptBufs& b = pb_;
    strata::core::SessionState& ss = *ss_;
    const double th0 = now_ms();
    // ---- the rows: the embedding into every stream; the PLE table rows
    const gguf::Tensor& te = T("token_embd.weight");
    const size_t rb = ref::row_bytes(te.type, N);
    mrope_sync(pos0, nT);
    for (int t = 0; t < nT; ++t) {
        float* r = b.R.as<float>() + (size_t) t * HC * N;
        if (const float* img = img_row(pos0 + t)) std::memcpy(r, img, (size_t) N * 4);
        else ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[t] * rb, r, N);
        for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
    }
    if (ple_on_) {
        std::vector<uint32_t> rows((size_t) nT * strata::kernels::PLE_N_HEADS);
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < nT; ++t) {
            const int32_t tk = (int32_t) tokens[t];
            strata::kernels::ngram_rows(&tk, prev, 1, ss.ple.consts, rows.data() + (size_t) t * strata::kernels::PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tk;
        }
        const double read_start = prompt_wall_timing() ? now_ms() : 0;
        if (!ss.ple.table->gather_batch(rows.data(), (size_t) nT, b.pemb.as<float>(), err)) return false;
        if (prompt_wall_timing()) b.ple_read_ms += now_ms() - read_start;
    }
    const double rows_done = now_ms();
    b.host_ms += rows_done - th0;
    std::vector<mtl::Dispatch> ds;
    ds.reserve(2400);
    std::vector<int> cuts;   // SSD streaming: one host's turn per layer, before its routed experts are read
    static const bool stage_profile = std::getenv("STRATA_METAL_LATENT_PROMPT_PROFILE") != nullptr;
    static const bool latent_qsa_mm = [] {
        const char* e = std::getenv("STRATA_METAL_LATENT_PROMPT_QSA_MM");
        return e && std::strcmp(e, "1") == 0;
    }();
    const bool qsa_mm = b.k4 || (latent_on_ && latent_qsa_mm);
    std::vector<std::pair<const char*, size_t>> stage_ends;
    auto end_stage = [&](const char* name) {
        if (stage_profile && latent_on_) stage_ends.emplace_back(name, ds.size());
    };
    nb_ = false;
    if (pend_fold_ > 0) {   // the last window's commit, first
        fold(ds, pend_fold_, 1 - hp_);
        pend_fold_ = 0;
    }
    auto P_ = [&](int l, const std::string& fn, const mtl::Constants& c = {}, const std::string& key = "") {
        return P(l, fn, c, "pc:" + (key.empty() ? fn : key));
    };
    auto D = [&](const mtl::Pipeline* p, std::vector<mtl::Arg> a, uint32_t gx, uint32_t gy, uint32_t tg, uint32_t gz = 1) {
        mtl::Dispatch d;
        d.p = p;
        d.args = std::move(a);
        d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz;
        d.tg[0] = tg;
        mtl::require_fit(d, "prompt-chain dispatch");
        ds.push_back(std::move(d));
    };
    auto gemm = [&](const mtl::Buffer& A, const mtl::Buffer& B, const mtl::Buffer& Y, int M, int Nn, int K,
                    size_t a_off = 0, size_t b_off = 0, size_t y_off = 0) {
        int tm = 64, tn = Nn <= 64 ? 32 : 64;
        gemm_tile(cx_->device_name(), Nn, K, tm, tn);
        const std::string fn = "gemm_f16_" + std::to_string(tm) + "_" + std::to_string(tn) + "_4";
        PcGemmArgs g{M, Nn, K, 0};
        D(P_(b.lib, fn), {mtl::Arg::B(A, a_off), mtl::Arg::B(B, b_off), mtl::Arg::B(Y, y_off), mtl::Arg::V(g)},
          (Nn + tn - 1) / tn, (M + tm - 1) / tm, 128);
    };
    auto dq = [&](const gguf::Tensor& t, const mtl::Buffer& out, size_t out_off = 0, uint32_t perm = 0) {
        const int n_in = (int) t.shape[0], n_out = t.shape.size() > 1 ? (int) t.shape[1] : 1;
        PcDqArgs a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) ref::row_bytes(t.type, n_in), perm};
        D(P_(b.lib, "dq_f16_" + std::to_string(t.type)), {mtl::Arg::B(W_, t.offset), mtl::Arg::B(out, out_off), mtl::Arg::V(a)},
          (n_in / pc_unit_of(t.type) + 63) / 64, n_out, 64);
    };
    auto act16 = [&](const mtl::Buffer& x, const mtl::Buffer& xh, size_t n) {
        const uint32_t nn = (uint32_t) n;
        D(P_(b.lib, "act_f16"), {mtl::Arg::B(x), mtl::Arg::B(xh), mtl::Arg::V(nn)}, (nn + 255) / 256, 1, 256);
    };
    const PcLatentArgs la{(uint32_t) nT, latent_args_.groups, N, latent_args_.latent, TOPK, b.expert_tm};
    auto latent_project = [&](size_t offset, uint32_t in, uint32_t out, uint32_t row_bytes,
                              const mtl::Buffer& input, bool group_inputs,
                              const char* dq_stage, const char* gemm_stage) {
        const PcDqArgs args{in, la.groups * out, row_bytes, 0};
        D(P_(b.lib, "dq_f16_" + std::to_string(latent_du_type_)),
          {mtl::Arg::B(latent_du_, offset), mtl::Arg::B(b.lat_w), mtl::Arg::V(args)},
          (in / 32 + 63) / 64, args.n_out, 64);
        end_stage(dq_stage);
        for (uint32_t group = 0; group < la.groups; ++group)
            gemm(input, b.lat_w, b.lat_proj, nT, out, in, group_inputs ? 2ull * group * nT * in : 0,
                 2ull * group * out * in, 4ull * group * nT * out);
        end_stage(gemm_stage);
    };
    int cur_inj = 0;
    auto hc_read = [&](const std::string& pre, bool apply) {
        const gguf::Tensor &tn = T(pre + "_norm.weight"), &tdn = T(pre + "_down.weight"), &tin = T(pre + "_inject.weight"),
                           &tup = T(pre + "_up.weight");
        dq(tdn, b.WD);
        dq(tin, b.WD, (size_t) 2 * LR * HC * N);
        GrArgs a{N, HC, LR, (uint32_t) nT, apply ? 1u : 0u, eps_};
        PcEpiArgs ea{(uint32_t) nT, N, HC, LR};
        dq(tup, b.WU, 0, HC);
        D(P_(b.lib, "gr_norm_h"), {mtl::Arg::B(b.R), mtl::Arg::B(b.bo), mtl::Arg::B(b.inj[cur_inj]), mtl::Arg::B(W_, tn.offset),
                                  mtl::Arg::B(b.xnh), mtl::Arg::V(a)}, HC, nT, 256);
        gemm(b.xnh, b.WD, b.V, nT, LR + HC, HC * N);
        D(P_(b.lib, "gr_epi_down"), {mtl::Arg::B(b.V), mtl::Arg::B(b.loh), mtl::Arg::B(b.inj[1 - cur_inj]), mtl::Arg::V(ea)},
          (nT * (LR + HC) + 255) / 256, 1, 256);
        PcGemmArgs g{nT, HC * N, LR, 0};
        D(P_(b.lib, latent_on_ ? "gemm_hc_up_h_64_64_4" : "gemm_hc_up_64_64_4"),
          {mtl::Arg::B(b.loh), mtl::Arg::B(b.WU), mtl::Arg::B(b.xnh), mtl::Arg::B(b.mixed),
           mtl::Arg::B(b.mixh), mtl::Arg::V(g), mtl::Arg::V(ea)},
          HC * N / 64, (nT + 63) / 64, 128);
        cur_inj = 1 - cur_inj;
    };
    const int expert_width = latent_on_ ? (int) latent_args_.latent : N;
    static const bool stage_dn_on = [] {
        const char* e = std::getenv("STRATA_METAL_EXP_STAGE_DN");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    const bool arena_chunk = latent_on_ && stream_;
    const bool staged_chunk = b.lat_gu16.handle && nT >= PC_STAGE_GU_MIN;
    const bool staged_dn_chunk = staged_chunk && stage_dn_on && !arena_chunk;
    if (!b.v3e) {
        b.meta.as<uint32_t>()[2] = staged_chunk ? NFF / 128 : NFF / 64;
        b.meta.as<uint32_t>()[5] = staged_dn_chunk ? expert_width / 128 : expert_width / 64;
    }
    const int hp = hp_;
    int gi = 0, qi = 0;
    for (int l = 0; l < 48; ++l) {
        const std::string bl = "blk." + std::to_string(l) + ".";
        hc_read(bl + "hc_attn", l > 0 && !(l == 1 && ple_on_));
        end_stage("hc_attn");
        if (l % 4 != 3) {
            dq(T(bl + "ssm_out.weight"), b.Wout);
            PcGdnPArgs ga{(uint32_t) nT, 16, 48, 10240, eps_, 0};
            if (b.fused) {
                dq(T(bl + "attn_qkv.weight"), b.Wcat, 0);
                dq(T(bl + "attn_gate.weight"), b.Wcat, (size_t) 2 * 10240 * N);
                dq(T(bl + "ssm_alpha.weight"), b.Wcat, (size_t) 2 * (10240 + 6144) * N);
                dq(T(bl + "ssm_beta.weight"), b.Wcat, (size_t) 2 * (10240 + 6144 + 48) * N);
                end_stage("gdn_dq");
                gemm(b.mixh, b.Wcat, b.yf, nT, 16480, N);
                end_stage("gdn_in_gemm");
                D(P_(b.lgdn, "gdn_pre", mtl::Constants().i(7, 16480), "gdn_pre_f"),
                  {mtl::Arg::B(b.yf), mtl::Arg::B(ghist_[hp][(size_t) gi]), mtl::Arg::B(W_, T(bl + "ssm_conv1d.weight").offset),
                   mtl::Arg::B(b.yf, (size_t) 4 * (10240 + 6144)), mtl::Arg::B(b.yf, (size_t) 4 * (10240 + 6144 + 48)),
                   mtl::Arg::B(W_, T(bl + "ssm_dt.bias").offset), mtl::Arg::B(W_, T(bl + "ssm_a").offset), mtl::Arg::B(b.gqn),
                   mtl::Arg::B(b.gkn), mtl::Arg::B(b.gvc), mtl::Arg::B(b.ggb), mtl::Arg::B(b.gkq),
                   mtl::Arg::B(ghist_[1 - hp][(size_t) gi]), mtl::Arg::V(ga)},
                  16 + 24, nT, 256);
                end_stage("gdn_pre");
            } else {
                dq(T(bl + "attn_qkv.weight"), b.Wqkv);
                dq(T(bl + "attn_gate.weight"), b.Wz);
                dq(T(bl + "ssm_alpha.weight"), b.Wal);
                dq(T(bl + "ssm_beta.weight"), b.Wbe);
                end_stage("gdn_dq");
                gemm(b.mixh, b.Wqkv, b.qkv, nT, 10240, N);
                gemm(b.mixh, b.Wz, b.z, nT, 6144, N);
                gemm(b.mixh, b.Wal, b.al, nT, 48, N);
                gemm(b.mixh, b.Wbe, b.be, nT, 48, N);
                end_stage("gdn_in_gemm");
                D(P_(b.lgdn, "gdn_pre"),
                  {mtl::Arg::B(b.qkv), mtl::Arg::B(ghist_[hp][(size_t) gi]), mtl::Arg::B(W_, T(bl + "ssm_conv1d.weight").offset),
                   mtl::Arg::B(b.al), mtl::Arg::B(b.be), mtl::Arg::B(W_, T(bl + "ssm_dt.bias").offset),
                   mtl::Arg::B(W_, T(bl + "ssm_a").offset), mtl::Arg::B(b.gqn), mtl::Arg::B(b.gkn), mtl::Arg::B(b.gvc),
                   mtl::Arg::B(b.ggb), mtl::Arg::B(b.gkq), mtl::Arg::B(ghist_[1 - hp][(size_t) gi]), mtl::Arg::V(ga)},
                  16 + 24, nT, 256);
                end_stage("gdn_pre");
            }
            D(P_(b.lgdn, gdn_scan_name(cx_->device_name(), nT), mtl::Constants().i(6, 0)),
              {mtl::Arg::B(gst_[(size_t) gi]), mtl::Arg::B(b.gqn), mtl::Arg::B(b.gkn), mtl::Arg::B(b.gvc), mtl::Arg::B(b.ggb),
               mtl::Arg::B(b.gkq), mtl::Arg::B(b.go), mtl::Arg::V(ga)},
              48 * 4, 1, 32 * 4);
            end_stage("gdn_scan");
            if (b.fused)
                D(P_(b.lgdn, "gdn_post", mtl::Constants().i(7, 16480), "gdn_post_f"),
                  {mtl::Arg::B(b.go), mtl::Arg::B(b.yf, (size_t) 4 * 10240), mtl::Arg::B(W_, T(bl + "ssm_norm.weight").offset),
                   mtl::Arg::B(b.ygh), mtl::Arg::B(b.yg), mtl::Arg::V(ga)},
                  48, nT, 128);
            else
                D(P_(b.lgdn, "gdn_post"), {mtl::Arg::B(b.go), mtl::Arg::B(b.z), mtl::Arg::B(W_, T(bl + "ssm_norm.weight").offset),
                                          mtl::Arg::B(b.ygh), mtl::Arg::B(b.yg), mtl::Arg::V(ga)},
                  48, nT, 128);
            end_stage("gdn_post");
            gemm(b.ygh, b.Wout, b.bo, nT, N, 6144);
            end_stage("gdn_out_gemm");
            ++gi;
        } else {
            dq(T(bl + "attn_q.weight"), b.Wq);
            dq(T(bl + "attn_k.weight"), b.Wk);
            dq(T(bl + "attn_v.weight"), b.Wv);
            dq(T(bl + "indexer.q_proj.weight"), b.Wiq);
            dq(T(bl + "indexer.k_proj.weight"), b.Wik);
            dq(T(bl + "attn_output.weight"), b.Wout);
            end_stage("qsa_dq");
            gemm(b.mixh, b.Wq, b.qfull, nT, 12288, N);
            gemm(b.mixh, b.Wk, b.kcur, nT, 512, N);
            gemm(b.mixh, b.Wv, b.vcur, nT, 512, N);
            gemm(b.mixh, b.Wiq, b.iqr, nT, 512, N);
            gemm(b.mixh, b.Wik, b.ikr, nT, 128, N);
            end_stage("qsa_in_gemm");
            QsaArgs a{(uint32_t) pos0, 0, (uint32_t) max_cells_, (uint32_t) nT, eps_};
            D(P_(b.lqsa, "qsa_prep", qsa_c(), qsa_k()),
              {mtl::Arg::B(b.qfull), mtl::Arg::B(b.kcur), mtl::Arg::B(b.vcur), mtl::Arg::B(b.iqr), mtl::Arg::B(b.ikr),
               mtl::Arg::B(W_, T(bl + "attn_q_norm.weight").offset), mtl::Arg::B(W_, T(bl + "attn_k_norm.weight").offset),
               mtl::Arg::B(W_, T(bl + "indexer.q_norm.weight").offset), mtl::Arg::B(W_, T(bl + "indexer.k_norm.weight").offset),
               mtl::Arg::B(cs_), mtl::Arg::B(b.qcur), mtl::Arg::B(b.qidx), mtl::Arg::B(kq_[(size_t) qi]), mtl::Arg::B(vq_[(size_t) qi]),
               mtl::Arg::B(ksc_[(size_t) qi]), mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(tail_[(size_t) qi]),
               mtl::Arg::B(dead_[(size_t) qi]), mtl::Arg::B(pooled_[(size_t) qi]), mtl::Arg::V(a), mtl::Arg::B(mrope_)},
              33, nT, 256);
            end_stage("qsa_prep");
            if (pos0 + nT > PC_QB) {   // some row's context is past the budget: the indexer selects
                if (qsa_mm)
                    D(P_(b.lqsa, "qsa_score_mm"), {mtl::Arg::B(b.qidx), mtl::Arg::B(pooled_[(size_t) qi]), mtl::Arg::B(dead_[(size_t) qi]),
                                                 mtl::Arg::B(b.scores), mtl::Arg::V(a)},
                      (uint32_t) (((pos0 + nT) / 4 + 1 + 63) / 64), (nT + 15) / 16, 128);
                else
                    D(P_(b.lqsa, "qsa_score"), {mtl::Arg::B(b.qidx), mtl::Arg::B(pooled_[(size_t) qi]), mtl::Arg::B(dead_[(size_t) qi]),
                                              mtl::Arg::B(b.scores), mtl::Arg::V(a)},
                      (uint32_t) (((pos0 + nT) / 4 + 1 + 7) / 8), nT, 256);
                end_stage("qsa_score");
            }
            D(P_(b.lqsa, "qsa_topk"), {mtl::Arg::B(b.scores), mtl::Arg::B(b.qids), mtl::Arg::V(a)}, nT, 1, 1024);
            end_stage("qsa_topk");
            if (qsa_mm) {
                const uint32_t nq = (uint32_t) nT * 24 * 256;
                D(P_(b.lqsa, "qsa_q_f16"), {mtl::Arg::B(b.qcur), mtl::Arg::B(b.qcurh), mtl::Arg::V(nq)}, (nq + 255) / 256, 1, 256);
                D(P_(b.lqsa, "qsa_attn_mm", mtl::Constants().b(7, b.k4), b.k4 ? "qsa_attn_mm#k4" : "qsa_attn_mm#scalar"),
                  {mtl::Arg::B(b.qcurh), mtl::Arg::B(kq_[(size_t) qi]), mtl::Arg::B(vq_[(size_t) qi]), mtl::Arg::B(ksc_[(size_t) qi]),
                   mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(b.qids), mtl::Arg::B(b.part), mtl::Arg::V(a)},
                  PC_QCHUNKS, 2, 32, nT);
            } else {
                D(P_(b.lqsa, "qsa_attn"), {mtl::Arg::B(b.qcur), mtl::Arg::B(kq_[(size_t) qi]), mtl::Arg::B(vq_[(size_t) qi]),
                                          mtl::Arg::B(ksc_[(size_t) qi]), mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(b.qids),
                                          mtl::Arg::B(b.part), mtl::Arg::V(a)},
                  PC_QCHUNKS, 2, 256, nT);
            }
            end_stage("qsa_attn");
            D(P_(b.lqsa, "qsa_merge"), {mtl::Arg::B(b.part), mtl::Arg::B(b.qfull), mtl::Arg::B(b.XQ), mtl::Arg::V(a)}, 24, nT, 256);
            act16(b.XQ, b.xqh, (size_t) nT * 6144);
            end_stage("qsa_merge");
            gemm(b.xqh, b.Wout, b.bo, nT, N, 6144);
            end_stage("qsa_out_gemm");
            ++qi;
        }
        // ---- MoE
        hc_read(bl + "hc_ffn", true);
        end_stage("hc_ffn");
        dq(T(bl + "ffn_gate_inp.weight"), b.Wr);
        dq(T(bl + "ffn_gate_inp_shexp.weight"), b.Wsg);
        dq(T(bl + "ffn_gate_shexp.weight"), b.Wshg);
        dq(T(bl + "ffn_up_shexp.weight"), b.Wshu);
        dq(T(bl + "ffn_down_shexp.weight"), b.Wshd);
        end_stage("moe_dense_dq");
        gemm(b.mixh, b.Wr, b.logits, nT, NEXP, N);
        const uint32_t nt = (uint32_t) nT;
        D(P_(b.lib, "route_topk"), {mtl::Arg::B(b.logits), mtl::Arg::B(b.ids), mtl::Arg::B(b.wts), mtl::Arg::V(nt)}, (nT + 7) / 8, 1, 256);
        const int nent = nT * TOPK, nblk = (nent + 1023) / 1024;
        PcMmPlanArgs pa{(uint32_t) nent, TOPK, NEXP, b.expert_tm, (uint32_t) nblk};
        const uint32_t nclr = (uint32_t) b.maxrows;
        D(P_(b.lib, "mm_clear"), {mtl::Arg::B(b.stok), mtl::Arg::V(nclr)}, (b.maxrows + 255) / 256, 1, 256);
        D(P_(b.lib, "mm_hist"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.bcnt), mtl::Arg::V(pa)}, nblk, 1, 1024);
        D(P_(b.lib, "mm_scan"), {mtl::Arg::B(b.bcnt), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.tiles), mtl::Arg::B(b.meta),
                                mtl::Arg::V(pa)}, 1, 1, NEXP);
        D(P_(b.lib, "mm_place"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.wts), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.stok),
                                 mtl::Arg::B(b.sw), mtl::Arg::B(b.pos), mtl::Arg::V(pa)}, nblk, 1, 1024);
        end_stage("router_plan");
        PcMmArgs ma{};
        int gu_type, down_type;
        const mtl::Buffer* expert_weights = &W_;
        size_t ebase;
        const size_t labels = (size_t) l * NEXP * sizeof(int32_t);
        size_t du_offset = 0;
        static const bool sparse_du_on = [] {
            const char* e = std::getenv("STRATA_METAL_SPARSE_DU");
            return !(e && std::strcmp(e, "0") == 0);
        }();
        const bool sparse_du = latent_on_ && sparse_du_on && la.groups <= 32;
        if (latent_on_) {
            const auto& a = latent_args_;
            ma = {0, a.up_off, a.down_off, a.expert_bytes, a.expert_bytes, a.gu_row, a.down_row, a.latent, NFF};
            gu_type = latent_nv_ ? ref::NVFP4 : ref::Q3_K;
            down_type = latent_nv_ ? ref::NVFP4 : ref::IQ4_NL;
            expert_weights = stream_ ? &st_->chunk(0) : &latent_a_;   // streaming: the arena (its slots hold the blobs)
            ebase = stream_ ? 0 : (size_t) l * NEXP * a.expert_bytes;
            du_offset = (size_t) l * (latent_dense_.d_bytes() + latent_dense_.u_bytes());
            if (sparse_du) {
                D(P_(b.lib, "latent_group_mask"),
                  {mtl::Arg::B(b.ids), mtl::Arg::B(latent_labels_, labels), mtl::Arg::B(b.lat_gmask), mtl::Arg::V(la)},
                  (nT + 255) / 256, 1, 256);
                D(P_(b.lib, "latent_group_plan"),
                  {mtl::Arg::B(b.lat_gmask), mtl::Arg::B(b.lat_gtok), mtl::Arg::B(b.lat_gpos),
                   mtl::Arg::B(b.lat_gcnt), mtl::Arg::B(b.lat_gind), mtl::Arg::V(la)},
                  la.groups, 1, 256);
                end_stage("D_plan");
                const PcDqArgs args{N, la.groups * la.width, (uint32_t) latent_dense_.d_row_bytes(), 0};
                D(P_(b.lib, "dq_f16_" + std::to_string(latent_du_type_)),
                  {mtl::Arg::B(latent_du_, du_offset), mtl::Arg::B(b.lat_w), mtl::Arg::V(args)},
                  (N / 32 + 63) / 64, args.n_out, 64);
                end_stage("D_dq");
                for (uint32_t group = 0; group < la.groups; ++group) {
                    mtl::Dispatch cx;
                    cx.p = P_(b.lib, "latent_d_compact_x");
                    cx.args = {mtl::Arg::B(b.mixh), mtl::Arg::B(b.lat_gtok, 4ull * group * nT),
                               mtl::Arg::B(b.lat_xc), mtl::Arg::V(la)};
                    cx.tg[0] = 256;
                    cx.indirect = &b.lat_gind;
                    cx.ind_off = (group * 12 + 6) * 4;
                    ds.push_back(std::move(cx));

                    mtl::Dispatch dm;
                    dm.p = P_(b.lib, "gemm_f16_ind_64_64_4");
                    PcGemmArgs gargs{nT, (int) la.width, N, (int) group};
                    dm.args = {mtl::Arg::B(b.lat_xc), mtl::Arg::B(b.lat_w, 2ull * group * la.width * N),
                               mtl::Arg::B(b.lat_proj, 4ull * group * nT * la.width),
                               mtl::Arg::B(b.lat_gcnt), mtl::Arg::V(gargs)};
                    dm.tg[0] = 128;
                    dm.indirect = &b.lat_gind;
                    dm.ind_off = (group * 12 + 0) * 4;
                    ds.push_back(std::move(dm));
                }
                end_stage("D_gemm");
            } else {
                latent_project(du_offset, N, la.width, (uint32_t) latent_dense_.d_row_bytes(), b.mixh, false, "D_dq", "D_gemm");
            }
        } else {
            const gguf::Tensor &eg = T(bl + "ffn_gate_exps.weight"), &eu = T(bl + "ffn_up_exps.weight"),
                               &ed = T(bl + "ffn_down_exps.weight");
            const auto gr = (uint32_t) ref::row_bytes(eg.type, N), dr = (uint32_t) ref::row_bytes(ed.type, NFF);
            ma = {eg.offset, eu.offset, ed.offset, (uint64_t) gr * NFF, (uint64_t) dr * N, gr, dr, N, NFF};
            gu_type = eg.type;
            down_type = ed.type;
            ebase = moe_rebase(ma.gate_off, ma.up_off, ma.down_off);
        }
        const uint32_t ne = N;
        const bool hg = !latent_on_ && had_gu(l), hd = !latent_on_ && had_dn(l);
        if (hg) had_rows(ds, b.lib, "pc:", b.mixed, 0, b.mixr, 0, nT, N, hsx_.handle ? &hsx_ : nullptr, false);
        mtl::Dispatch g;
        if (latent_on_) {
            if (sparse_du) {
                g.p = P_(b.lib, "latent_prompt_gather_sparse");
                g.args = {mtl::Arg::B(b.lat_proj), mtl::Arg::B(latent_inv_, (size_t) l * la.width * sizeof(float)),
                          mtl::Arg::B(latent_labels_, labels), mtl::Arg::B(b.tiles), mtl::Arg::B(b.stok),
                          mtl::Arg::B(b.lat_gpos), mtl::Arg::B(b.XS), mtl::Arg::V(la)};
            } else {
                g.p = P_(b.lib, "latent_prompt_gather");
                g.args = {mtl::Arg::B(b.lat_proj), mtl::Arg::B(latent_inv_, (size_t) l * la.width * sizeof(float)),
                          mtl::Arg::B(latent_labels_, labels), mtl::Arg::B(b.tiles), mtl::Arg::B(b.stok),
                          mtl::Arg::B(b.XS), mtl::Arg::V(la)};
            }
        } else {
            g.p = P_(b.lib, "mm_gather");
            g.args = {mtl::Arg::B(hg ? b.mixr : b.mixed), mtl::Arg::B(b.stok), mtl::Arg::B(b.XS), mtl::Arg::V(ne)};
        }
        g.tg[0] = 256;
        g.indirect = &b.meta;
        g.ind_off = 8 * 4;
        ds.push_back(g);
        end_stage("D_gather");
        auto tl3 = [](const int* t) { return std::to_string(t[0]) + "_" + std::to_string(t[1]) + "_" + std::to_string(t[2]) + "_" + std::to_string(t[3]); };
        // SSD streaming (latent): the experts' kernels read the arena (function constant 20; smap and chunks 1..3 after
        // their arguments), and the host's turn comes first: ids are written (route_topk above), ExpertStream::at_layer
        // puts this layer's routed experts in place (all of them held for the chunk) and reads the next layer's ahead
        const bool arena = latent_on_ && stream_;
        const mtl::Constants on20 = mtl::Constants().b(20, true);
        auto arena_args = [&](mtl::Dispatch& d) {
            if (!arena) return;
            d.args.push_back(mtl::Arg::B(st_->smap(), (size_t) l * NEXP * 4));
            for (int c = 1; c < 4; ++c) d.args.push_back(mtl::Arg::B(st_->chunk(c)));
        };
        if (arena) cuts.push_back((int) ds.size());
        mtl::Dispatch gu;
        const bool staged = b.lat_gu16.handle && nT >= PC_STAGE_GU_MIN;
        if (staged) {
            const uint32_t q3[4] = {ma.n_embd, ma.n_ff, ma.gu_row, uint32_t(ma.gu_stride)};
            const std::string stage = latent_nv_ ? "latent_prompt_nv_stage" : "latent_prompt_q3_stage";
            mtl::Dispatch st;
            st.p = arena ? P_(b.lib, stage, on20, stage + "#arena") : P_(b.lib, stage);
            st.args = {mtl::Arg::B(*expert_weights, ebase), mtl::Arg::B(b.lat_gu16), mtl::Arg::V(q3)};
            arena_args(st);
            st.grid[0] = (2 * ma.n_ff * (ma.n_embd / 32) + 127) / 128;
            st.grid[1] = NEXP;
            st.tg[0] = 128;
            mtl::require_fit(st, "prompt-chain dispatch");
            ds.push_back(std::move(st));
            end_stage("exp_stage");
            // NVFP4 reads the experts' output scales (their blobs' tails) after the GEMM: from the arena when streaming
            const std::string gu16 = latent_nv_ ? "latent_prompt_gu_f16_nv" : "latent_prompt_gu_f16";
            gu.p = arena && latent_nv_ ? P_(b.lib, gu16, on20, gu16 + "#arena") : P_(b.lib, gu16);
        } else if (b.v3e) {
            const std::string fn = "mm_gu3_" + std::to_string(gu_type) + "_" + tl3(b.gu3);
            gu.p = P_(b.lib, fn, mtl::Constants().b(7, true), fn + "#k4");
        } else {
            const char* latent_tile = b.expert_tm == 32 ? "_32_64_32_2" : "_16_64_64_2";
            const std::string fn = "mm_gu2_" + std::to_string(gu_type) + (latent_on_ ? latent_tile : gu2_tile(gu_type));
            gu.p = arena ? P_(b.lib, fn, mtl::Constants().i(5, 0).b(20, true), fn + "#p0#arena")
                         : P_(b.lib, fn, mtl::Constants().i(5, 0), fn + "#p0");
        }
        gu.args = {staged ? mtl::Arg::B(b.lat_gu16) : mtl::Arg::B(*expert_weights, ebase), mtl::Arg::B(b.XS), mtl::Arg::B(b.HS), mtl::Arg::B(b.tiles), mtl::Arg::V(ma)};
        if (staged && latent_nv_) gu.args.push_back(mtl::Arg::B(*expert_weights, ebase));   // the experts' output scales
        if (!staged || latent_nv_) arena_args(gu);
        gu.tg[0] = staged ? 128 : (b.v3e ? 32 * b.gu3[3] : 64);
        gu.indirect = &b.meta;
        gu.ind_off = 2 * 4;
        mtl::require_fit(gu, "prompt gate/up dispatch");
        ds.push_back(gu);
        end_stage("exp_gu");
        if (hd) had_rows_ind(ds, b.lib, "pc:", b.HS, b.meta);
        mtl::Dispatch dn;
        static const bool stage_dn_on = [] {
            const char* e = std::getenv("STRATA_METAL_EXP_STAGE_DN");
            return !(e && std::strcmp(e, "0") == 0);
        }();
        const bool staged_dn = staged && stage_dn_on && !arena;
        if (staged_dn) {
            const uint32_t d3[5] = {ma.n_embd, ma.n_ff, ma.d_row, uint32_t(ma.d_stride), uint32_t(ma.down_off)};
            D(P_(b.lib, latent_nv_ ? "latent_prompt_nv_stage_dn" : "latent_prompt_iq4_stage_dn"),
              {mtl::Arg::B(*expert_weights, ebase), mtl::Arg::B(b.lat_gu16), mtl::Arg::V(d3)},
              (ma.n_embd * (ma.n_ff / 32) + 127) / 128, NEXP, 128);
            end_stage("exp_dn_stage");
            dn.p = P_(b.lib, latent_nv_ ? "latent_prompt_dn_f16_nv" : "latent_prompt_dn_f16");
        } else if (b.v3e) {
            const std::string fn = "mm_down3_" + std::to_string(down_type) + "_" + tl3(b.dn3);
            dn.p = P_(b.lib, fn, mtl::Constants().b(7, true), fn + "#k4");
        } else {
            const std::string tile = b.expert_tm == 32 ? "_32_64_32_2" : dn2_tile(down_type);
            const std::string fn = "mm_down2_" + std::to_string(down_type) + tile;
            dn.p = arena ? P_(b.lib, fn, on20, fn + "#arena") : P_(b.lib, fn);
        }
        dn.args = {staged_dn ? mtl::Arg::B(b.lat_gu16) : mtl::Arg::B(*expert_weights, ebase), mtl::Arg::B(b.HS), mtl::Arg::B(b.YE), mtl::Arg::B(b.tiles), mtl::Arg::V(ma)};
        if (staged_dn && latent_nv_) dn.args.push_back(mtl::Arg::B(*expert_weights, ebase));
        if (!staged_dn) arena_args(dn);
        dn.tg[0] = staged_dn ? 128 : (b.v3e ? 32 * b.dn3[3] : 64);
        dn.indirect = &b.meta;
        dn.ind_off = 5 * 4;
        mtl::require_fit(dn, "prompt down dispatch");
        ds.push_back(dn);
        end_stage("exp_dn");
        if (latent_on_) {
            if (sparse_du) {
                for (uint32_t group = 0; group < la.groups; ++group) {
                    PcLatentArgs la_g = la;
                    la_g.tile_rows = group;
                    mtl::Dispatch pl;
                    pl.p = P_(b.lib, "latent_prompt_pool_sparse");
                    pl.args = {mtl::Arg::B(b.YE), mtl::Arg::B(b.pos), mtl::Arg::B(b.ids), mtl::Arg::B(b.wts),
                               mtl::Arg::B(latent_labels_, labels), mtl::Arg::B(b.lat_gtok, 4ull * group * nT),
                               mtl::Arg::B(b.lat_pooled, 2ull * group * nT * la.width), mtl::Arg::V(la_g)};
                    pl.tg[0] = 256;
                    pl.indirect = &b.lat_gind;
                    pl.ind_off = (group * 12 + 6) * 4;
                    ds.push_back(std::move(pl));
                }
                end_stage("U_pool");
                const PcDqArgs args{la.width, la.groups * N, latent_args_.u_row, 0};
                D(P_(b.lib, "dq_f16_" + std::to_string(latent_du_type_)),
                  {mtl::Arg::B(latent_du_, du_offset + latent_dense_.d_bytes()), mtl::Arg::B(b.lat_w), mtl::Arg::V(args)},
                  (la.width / 32 + 63) / 64, args.n_out, 64);
                end_stage("U_dq");
                for (uint32_t group = 0; group < la.groups; ++group) {
                    mtl::Dispatch um;
                    um.p = P_(b.lib, "gemm_f16_ind_64_64_4");
                    PcGemmArgs gargs{nT, N, (int) la.width, (int) group};
                    um.args = {mtl::Arg::B(b.lat_pooled, 2ull * group * nT * la.width),
                               mtl::Arg::B(b.lat_w, 2ull * group * N * la.width),
                               mtl::Arg::B(b.lat_proj, 4ull * group * nT * N),
                               mtl::Arg::B(b.lat_gcnt), mtl::Arg::V(gargs)};
                    um.tg[0] = 128;
                    um.indirect = &b.lat_gind;
                    um.ind_off = (group * 12 + 3) * 4;
                    ds.push_back(std::move(um));
                }
                end_stage("U_gemm");
                D(P_(b.lib, "latent_prompt_sum_sparse"),
                  {mtl::Arg::B(b.lat_proj), mtl::Arg::B(b.lat_gpos), mtl::Arg::B(b.yr), mtl::Arg::V(la)},
                  (nT * N + 255) / 256, 1, 256);
                end_stage("U_sum");
            } else {
                D(P_(b.lib, "latent_prompt_pool"),
                  {mtl::Arg::B(b.YE), mtl::Arg::B(b.pos), mtl::Arg::B(b.ids), mtl::Arg::B(b.wts),
                   mtl::Arg::B(latent_labels_, labels), mtl::Arg::B(b.lat_pooled), mtl::Arg::V(la)},
                  (la.groups * la.tokens * la.width + 255) / 256, 1, 256);
                end_stage("U_pool");
                latent_project(du_offset + latent_dense_.d_bytes(), la.width, N, latent_args_.u_row, b.lat_pooled, true, "U_dq", "U_gemm");
                D(P_(b.lib, "latent_prompt_sum"), {mtl::Arg::B(b.lat_proj), mtl::Arg::B(b.yr), mtl::Arg::V(la)},
                  (nT * N + 255) / 256, 1, 256);
                end_stage("U_sum");
            }
        } else {
            const uint32_t ca[4] = {(uint32_t) nT, N, TOPK, 0};
            D(P_(b.lib, "mm_combine"), {mtl::Arg::B(b.YE), mtl::Arg::B(b.pos), mtl::Arg::B(b.sw), mtl::Arg::B(b.yr), mtl::Arg::V(ca)},
              (nT * N + 255) / 256, 1, 256);
            end_stage("U_sum");
        }
        gemm(b.mixh, b.Wshg, b.gsh, nT, NFF, N);
        gemm(b.mixh, b.Wshu, b.ush, nT, NFF, N);
        const uint32_t nh = (uint32_t) nT * NFF;
        D(P_(b.lib, "swiglu_h"), {mtl::Arg::B(b.gsh), mtl::Arg::B(b.ush), mtl::Arg::B(b.hh), mtl::Arg::V(nh)}, (nh + 255) / 256, 1, 256);
        gemm(b.hh, b.Wshd, b.ys, nT, N, NFF);
        gemm(b.mixh, b.Wsg, b.sgv, nT, 1, N);
        const uint32_t oa[2] = {(uint32_t) nT, N};
        D(P_(b.lib, "moe_out"), {mtl::Arg::B(b.yr), mtl::Arg::B(b.ys), mtl::Arg::B(b.sgv), mtl::Arg::B(b.bo), mtl::Arg::V(oa)},
          (nT * N + 255) / 256, 1, 256);
        end_stage("shared");
        if (l == 0 && ple_on_) {
            // layer 0's FFN write applied to R, then the PLE block (as the window: msl/ple.metal over nT rows)
            GrArgs a{N, HC, LR, (uint32_t) nT, 1u, eps_};
            D(P_(b.lib, "gr_norm"), {mtl::Arg::B(b.R), mtl::Arg::B(b.bo), mtl::Arg::B(b.inj[cur_inj]),
                                    mtl::Arg::B(W_, T("blk.1.hc_attn_norm.weight").offset), mtl::Arg::B(b.xn), mtl::Arg::V(a)},
              HC, nT, 256);
            act16(b.pemb, b.pembh, (size_t) nT * N);
            dq(T("blk.1.ple_key.weight"), b.Wpk);
            dq(T("blk.1.ple_value.weight"), b.Wpv);
            gemm(b.pembh, b.Wpk, b.pkey, nT, 10240, N);
            gemm(b.pembh, b.Wpv, b.pval, nT, N, N);
            struct PleArgs { uint32_t n_embd, hc; float eps; } pa2{N, HC, strata::kernels::NG_RMS_EPS};
            auto off = [&](const char* n) { return T(n).offset; };
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), {mtl::Arg::B(b.pkey), mtl::Arg::B(W_, off("blk.1.ple_norm_key.weight")),
                                                       mtl::Arg::B(b.keyn), mtl::Arg::V(pa2)}, HC, nT, 256);
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), {mtl::Arg::B(b.R), mtl::Arg::B(W_, off("blk.1.ple_norm_query.weight")),
                                                       mtl::Arg::B(b.qn), mtl::Arg::V(pa2)}, HC, nT, 256);
            D(P(lple_, "ple_gate_norm", {}, "ple_gate_norm"),
              {mtl::Arg::B(b.keyn), mtl::Arg::B(b.qn), mtl::Arg::B(b.pval), mtl::Arg::B(W_, off("blk.1.ple_norm_conv.weight")),
               mtl::Arg::B(b.gated), mtl::Arg::B(b.normW), mtl::Arg::V(pa2)}, HC, nT, 256);
            D(P(lple_, "ple_conv_add", {}, "ple_conv_add"),
              {mtl::Arg::B(pleHist_), mtl::Arg::B(b.normW), kw_arg(), mtl::Arg::B(b.gated),
               mtl::Arg::B(b.R), mtl::Arg::V(pa2)}, HC * N / 256, nT, 256);
            end_stage("PLE");
        }
    }
    // every row's final residual (the last write applied): the drafter's prompt rows
    {
        GrArgs a{N, HC, LR, (uint32_t) nT, 1u, eps_};
        D(P_(b.lib, "gr_norm"), {mtl::Arg::B(b.R), mtl::Arg::B(b.bo), mtl::Arg::B(b.inj[cur_inj]),
                                mtl::Arg::B(W_, T("output_hc_norm.weight").offset), mtl::Arg::B(b.xn), mtl::Arg::V(a)}, HC, nT, 256);
    }
    auto* timing = prompt_wall_timing() ? &b.command_timing : nullptr;
    if (timing) b.dispatch_plan_ms += now_ms() - rows_done;
    if (!cuts.empty()) {   // (the stage profile is not taken while streaming)
        seg_T_ = nT;
        cut_ids_ = b.ids.as<int32_t>();
        b.gpu_ms += 1000.0 * cx_->run_graph_seg(ds, cuts, [](void* u, int s) { ((Window*) u)->at_cut(s); }, this);
        cut_ids_ = nullptr;
    } else if (stage_ends.empty()) {
        b.gpu_ms += 1000.0 * cx_->run(ds, 1, false, false, timing);
    } else {
        end_stage("final");
        size_t first = 0;
        std::map<std::string, double> timings;
        int router_layer = 0;
        uint64_t grp_hit_sum = 0, grp_hit_cnt = 0;
        uint64_t grp_hist[9] = {};
        for (const auto& [name, last] : stage_ends) {
            const std::vector<mtl::Dispatch> stage(ds.begin() + first, ds.begin() + last);
            const double ms = 1000.0 * cx_->run(stage, 1, false, false, timing);
            timings[name] += ms;
            b.gpu_ms += ms;
            first = last;
            if (latent_on_ && std::strcmp(name, "router_plan") == 0 && router_layer < 48) {
                const int32_t* ids_p = b.ids.as<int32_t>();
                const int32_t* lbl_p = latent_labels_.as<int32_t>() + (size_t) router_layer * NEXP;
                for (int t = 0; t < nT; ++t) {
                    uint32_t mask = 0;
                    for (int k = 0; k < TOPK; ++k) {
                        const int32_t e = ids_p[t * TOPK + k];
                        if (e >= 0 && e < NEXP) mask |= (1u << (lbl_p[e] & 7));
                    }
                    const int pc = __builtin_popcount(mask);
                    grp_hit_sum += (uint64_t) pc;
                    ++grp_hit_cnt;
                    if (pc <= 8) ++grp_hist[pc];
                }
                ++router_layer;
            }
        }
        std::fprintf(stderr, "strata metal latent prompt profile: %d tokens at %lld", nT, (long long) pos0);
        for (const auto& [name, ms] : timings) std::fprintf(stderr, ", %s %.3f ms", name.c_str(), ms);
        if (grp_hit_cnt > 0) {
            std::fprintf(stderr, ", avg_groups=%.3f/%u (h1..8=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu)",
                         (double) grp_hit_sum / (double) grp_hit_cnt, la.groups,
                         (unsigned long long) grp_hist[1], (unsigned long long) grp_hist[2],
                         (unsigned long long) grp_hist[3], (unsigned long long) grp_hist[4],
                         (unsigned long long) grp_hist[5], (unsigned long long) grp_hist[6],
                         (unsigned long long) grp_hist[7], (unsigned long long) grp_hist[8]);
        }
        std::fputc('\n', stderr);
    }
    hp_ = 1 - hp_;
    // the host side of the commit: the PLE history (the last 9 normalized rows) and the n-gram context
    if (ple_on_) {
        using namespace strata::kernels;
        const float* nw = b.normW.as<float>();
        float* hist = pleHist_.as<float>();
        for (int c = 0; c < NG_HC_DIM; ++c) {
            float* col = hist + (size_t) c * NG_HIST;
            float tmp[NG_HIST * 2];
            int k = 0;
            const int keep_old = std::max(0, NG_HIST - nT);
            for (int r = NG_HIST - keep_old; r < NG_HIST; ++r) tmp[k++] = col[r];
            for (int t = std::max(0, nT - NG_HIST); t < nT; ++t) tmp[k++] = nw[(size_t) t * NG_HC_DIM + c];
            for (int r = 0; r < NG_HIST; ++r) col[r] = tmp[r];
        }
    }
    for (int t = 0; t < nT; ++t) {
        ss.ple_prev[0] = ss.ple_prev[1];
        ss.ple_prev[1] = (int32_t) tokens[t];
    }
    last_T_ = 0;   // nothing to commit
    return true;
}

bool Window::prompt(const int64_t* tokens, int64_t n, int64_t pos0,
                    const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err) {
    static const int C0 = [] {
        const char* e = std::getenv("STRATA_METAL_PROMPT_CHUNK");
        return std::max(64, std::min(8192, e ? std::atoi(e) : 2048));
    }();
    // A latent pack's chunk buffers grow with the chunk's rows, beside a pack that already takes most of a smaller
    // Mac's memory: on 64 GB a 4096-row chunk, and the Metal templates' 8192, end the first prompt with
    // "Insufficient Memory", while the default of 2048 fits.  Under 96 GB of RAM a latent chunk is therefore the
    // default at most, whatever the launch template asks for.
    static const int C = [this] {
        const int cap = 2048;
        uint64_t phys = 0;
        size_t len = sizeof phys;
        if (!latent_on_ || C0 <= cap || sysctlbyname("hw.memsize", &phys, &len, nullptr, 0) != 0 || phys >= (96ull << 30))
            return C0;
        std::fprintf(stderr, "strata metal: prompt chunks of %d rows instead of %d (%.0f GB of RAM)\n", cap, C0, phys / 1073741824.0);
        return cap;
    }();
    // Reserve the configured latent chunk once. The warm-up sends prompts of
    // increasing sizes, and the runtime owns these allocations until teardown.
    // SSD streaming: the arena is up before the buffers are placed in it, its region is held while the prompt runs
    // (emptied: the plan's meta words are written again for every chunk), and the chunks are the size that fits
    if (stream_ && !st_->ready() && !stream_arena(err)) return false;
    const int capacity = latent_on_ ? C : (int) std::min<int64_t>(C, std::max<int64_t>(n, 64));
    const double begin = prompt_wall_timing() ? now_ms() : 0;
    if (!pc_setup(capacity)) { err = "metal prompt: setup failed"; return false; }
    pc_idle(false);
    const int CC = stream_ ? pb_.C : C;
    struct Hold {
        Window* w;
        explicit Hold(Window* w_) : w(w_) { if (w) w->prompt_region(true); }
        ~Hold() { if (w) w->prompt_region(false); }
    } hold(stream_ ? this : nullptr);
    if (stream_) std::fprintf(stderr, "strata metal stream: latent prompt of %lld tokens in %lld chunks of up to %d rows\n",
                              (long long) n, (long long) ((n + CC - 1) / CC), CC);
    const double t0 = now_ms();
    pb_.command_timing = {};
    pb_.ple_read_ms = pb_.dispatch_plan_ms = 0;
    pb_.gpu_ms = pb_.host_ms = pb_.mtp_ms = 0;
    for (int64_t c = 0; c < n; c += CC) {
        const int nT = (int) std::min<int64_t>(CC, n - c);
        if (stream_) {
            pb_.meta.as<uint32_t>()[2] = NFF / 64;
            pb_.meta.as<uint32_t>()[5] = (uint32_t) latent_args_.latent / 64;
        }
        if (pos0 + c + nT + 1 >= max_cells_) { err = "metal prompt: the prompt runs past the context"; return false; }
        if (!pc_chunk(tokens + c, nT, pos0 + c, err)) return false;
        if (on_chunk) {
            const double tm0 = now_ms();
            mpsrc_ = &pb_.R;   // the drafter's prompt rows are this chunk's final residuals
            mtp_prompt_end_ = pos0 + n;
            const bool ok = on_chunk(nullptr, nT, pos0 + c, err);
            mtp_prompt_end_ = 0;
            mpsrc_ = nullptr;
            pb_.mtp_ms += now_ms() - tm0;
            if (!ok) return false;
        }
    }
    if (prompt_wall_timing()) {
        const double wall = now_ms() - begin;
        const auto& cmd = pb_.command_timing;
        const double setup = t0 - begin;
        // Host intervals partition wall time. Device time overlaps commit/wait;
        // callbacks and setup may submit additional GPU work outside the measured buffers.
        const double other = wall - setup - pb_.host_ms - pb_.dispatch_plan_ms
                             - cmd.encode_ms - cmd.commit_ms - cmd.wait_ms - pb_.mtp_ms;
        std::fprintf(stderr, "strata metal prompt wall timing: tokens=%lld pos=%lld mode=%s wall_ms=%.3f "
                     "setup_ms=%.3f rows_except_ple_ms=%.3f ple_gather_ms=%.3f dispatch_plan_ms=%.3f "
                     "encode_ms=%.3f commit_ms=%.3f wait_ms=%.3f callback_ms=%.3f other_ms=%.3f "
                     "prompt_buffers_gpu_ms=%.3f\n",
                     (long long)n, (long long)pos0,
                     latent_on_ && std::getenv("STRATA_METAL_LATENT_PROMPT_PROFILE") ? "staged" : "normal",
                     wall, setup, pb_.host_ms - pb_.ple_read_ms, pb_.ple_read_ms, pb_.dispatch_plan_ms,
                     cmd.encode_ms, cmd.commit_ms, cmd.wait_ms, pb_.mtp_ms, other, pb_.gpu_ms);
    }
    if (std::getenv("STRATA_METAL_TRACE") || std::getenv("STRATA_METAL_PROFILE"))
        std::fprintf(stderr, "strata metal: prompt %lld tokens in %.1f ms (GPU %.1f ms, host rows %.1f ms, drafter rows %.1f ms) "
                             "-> %.1f tok/s\n", (long long) n, now_ms() - t0, pb_.gpu_ms, pb_.host_ms, pb_.mtp_ms,
                     1000.0 * (double) n / (now_ms() - t0));
    // Beside a latent pack the idle chunk buffers are several GB: they are lent to the OS until the next prompt (pc_idle).
    // STRATA_METAL_PROMPT_KEEP=1 keeps them as they are.
    static const bool keep = [] { const char* e = std::getenv("STRATA_METAL_PROMPT_KEEP"); return e && std::atoi(e) == 1; }();
    if (latent_on_ && !keep) pc_idle(true);
    return true;
}

bool Window::mtp_prefill_batched(const int32_t* next_tokens, int64_t n, int64_t cell0, int64_t src_skip, std::string& err) {
    PromptBufs& b = pb_;
    if (b.C <= 0 || n <= 0) return false;
    const std::string L = "mtp.layers.0.";
    const std::string hc_pre = L + "attn_hyper_connection";
    auto can_dq = [](int ty) {
        switch (ty) {
            case ref::F32: case ref::BF16: case ref::Q8_0: case ref::Q4_0: case ref::Q5_0:
            case ref::IQ4_NL: case ref::IQ4_XS: case ref::Q2_0: case ref::IQ3_S:
            case ref::Q3_K: case ref::Q4_K: case ref::Q5_K: case ref::Q6_K: return true;
            default: return false;
        }
    };
    const char* req_names[] = {
        "mtp.fc_embedding.weight", "mtp.fc_hidden.weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
    };
    for (const char* name : req_names)
        if (!can_dq(TQ(name).type)) return false;

    mrope_sync(cell0, n);
    if ((int64_t) mpemb_rows_ < n) {
        if (mpemb_rows_ > 0) cx_->free(mpemb_);
        mpemb_rows_ = (size_t) std::max<int64_t>(n, 64);
        mpemb_ = cx_->alloc(4 * mpemb_rows_ * N);
    }
    const gguf::Tensor& te = T("token_embd.weight");
    const size_t rb = ref::row_bytes(te.type, N);
    for (int64_t i = 0; i < n; ++i)
        ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) next_tokens[i] * rb,
                     mpemb_.as<float>() + (size_t) i * N, N);

    const mtl::Buffer& srcR = mpsrc_ ? *mpsrc_ : mtp_src_ ? *mtp_src_ : R_;
    struct RmsArgs { uint32_t n; float eps; };
    struct CombArgs { uint32_t n, hc, n_tok, h_stride; };

    auto P_ = [&](int l, const std::string& fn, const mtl::Constants& c = {}, const std::string& key = "") {
        return P(l, fn, c, "pc:" + (key.empty() ? fn : key));
    };

    for (int64_t c = 0; c < n; c += b.C) {
        const int nT = (int) std::min<int64_t>(b.C, n - c);
        std::vector<mtl::Dispatch> ds;
        ds.reserve(32);
        auto D = [&](const mtl::Pipeline* p, std::vector<mtl::Arg> a, uint32_t gx, uint32_t gy, uint32_t tg, uint32_t gz = 1) {
            mtl::Dispatch d;
            d.p = p;
            d.args = std::move(a);
            d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz;
            d.tg[0] = tg;
            mtl::require_fit(d, "mtp-prefill-batched dispatch");
            ds.push_back(std::move(d));
        };
        auto gemm = [&](const mtl::Buffer& A, const mtl::Buffer& B, const mtl::Buffer& Y, int M, int Nn, int K,
                        size_t a_off = 0, size_t b_off = 0, size_t y_off = 0) {
            int tm = 64, tn = Nn <= 64 ? 32 : 64;
            gemm_tile(cx_->device_name(), Nn, K, tm, tn);
            const std::string fn = "gemm_f16_" + std::to_string(tm) + "_" + std::to_string(tn) + "_4";
            PcGemmArgs g{M, Nn, K, 0};
            D(P_(b.lib, fn), {mtl::Arg::B(A, a_off), mtl::Arg::B(B, b_off), mtl::Arg::B(Y, y_off), mtl::Arg::V(g)},
              (Nn + tn - 1) / tn, (M + tm - 1) / tm, 128);
        };
        auto dq_m = [&](const std::string& name, const mtl::Buffer& out, size_t out_off = 0, uint32_t perm = 0) {
            const gguf::Tensor& t = TQ(name);
            const int n_in = (int) t.shape[0], n_out = t.shape.size() > 1 ? (int) t.shape[1] : 1;
            PcDqArgs a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) ref::row_bytes(t.type, n_in), perm};
            D(P_(b.lib, "dq_f16_" + std::to_string(t.type)), {mtl::Arg::B(MB(name), t.offset), mtl::Arg::B(out, out_off), mtl::Arg::V(a)},
              (n_in / pc_unit_of(t.type) + 63) / 64, n_out, 64);
        };
        auto act16 = [&](const mtl::Buffer& x, const mtl::Buffer& xh, size_t cnt) {
            const uint32_t nn = (uint32_t) cnt;
            D(P_(b.lib, "act_f16"), {mtl::Arg::B(x), mtl::Arg::B(xh), mtl::Arg::V(nn)}, (nn + 255) / 256, 1, 256);
        };
        auto rms = [&](const mtl::Buffer& x, size_t xo, const std::string& w, const mtl::Buffer& y, int width, int rows) {
            RmsArgs a{(uint32_t) width, eps_};
            D(P(lmtp_, "mtp_rms", {}, "mtp_rms"), {mtl::Arg::B(x, xo), mtl::Arg::B(mnorm_, NM(w)), mtl::Arg::B(y), mtl::Arg::V(a)},
              (uint32_t) rows, 1, 256);
        };

        // 1. e = fc_embedding(rms(embed(tok)))
        rms(mpemb_, (size_t) c * N * 4, "mtp.pre_fc_norm_embedding.weight", b.yg, N, nT);
        act16(b.yg, b.ygh, (size_t) nT * N);
        dq_m("mtp.fc_embedding.weight", b.Wout);
        gemm(b.ygh, b.Wout, b.yg, nT, N, N);

        // 2. h = fc_hidden(rms(srcR)) across all HC streams in one (nT * HC) x N GEMM, then mR = h + e
        rms(srcR, (size_t) (src_skip + c) * HC * N * 4, "mtp.pre_fc_norm_hidden.weight", b.xn, HC * N, nT);
        act16(b.xn, b.xnh, (size_t) nT * HC * N);
        dq_m("mtp.fc_hidden.weight", b.Wout);
        gemm(b.xnh, b.Wout, b.qfull, nT * HC, N, N);
        {
            CombArgs ca{N, HC, (uint32_t) nT, 0};
            D(P(lmtp_, "mtp_combine_tcd", {}, "mtp_combine_tcd"),
              {mtl::Arg::B(b.qfull), mtl::Arg::B(b.yg), mtl::Arg::B(b.xn), mtl::Arg::V(ca)},
              ((size_t) nT * HC * N + 255) / 256, 1, 256);
        }

        // 3. attn_hyper_connection read (apply = false) -> b.mixh
        dq_m(hc_pre + ".input_mix_weight_down.weight", b.WD);
        dq_m(hc_pre + ".block_inject_weight.weight", b.WD, (size_t) 2 * LR * HC * N);
        dq_m(hc_pre + ".input_mix_weight_up.weight", b.WU, 0, HC);
        GrArgs gra{N, HC, LR, (uint32_t) nT, 0u, eps_};
        PcEpiArgs ea{(uint32_t) nT, N, HC, LR};
        D(P_(b.lib, "gr_norm_h"), {mtl::Arg::B(b.xn), mtl::Arg::B(b.bo), mtl::Arg::B(b.inj[0]),
                                   mtl::Arg::B(mnorm_, NM(hc_pre + ".hc_norm.weight")), mtl::Arg::B(b.xnh), mtl::Arg::V(gra)},
          HC, nT, 256);
        gemm(b.xnh, b.WD, b.V, nT, LR + HC, HC * N);
        D(P_(b.lib, "gr_epi_down"), {mtl::Arg::B(b.V), mtl::Arg::B(b.loh), mtl::Arg::B(b.inj[1]), mtl::Arg::V(ea)},
          (nT * (LR + HC) + 255) / 256, 1, 256);
        PcGemmArgs gup{nT, HC * N, LR, 0};
        D(P_(b.lib, "gemm_hc_up_64_64_4"), {mtl::Arg::B(b.loh), mtl::Arg::B(b.WU), mtl::Arg::B(b.xnh), mtl::Arg::B(b.mixed),
                                           mtl::Arg::B(b.mixh), mtl::Arg::V(gup), mtl::Arg::V(ea)},
          HC * N / 64, (nT + 63) / 64, 128);

        // 4. K, V, and indexer-K projections -> qsa_prep into MTP KV cache
        dq_m(L + "self_attn.k_proj.weight", b.Wk);
        dq_m(L + "self_attn.v_proj.weight", b.Wv);
        dq_m(L + "self_attn.indexer.index_qk_proj.weight", b.Wout);
        gemm(b.mixh, b.Wk, b.kcur, nT, 512, N);
        gemm(b.mixh, b.Wv, b.vcur, nT, 512, N);
        gemm(b.mixh, b.Wout, b.ikr, nT, 128, N, 0, (size_t) 2 * 512 * N, 0);

        QsaArgs qa{(uint32_t) (cell0 + c), 0, (uint32_t) max_cells_, (uint32_t) nT, eps_};
        D(P_(b.lqsa, "qsa_prep", qsa_c(), qsa_k()),
          {mtl::Arg::B(b.qfull), mtl::Arg::B(b.kcur), mtl::Arg::B(b.vcur), mtl::Arg::B(b.iqr), mtl::Arg::B(b.ikr),
           mtl::Arg::B(mnorm_, NM(L + "self_attn.q_norm.weight")), mtl::Arg::B(mnorm_, NM(L + "self_attn.k_norm.weight")),
           mtl::Arg::B(mnorm_, NM(L + "self_attn.indexer.q_layernorm.weight")),
           mtl::Arg::B(mnorm_, NM(L + "self_attn.indexer.k_layernorm.weight")),
           mtl::Arg::B(cs_), mtl::Arg::B(b.qcur), mtl::Arg::B(b.qidx), mtl::Arg::B(mkq_[0]), mtl::Arg::B(mvq_[0]),
           mtl::Arg::B(mksc_[0]), mtl::Arg::B(mvsc_[0]), mtl::Arg::B(mtail_[0]), mtl::Arg::B(mdead_[0]),
           mtl::Arg::B(mpooled_[0]), mtl::Arg::V(qa), mtl::Arg::B(mrope_)},
          33, nT, 256);

        cx_->run(ds);
    }
    (void) err;
    return true;
}

// Between prompts the chunk buffers are kept but lent to the OS: volatile buffers can be discarded under memory pressure
// without swapping, and kept ones spare the next prompt the GPU's first mapping of new buffers.  They are scratch: a
// chunk writes what it reads, except the two grid constants in `meta`, which are written again here.
void Window::pc_idle(bool idle) {
    PromptBufs& b = pb_;
    if (b.C == 0 || idle == pc_idle_) return;
    b.each([&](mtl::Buffer& x) { cx_->set_idle(x, idle); });
    pc_idle_ = idle;
    if (!idle) {
        const int expert_width = latent_on_ ? (int) latent_args_.latent : N;
        b.meta.as<uint32_t>()[2] = b.v3e ? NFF / (b.gu3[1] * b.gu3[3]) : NFF / 64;
        b.meta.as<uint32_t>()[5] = b.v3e ? N / (b.dn3[1] * b.dn3[3]) : expert_width / 64;
    }
}
