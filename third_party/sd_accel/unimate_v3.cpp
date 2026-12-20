// UniMate v3 (GraphAdaLN motion denoiser, describe-motion plugin): one velocity step of unimate/step_v3_fp16.onnx.
//
// Same contract as the ONNX graph. Inputs (B = CFG pair, J joints, F frames):
//   x [B,J,12,F], timesteps [B], caption_emb [B,768], tpos_first [B,J,12], tpos_parents [B,J,12],
//   joint_names_emb [B,J,768], joint_depths [B,J] i64, graph_dist [B,J,J] i64, joint_relations [B,J,J] i64,
//   spectral_feats [B,J,8]
// Output: velocity [B,J,12,F]. All joints and frames are valid (the plugin pads nothing), so there are no masks.
//
// Network (reference: UniMate's models/denoiser, graph_adaln.py + blocks/): y = time + caption (+ pooled T-pose);
// tokens = [T-pose frame, motion frames] per joint, + depth and joint-name embeddings; 10 blocks of adaLN-modulated
// spatial attention (over joints, graph-distance and edge-type biases, spectral RoPE), temporal attention (over
// frames, RoPE base 200) and a SwiGLU MLP; final layer: modulated norm, root token attends to the joints, root and
// joint output heads. Linear layers with K >= 256 run as sd.cpp's int8 convrot (quantized here at load).
//
// Token layout in ggml: [D, J, B, F+1], batch inside frames, so per-skeleton tensors [.., J, B] broadcast over F and
// a joint-and-batch index (j, b) has one stride. Both attentions read q/k/v straight out of the fused qkv output.
#include "accel_internal.hpp"

#include <cmath>
#include <cstring>

namespace polysprite_accel {

namespace {
    constexpr int64_t D = 512, HEADS = 8, HD = 64, POOL_HEADS = 4, POOL_HD = 128, FEAT = 12, BLOCKS = 10;
    constexpr int64_t DEPTHS = 21, GRAPH_ROWS = 6, EIGVECS = 8, SIGN_HIDDEN = 64, MLP_HIDDEN = 1365, MLP_PAD = 1536;
    constexpr float RMS_EPS = 1e-6f, TIME_ROPE_BASE = 200.f;

    struct Mha {  // nn.MultiheadAttention exported as MatMul/MatMul_1/MatMul_2 (q, k, v) + out_proj
        Linear q, k, v, o;
    };

    struct Block {
        ggml_tensor *norm_s, *norm_t, *norm_m, *s_qn, *s_kn, *t_qn, *t_kn, *dist_tab, *rel_tab;
        Linear ada, s_qkv, s_proj, t_qkv, t_proj, w12, w3, dist_proj, rel_proj;
        float dist_scale, rel_scale;
    };

    // A small linear layer evaluated on the CPU (the spectral encoder: per skeleton, not per step).
    struct HostLinear {
        std::vector<float> w, b;  // w [K][N]
        int64_t k = 0, n = 0;
        std::vector<float> operator()(const float* x) const {
            std::vector<float> y(b);
            for (int64_t i = 0; i < k; ++i)
                for (int64_t j = 0; j < n; ++j)
                    y[j] += x[i] * w[i * n + j];
            return y;
        }
    };

    float gelu(float v) { return 0.5f * v * (1.f + std::erf(v / std::sqrt(2.f))); }

    ggml_tensor* rms(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w) {
        return ggml_mul(ctx, ggml_rms_norm(ctx, x, RMS_EPS), w);
    }

    ggml_tensor* mlp2(GGMLRunnerContext* rc, ggml_tensor* x, const Linear& a, const Linear& b) {
        return linear(rc, ggml_silu(rc->ggml_ctx, linear(rc, x, a)), b);
    }

    // [D, k*D, ...] views: part i of a [k*D, B] modulation vector as [D, 1, B, 1]
    ggml_tensor* chunk(ggml_context* ctx, ggml_tensor* mod, int i, int64_t B) {
        ggml_tensor* v = ggml_view_2d(ctx, mod, D, B, mod->nb[1], i * D * ggml_element_size(mod));
        return ggml_reshape_4d(ctx, ggml_cont(ctx, v), D, 1, B, 1);
    }

    // RMSNorm(x) * w, then * (1 + scale) + shift; w and (1 + scale) are folded into one [D, 1, B, 1] vector so the
    // norm and the multiply fuse.
    ggml_tensor* norm_modulate(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* mod, int shift_i,
                               int64_t B) {
        ggml_tensor* scale = ggml_mul(ctx, ggml_scale_bias(ctx, chunk(ctx, mod, shift_i + 1, B), 1.f, 1.f), w);
        return ggml_add(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, x, RMS_EPS), scale), chunk(ctx, mod, shift_i, B));
    }

    // Head h of part (0 q, 1 k, 2 v) of a fused qkv output as a [HD, HEADS, n2, n3] view with the given row strides.
    ggml_tensor* head_view(ggml_context* ctx, ggml_tensor* qkv, int part, int64_t n2, size_t nb2, int64_t n3, size_t nb3) {
        const size_t es = ggml_element_size(qkv);
        return ggml_view_4d(ctx, qkv, HD, HEADS, n2, n3, HD * es, nb2, nb3, part * D * es);
    }

    ggml_tensor* flash(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask) {
        ggml_tensor* o = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.f / std::sqrt(static_cast<float>(HD)), 0.f, 0.f);
        return o;
    }

    // q [hd, Lq, H, N], k [hd, Lk, H, N], v_t [Lk, hd, H, N] -> [hd, Lq, H, N] (the two small pooling attentions)
    ggml_tensor* attend(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v_t, float scale) {
        return ggml_mul_mat(ctx, v_t, ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), nullptr, scale, 0.f));
    }

    // [hd, H, L, N] -> q/k layout [hd, L, H, N] and v layout [L, hd, H, N]
    ggml_tensor* as_qk(ggml_context* ctx, ggml_tensor* t) { return ggml_cont(ctx, ggml_permute(ctx, t, 0, 2, 1, 3)); }
    ggml_tensor* as_vt(ggml_context* ctx, ggml_tensor* t) { return ggml_cont(ctx, ggml_permute(ctx, t, 1, 2, 0, 3)); }

    class UniMateV3 final : public GGMLRunner, public Accel {
    public:
        explicit UniMateV3(const Tensors& w) : GGMLRunner(gpu_backend(), resident_manager()) {
            const bool i8 = gpu_runs_int8();
            Params p(params_ctx);
            auto key = [](const std::string& path, const std::string& op) { return "/m/" + path + "/" + op; };
            // ONNX MatMul + Add pair (weight [K, N]); suffix picks MatMul_1 / Add_1 and so on.
            auto mm_raw = [&](const std::string& path, const std::string& suffix = "") {
                const auto& wt = w.get(key(path, "MatMul" + suffix + ":1"));
                const auto& b  = w.first({key(path, "Add" + suffix + ":0"), key(path, "Add" + suffix + ":1")});
                expect_shape(wt, {-1, -1});
                return HostLinear{to_f32(wt), to_f32(b), wt.shape[0], wt.shape[1]};
            };
            auto mm = [&](const std::string& path, const std::string& suffix = "") {
                HostLinear h = mm_raw(path, suffix);
                return make_linear_kn(p, h.w, h.k, h.n, h.b, i8 && h.k >= 256);
            };
            auto gemm = [&](const std::string& path) {  // Gemm with transB: weight [N, K]
                const auto& wt = w.get(key(path, "Gemm:1"));
                return make_linear_nk(p, to_f32(wt), wt.shape[1], wt.shape[0], to_f32(w.get(key(path, "Gemm:2"))));
            };
            auto norm = [&](const std::string& path) {
                const auto& t = w.get(key(path, "Mul_1:0"));
                return p.f32(to_f32(t), numel(t));
            };
            auto table = [&](const std::string& k, int64_t rows) {
                const auto& t = w.get(k);
                expect_shape(t, {rows, -1});
                return p.f32(to_f32(t), t.shape[1], rows);
            };
            auto two = [&](const std::string& path) {
                const std::string leaf = path.substr(path.rfind('/') + 1);
                return std::make_pair(mm(path + "/" + leaf + ".0"), mm(path + "/" + leaf + ".2"));
            };

            cond_     = gemm("cond_embedder");
            time0_    = gemm("time_embedder/mlp/mlp.0");
            time2_    = gemm("time_embedder/mlp/mlp.2");
            names_    = mm("joint_name_embedder");
            depth_    = table("/m/depth_embedding/Gather:0", DEPTHS);
            root_x_   = two("input_layer/root_x_embedder");
            joint_x_  = two("input_layer/joint_x_embedder");
            root_tp_  = two("input_layer/root_tpos_embedder");
            joint_tp_ = two("input_layer/joint_tpos_embedder");
            par_tp_   = two("input_layer/parent_tpos_embedder");
            fuse_     = two("input_layer/tpos_fuse");

            const std::string pool = "tpos_pool/pool";
            pool_q_    = p.f32(to_f32(w.get(key(pool, "Expand:0"))), D, 4);
            pool_nq_   = norm(pool + "/norm_q");
            pool_nkv_  = norm(pool + "/norm_kv");
            pool_nff_  = norm(pool + "/norm_ff");
            pool_nout_ = norm(pool + "/norm_out");
            pool_attn_ = {mm(pool + "/cross_attn"), mm(pool + "/cross_attn", "_1"), mm(pool + "/cross_attn", "_2"),
                          mm(pool + "/cross_attn/out_proj")};
            pool_w12_  = mm(pool + "/ffn/w12");
            pool_w3_   = mm(pool + "/ffn/w3");
            pool_out_  = gemm(pool + "/out_proj");

            // Shared by every block (the ONNX graph repeats it per block on the same weights).
            const std::string se = "transformer_blocks.0/s_attn/spectral_encoder";
            phi0_ = mm_raw(se + "/phi/phi.0");
            phi2_ = mm_raw(se + "/phi/phi.2");
            rho0_ = mm_raw(se + "/rho/rho.0");
            rho2_ = mm_raw(se + "/rho/rho.2");
            if (phi0_.k != 1 || phi0_.n != SIGN_HIDDEN || rho0_.k != EIGVECS * SIGN_HIDDEN || rho2_.n != HD / 2)
                throw std::runtime_error("unexpected spectral encoder shape");

            // SwiGLU w12 [D, 2*1365] -> [D, 2*1536] with zero columns after each half, so silu(x1) * x2 comes out
            // already padded to w3's 1536 (zero weights: the padding stays 0); w3 gets 171 zero input rows.
            auto mlp = [&](const std::string& path, Linear& w12, Linear& w3) {
                HostLinear a = mm_raw(path + "/w12"), c = mm_raw(path + "/w3");
                if (a.n != 2 * MLP_HIDDEN || c.k != MLP_HIDDEN)
                    throw std::runtime_error("unexpected MLP shape");
                std::vector<float> wa(static_cast<size_t>(D * 2 * MLP_PAD), 0.f), ba(2 * MLP_PAD, 0.f);
                for (int half = 0; half < 2; ++half)
                    for (int64_t j = 0; j < MLP_HIDDEN; ++j) {
                        for (int64_t i = 0; i < D; ++i)
                            wa[i * 2 * MLP_PAD + half * MLP_PAD + j] = a.w[i * a.n + half * MLP_HIDDEN + j];
                        ba[half * MLP_PAD + j] = a.b[half * MLP_HIDDEN + j];
                    }
                std::vector<float> wc(static_cast<size_t>(MLP_PAD * D), 0.f);
                std::memcpy(wc.data(), c.w.data(), c.w.size() * sizeof(float));
                w12 = make_linear_kn(p, wa, D, 2 * MLP_PAD, ba, i8);
                w3  = make_linear_kn(p, wc, MLP_PAD, D, c.b, i8);
            };

            for (int i = 0; i < BLOCKS; ++i) {
                const std::string b = "transformer_blocks." + std::to_string(i);
                Block bk;
                bk.norm_s     = norm(b + "/norm_s");
                bk.norm_t     = norm(b + "/norm_t");
                bk.norm_m     = norm(b + "/norm_mlp");
                bk.s_qn       = norm(b + "/s_attn/q_norm");
                bk.s_kn       = norm(b + "/s_attn/k_norm");
                bk.t_qn       = norm(b + "/t_attn/q_norm");
                bk.t_kn       = norm(b + "/t_attn/k_norm");
                bk.ada        = gemm(b + "/adaLN_modulation/adaLN_modulation.1");
                bk.s_qkv      = mm(b + "/s_attn/qkv");
                bk.s_proj     = mm(b + "/s_attn/proj");
                bk.t_qkv      = mm(b + "/t_attn/qkv");
                bk.t_proj     = mm(b + "/t_attn/proj");
                mlp(b + "/mlp", bk.w12, bk.w3);
                bk.dist_tab   = table(key(b + "/s_attn/graph_dist_embedding", "Gather:0"), GRAPH_ROWS);
                bk.rel_tab    = table(key(b + "/s_attn/graph_rel_embedding", "Gather:0"), GRAPH_ROWS);
                bk.dist_proj  = mm(b + "/s_attn/graph_dist_proj");
                bk.rel_proj   = mm(b + "/s_attn/graph_rel_proj");
                bk.dist_scale = to_f32(w.get(key(b + "/s_attn", "Mul_8:1")))[0];
                bk.rel_scale  = to_f32(w.get(key(b + "/s_attn", "Mul_9:1")))[0];
                blocks_.push_back(bk);
            }

            const std::string fl = "final_layer";
            final_ada_  = gemm(fl + "/adaLN_modulation/adaLN_modulation.1");
            final_norm_ = norm(fl + "/norm_final");
            root_nq_    = norm(fl + "/root_cross_norm_q");
            root_nkv_   = norm(fl + "/root_cross_norm_kv");
            root_attn_  = {mm(fl + "/root_cross_attn"), mm(fl + "/root_cross_attn", "_1"),
                           mm(fl + "/root_cross_attn", "_2"), mm(fl + "/root_cross_attn/out_proj")};
            root_out_   = two(fl + "/root_out");
            joint_out_  = two(fl + "/joint_out");

            weights_ = p.upload(runtime_backend);
        }

        ~UniMateV3() override {
            if (weights_)
                ggml_backend_buffer_free(weights_);
        }

        std::string get_desc() override { return "unimate_v3"; }

        void run(const Tensors& in, polysprite_accel_emit_fn emit, void* user) override {
            const auto& xt = in.get("x");
            expect_shape(xt, {-1, -1, FEAT, -1});
            const int64_t B = xt.shape[0], J = xt.shape[1], F = xt.shape[3], F1 = F + 1;
            if (J < 2)
                throw std::runtime_error("UniMate needs at least two joints");
            expect_shape(in.get("timesteps"), {B});
            expect_shape(in.get("caption_emb"), {B, 768});
            expect_shape(in.get("tpos_first"), {B, J, FEAT});
            expect_shape(in.get("tpos_parents"), {B, J, FEAT});
            expect_shape(in.get("joint_names_emb"), {B, J, 768});
            expect_shape(in.get("joint_depths"), {B, J});
            expect_shape(in.get("graph_dist"), {B, J, J});
            expect_shape(in.get("joint_relations"), {B, J, J});
            expect_shape(in.get("spectral_feats"), {B, J, EIGVECS});

            // Host-side inputs in ggml layout.
            std::vector<float> x = to_f32(xt), motion(static_cast<size_t>(FEAT * J * B * F));
            for (int64_t b = 0; b < B; ++b)
                for (int64_t j = 0; j < J; ++j)
                    for (int64_t c = 0; c < FEAT; ++c)
                        for (int64_t f = 0; f < F; ++f)
                            motion[c + FEAT * (j + J * (b + B * f))] = x[((b * J + j) * FEAT + c) * F + f];
            std::vector<float> t = to_f32(in.get("timesteps")), tfreq(static_cast<size_t>(256 * B));
            for (int64_t b = 0; b < B; ++b)
                for (int i = 0; i < 128; ++i) {
                    const float freq = std::exp(-std::log(10000.f) * static_cast<float>(i) / 128.f);
                    tfreq[b * 256 + i]       = std::cos(t[b] * freq);
                    tfreq[b * 256 + 128 + i] = std::sin(t[b] * freq);
                }
            auto indices = [&](const char* name, int64_t rows, bool clamp) {
                std::vector<int32_t> out;
                for (int64_t v : to_i64(in.get(name))) {
                    if (clamp)
                        v = std::max<int64_t>(0, std::min(v, rows - 1));
                    else if (v < 0 || v >= rows)
                        throw std::runtime_error(std::string(name) + " out of range");
                    out.push_back(static_cast<int32_t>(v));
                }
                return out;
            };
            std::vector<int32_t> depth = indices("joint_depths", DEPTHS, true);
            std::vector<int32_t> dist  = indices("graph_dist", GRAPH_ROWS, false);
            std::vector<int32_t> rel   = indices("joint_relations", GRAPH_ROWS, false);
            std::vector<int32_t> pos(static_cast<size_t>(F1));
            for (int64_t f = 0; f < F1; ++f)
                pos[f] = static_cast<int32_t>(f);
            std::vector<float> caption = to_f32(in.get("caption_emb")), tpos = to_f32(in.get("tpos_first")),
                               parents = to_f32(in.get("tpos_parents")), names = to_f32(in.get("joint_names_emb"));
            std::vector<float> rot = spectral_rotations(to_f32(in.get("spectral_feats")), J * B);

            ggml_tensor* out_node = nullptr;
            auto get_graph        = [&]() -> ggml_cgraph* {
                ggml_cgraph* gf      = new_graph_custom(16384);
                GGMLRunnerContext rc = get_context();
                ggml_context* ctx    = rc.ggml_ctx;
                auto input = [&](ggml_type type, std::initializer_list<int64_t> ne, const void* data) {
                    int64_t n[4] = {1, 1, 1, 1};
                    int i        = 0;
                    for (int64_t v : ne)
                        n[i++] = v;
                    ggml_tensor* tt = ggml_new_tensor(ctx, type, static_cast<int>(ne.size()), n);
                    set_backend_tensor_data(tt, data);
                    return tt;
                };
                Inputs gi;
                gi.motion  = input(GGML_TYPE_F32, {FEAT, J, B, F}, motion.data());
                gi.tfreq   = input(GGML_TYPE_F32, {256, B}, tfreq.data());
                gi.caption = input(GGML_TYPE_F32, {768, B}, caption.data());
                gi.tpos    = input(GGML_TYPE_F32, {FEAT, J, B}, tpos.data());
                gi.parents = input(GGML_TYPE_F32, {FEAT, J, B}, parents.data());
                gi.names   = input(GGML_TYPE_F32, {768, J, B}, names.data());
                gi.depth   = input(GGML_TYPE_I32, {J * B}, depth.data());
                gi.dist    = input(GGML_TYPE_I32, {J * J * B}, dist.data());
                gi.rel     = input(GGML_TYPE_I32, {J * J * B}, rel.data());
                gi.rot     = input(GGML_TYPE_F32, {HD, HD, J * B}, rot.data());
                gi.pos     = input(GGML_TYPE_I32, {F1}, pos.data());
                out_node   = forward(&rc, B, J, F, gi);
                ggml_build_forward_expand(gf, out_node);
                return gf;
            };
            std::vector<float> y;
            bool ok                       = false;
            std::function<bool()> read_cb = [&]() -> bool {
                y.resize(static_cast<size_t>(ggml_nelements(out_node)));
                ggml_backend_tensor_get(out_node, y.data(), 0, y.size() * sizeof(float));
                ok = true;
                return true;
            };
            GGMLRunner::compute(get_graph, 1, false, false, read_cb);
            if (!ok)
                throw std::runtime_error("UniMate compute failed");

            // [12, J, B, F+1] -> [B, J, 12, F], dropping the T-pose frame
            std::vector<float> v(static_cast<size_t>(B * J * FEAT * F));
            for (int64_t b = 0; b < B; ++b)
                for (int64_t j = 0; j < J; ++j)
                    for (int64_t c = 0; c < FEAT; ++c)
                        for (int64_t f = 0; f < F; ++f)
                            v[((b * J + j) * FEAT + c) * F + f] = y[c + FEAT * (j + J * (b + B * (f + 1)))];
            polysprite_accel_tensor out{"velocity", POLYSPRITE_ACCEL_F32, 4, {B, J, FEAT, F}, v.data()};
            emit(&out, user);
        }

    private:
        struct Inputs {
            ggml_tensor *motion, *tfreq, *caption, *tpos, *parents, *names, *depth, *dist, *rel, *rot, *pos;
        };

        // SpectralJointRoPE (SignNet: phi(v) + phi(-v) per eigenvector, then rho) for each (joint, batch), as the
        // matrix of "x * cos + rotate_half(x) * sin": [k_in = 64, m_out = 64] per (j, b), in ggml mul_mat layout.
        std::vector<float> spectral_rotations(const std::vector<float>& feats, int64_t JB) const {
            std::vector<float> rot(static_cast<size_t>(HD * HD * JB), 0.f);
            std::vector<float> h(static_cast<size_t>(EIGVECS * SIGN_HIDDEN));
            for (int64_t jb = 0; jb < JB; ++jb) {
                for (int64_t e = 0; e < EIGVECS; ++e) {
                    for (float sign : {1.f, -1.f}) {
                        const float v = sign * feats[jb * EIGVECS + e];
                        std::vector<float> a = phi0_(&v);
                        for (float& z : a)
                            z = gelu(z);
                        std::vector<float> o = phi2_(a.data());
                        for (int64_t d = 0; d < SIGN_HIDDEN; ++d)
                            h[e * SIGN_HIDDEN + d] = (sign > 0 ? 0.f : h[e * SIGN_HIDDEN + d]) + o[d];
                    }
                }
                std::vector<float> a = rho0_(h.data());
                for (float& z : a)
                    z = gelu(z);
                std::vector<float> ang = rho2_(a.data());  // [32], used for both halves
                float* r = rot.data() + jb * HD * HD;
                for (int64_t m = 0; m < HD; ++m) {
                    const float c = std::cos(ang[m % (HD / 2)]), s = std::sin(ang[m % (HD / 2)]);
                    r[m + HD * m] = c;  // r[k + HD * m]: input k -> output m
                    if (m < HD / 2)
                        r[(m + HD / 2) + HD * m] = -s;
                    else
                        r[(m - HD / 2) + HD * m] = s;
                }
            }
            return rot;
        }

        ggml_tensor* forward(GGMLRunnerContext* rc, int64_t B, int64_t J, int64_t F, const Inputs& in) {
            ggml_context* ctx = rc->ggml_ctx;
            const int64_t F1 = F + 1, N = B * F1;
            auto slice1 = [&](ggml_tensor* t, int64_t from, int64_t count) {  // along ne1
                return ggml_cont(ctx, ggml_view_4d(ctx, t, t->ne[0], count, t->ne[2], t->ne[3], t->nb[1], t->nb[2],
                                                   t->nb[3], from * t->nb[1]));
            };

            // Conditioning vector y [D, B]
            ggml_tensor* y = ggml_add(ctx, mlp2(rc, in.tfreq, time0_, time2_), linear(rc, in.caption, cond_));

            // T-pose embedding [D, J, B] and motion tokens
            ggml_tensor* tp_root   = mlp2(rc, slice1(in.tpos, 0, 1), root_tp_.first, root_tp_.second);
            ggml_tensor* tp_joint  = mlp2(rc, slice1(in.tpos, 1, J - 1), joint_tp_.first, joint_tp_.second);
            ggml_tensor* tp_parent = mlp2(rc, slice1(in.parents, 1, J - 1), par_tp_.first, par_tp_.second);
            ggml_tensor* tp_joints = mlp2(rc, ggml_concat(ctx, tp_joint, tp_parent, 0), fuse_.first, fuse_.second);
            ggml_tensor* tpos_emb  = ggml_concat(ctx, tp_root, tp_joints, 1);
            ggml_tensor* xm = ggml_concat(ctx, mlp2(rc, slice1(in.motion, 0, 1), root_x_.first, root_x_.second),
                                          mlp2(rc, slice1(in.motion, 1, J - 1), joint_x_.first, joint_x_.second), 1);
            ggml_tensor* x  = ggml_concat(ctx, ggml_reshape_4d(ctx, tpos_emb, D, J, B, 1), xm, 3);  // [D, J, B, F1]

            y = ggml_add(ctx, y, tpos_pool(rc, tpos_emb, B, J));

            x = ggml_add(ctx, x, ggml_reshape_4d(ctx, ggml_get_rows(ctx, depth_, in.depth), D, J, B, 1));
            x = ggml_add(ctx, x, ggml_reshape_4d(ctx, linear(rc, in.names, names_), D, J, B, 1));

            ggml_tensor* ys = ggml_silu(ctx, y);
            for (const Block& bk : blocks_)
                x = block(rc, x, ys, bk, B, J, F1, in);

            // Final layer
            ggml_tensor* mod = linear(rc, ys, final_ada_);
            x = norm_modulate(ctx, x, final_norm_, mod, 0, B);
            ggml_tensor* root   = ggml_reshape_2d(ctx, slice1(x, 0, 1), D, N);
            ggml_tensor* joints = ggml_reshape_3d(ctx, slice1(x, 1, J - 1), D, J - 1, N);
            {
                const Mha& a   = root_attn_;
                ggml_tensor* q = linear(rc, rms(ctx, root, root_nq_), a.q);     // [D, N]
                ggml_tensor* k = linear(rc, rms(ctx, joints, root_nkv_), a.k);  // [D, J-1, N]
                ggml_tensor* v = linear(rc, joints, a.v);
                q = as_qk(ctx, ggml_reshape_4d(ctx, q, POOL_HD, POOL_HEADS, 1, N));
                k = as_qk(ctx, ggml_reshape_4d(ctx, k, POOL_HD, POOL_HEADS, J - 1, N));
                v = as_vt(ctx, ggml_reshape_4d(ctx, v, POOL_HD, POOL_HEADS, J - 1, N));
                ggml_tensor* o = attend(ctx, q, k, v, 1.f / std::sqrt(static_cast<float>(POOL_HD)));
                root = ggml_add(ctx, root, linear(rc, ggml_reshape_2d(ctx, o, D, N), a.o));
            }
            ggml_tensor* out_root  = ggml_reshape_4d(ctx, mlp2(rc, root, root_out_.first, root_out_.second), FEAT, 1, B, F1);
            ggml_tensor* out_joint = ggml_reshape_4d(ctx, mlp2(rc, joints, joint_out_.first, joint_out_.second), FEAT,
                                                     J - 1, B, F1);
            return ggml_concat(ctx, out_root, out_joint, 1);  // [12, J, B, F1]
        }

        ggml_tensor* tpos_pool(GGMLRunnerContext* rc, ggml_tensor* tpos_emb, int64_t B, int64_t J) {
            ggml_context* ctx = rc->ggml_ctx;
            const Mha& a      = pool_attn_;
            ggml_tensor* kv   = rms(ctx, tpos_emb, pool_nkv_);                 // [D, J, B]
            ggml_tensor* q    = linear(rc, rms(ctx, pool_q_, pool_nq_), a.q);  // [D, 4]
            q = ggml_repeat_4d(ctx, as_qk(ctx, ggml_reshape_4d(ctx, q, POOL_HD, POOL_HEADS, 4, 1)), POOL_HD, 4,
                               POOL_HEADS, B);
            ggml_tensor* k = as_qk(ctx, ggml_reshape_4d(ctx, linear(rc, kv, a.k), POOL_HD, POOL_HEADS, J, B));
            ggml_tensor* v = as_vt(ctx, ggml_reshape_4d(ctx, linear(rc, kv, a.v), POOL_HD, POOL_HEADS, J, B));
            ggml_tensor* o = attend(ctx, q, k, v, 1.f / std::sqrt(static_cast<float>(POOL_HD)));  // [128, 4q, 4h, B]
            o = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3)), D, 4, B);
            ggml_tensor* qr = ggml_add(ctx, linear(rc, o, a.o), pool_q_);  // [D, 4, B]
            qr = ggml_add(ctx, qr, linear(rc, ggml_swiglu(ctx, linear(rc, rms(ctx, qr, pool_nff_), pool_w12_)), pool_w3_));
            ggml_tensor* mean = ggml_mean(ctx, ggml_cont(ctx, ggml_permute(ctx, qr, 1, 0, 2, 3)));  // [1, D, B]
            return linear(rc, rms(ctx, ggml_reshape_2d(ctx, mean, D, B), pool_nout_), pool_out_);
        }

        ggml_tensor* block(GGMLRunnerContext* rc, ggml_tensor* x, ggml_tensor* ys, const Block& bk, int64_t B,
                           int64_t J, int64_t F1, const Inputs& in) {
            ggml_context* ctx = rc->ggml_ctx;
            const int64_t JB = J * B, N = B * F1;
            ggml_tensor* mod = linear(rc, ys, bk.ada);  // [9*D, B]

            // Spatial attention over joints, per frame. Graph bias as the attention mask [Jk, Jq, H, B] (f16).
            {
                auto graph = [&](ggml_tensor* idx, ggml_tensor* tab, const Linear& proj, float scale) {
                    return ggml_scale(ctx, linear(rc, ggml_get_rows(ctx, tab, idx), proj), scale);  // [H, J*J*B]
                };
                ggml_tensor* bias = ggml_add(ctx, graph(in.dist, bk.dist_tab, bk.dist_proj, bk.dist_scale),
                                             graph(in.rel, bk.rel_tab, bk.rel_proj, bk.rel_scale));
                bias = ggml_permute(ctx, ggml_reshape_4d(ctx, bias, HEADS, J, J, B), 2, 0, 1, 3);
                bias = ggml_cast(ctx, bias, GGML_TYPE_F16);

                ggml_tensor* xs  = norm_modulate(ctx, x, bk.norm_s, mod, 0, B);
                ggml_tensor* qkv = linear(rc, xs, bk.s_qkv);  // [3D, J, B, F1]
                const size_t row = qkv->nb[1];
                // q/k [HD, H, J*B, F1]: per-head norm, then each (j, b) rotation broadcast over frames
                auto qk = [&](int part, ggml_tensor* nw) {
                    ggml_tensor* t = rms(ctx, head_view(ctx, qkv, part, JB, row, F1, row * JB), nw);
                    t              = ggml_mul_mat(ctx, in.rot, t);
                    return ggml_permute(ctx, ggml_reshape_4d(ctx, t, HD, HEADS, J, N), 0, 2, 1, 3);  // [HD, J, H, N]
                };
                ggml_tensor* q = qk(0, bk.s_qn);
                ggml_tensor* k = qk(1, bk.s_kn);
                ggml_tensor* v = ggml_permute(ctx, head_view(ctx, qkv, 2, J, row, N, row * J), 0, 2, 1, 3);
                ggml_tensor* o = flash(ctx, q, k, v, bias);  // [HD, H, J, N] = [D, J, B, F1]
                o = linear(rc, ggml_reshape_4d(ctx, o, D, J, B, F1), bk.s_proj);
                x = ggml_add(ctx, x, ggml_mul(ctx, o, chunk(ctx, mod, 2, B)));
            }
            // Temporal attention over frames, per joint: q/k/v as [HD, F1, H, J*B] views
            {
                ggml_tensor* xt  = norm_modulate(ctx, x, bk.norm_t, mod, 3, B);
                ggml_tensor* qkv = linear(rc, xt, bk.t_qkv);  // [3D, J, B, F1]
                const size_t row = qkv->nb[1], frame = qkv->nb[3];
                auto qk = [&](int part, ggml_tensor* nw) {
                    ggml_tensor* t = rms(ctx, head_view(ctx, qkv, part, F1, frame, JB, row), nw);  // [HD, H, F1, JB]
                    t = ggml_rope_ext(ctx, t, in.pos, nullptr, HD, GGML_ROPE_TYPE_NEOX, 0, TIME_ROPE_BASE, 1.f, 0.f,
                                      1.f, 0.f, 0.f);
                    return ggml_permute(ctx, t, 0, 2, 1, 3);  // [HD, F1, H, JB]
                };
                ggml_tensor* q = qk(0, bk.t_qn);
                ggml_tensor* k = qk(1, bk.t_kn);
                ggml_tensor* v = ggml_permute(ctx, head_view(ctx, qkv, 2, F1, frame, JB, row), 0, 2, 1, 3);
                ggml_tensor* o = flash(ctx, q, k, v, nullptr);  // [HD, H, F1, JB] = [D, F1, J, B]
                o = linear(rc, ggml_reshape_4d(ctx, o, D, F1, J, B), bk.t_proj);
                o = ggml_permute(ctx, o, 0, 3, 1, 2);  // view as [D, J, B, F1]
                x = ggml_add(ctx, x, ggml_mul(ctx, o, chunk(ctx, mod, 5, B)));
            }
            // SwiGLU MLP (hidden padded to 1536 in the weights)
            {
                ggml_tensor* xm = norm_modulate(ctx, x, bk.norm_m, mod, 6, B);
                xm              = linear(rc, ggml_swiglu(ctx, linear(rc, xm, bk.w12)), bk.w3);
                x               = ggml_add(ctx, x, ggml_mul(ctx, xm, chunk(ctx, mod, 8, B)));
            }
            return x;
        }

        ggml_backend_buffer_t weights_ = nullptr;
        Linear cond_, time0_, time2_, names_, pool_w12_, pool_w3_, pool_out_, final_ada_;
        HostLinear phi0_, phi2_, rho0_, rho2_;
        std::pair<Linear, Linear> root_x_, joint_x_, root_tp_, joint_tp_, par_tp_, fuse_, root_out_, joint_out_;
        ggml_tensor *depth_, *pool_q_, *pool_nq_, *pool_nkv_, *pool_nff_, *pool_nout_, *final_norm_, *root_nq_, *root_nkv_;
        Mha pool_attn_, root_attn_;
        std::vector<Block> blocks_;
    };
}  // namespace

std::unique_ptr<Accel> make_unimate_v3(const Tensors& weights) {
    return std::make_unique<UniMateV3>(weights);
}

}  // namespace polysprite_accel
