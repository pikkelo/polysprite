// The C API of accel.h and the helpers of accel_internal.hpp.
#include "accel_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>

#include "core/ggml_extensions.h"

namespace polysprite_accel {

AccelFactory find_accel(const std::string& id);  // registry.cpp

int64_t numel(const polysprite_accel_tensor& t) {
    int64_t n = 1;
    for (int i = 0; i < t.ndim; ++i)
        n *= t.shape[i];
    return n;
}

std::vector<float> to_f32(const polysprite_accel_tensor& t) {
    std::vector<float> out(static_cast<size_t>(numel(t)));
    if (t.dtype == POLYSPRITE_ACCEL_F32)
        std::memcpy(out.data(), t.data, out.size() * sizeof(float));
    else if (t.dtype == POLYSPRITE_ACCEL_F16)
        ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t*>(t.data), out.data(), static_cast<int64_t>(out.size()));
    else
        throw std::runtime_error(std::string("expected a float tensor: ") + t.name);
    return out;
}

std::vector<int64_t> to_i64(const polysprite_accel_tensor& t) {
    if (t.dtype != POLYSPRITE_ACCEL_I64)
        throw std::runtime_error(std::string("expected an int64 tensor: ") + t.name);
    std::vector<int64_t> out(static_cast<size_t>(numel(t)));
    std::memcpy(out.data(), t.data, out.size() * sizeof(int64_t));
    return out;
}

void expect_shape(const polysprite_accel_tensor& t, std::initializer_list<int64_t> shape) {
    bool ok = t.ndim == static_cast<int32_t>(shape.size());
    int i   = 0;
    for (int64_t d : shape) {
        ok = ok && (d < 0 || t.shape[i] == d);
        ++i;
    }
    if (!ok)
        throw std::runtime_error(std::string("unexpected shape for ") + t.name);
}

ggml_backend_t gpu_backend() {
    static ggml_backend_t backend = [] {
        for (auto type : {GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_IGPU}) {
            if (ggml_backend_dev_t dev = ggml_backend_dev_by_type(type)) {
                if (ggml_backend_t b = ggml_backend_dev_init(dev, nullptr)) {
                    sd_ggml_register_extensions(b);
                    return b;
                }
            }
        }
        return static_cast<ggml_backend_t>(nullptr);
    }();
    return backend;
}

static bool all_supported(ggml_backend_t backend, ggml_tensor* t, int depth) {
    if (t == nullptr || t->op == GGML_OP_NONE || depth > 4)
        return true;
    if (!ggml_backend_supports_op(backend, t))
        return false;
    for (auto* src : t->src)
        if (!all_supported(backend, src, depth + 1))
            return false;
    return true;
}

bool gpu_runs_int8() {
    static const bool ok = [] {
        const char* env = std::getenv("POLYSPRITE_ACCEL_INT8");
        if (env && std::string(env) == "0")
            return false;
        ggml_backend_t backend = gpu_backend();
        if (!backend)
            return false;
        ggml_init_params ip = {ggml_tensor_overhead() * 64, nullptr, true};
        ggml_context* ctx   = ggml_init(ip);
        GGMLRunnerContext rc;
        rc.backend  = backend;
        rc.ggml_ctx = ctx;
        auto* x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 64);
        auto* w     = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 256, 64);
        auto* ws    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        auto* b     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        bool result = false;
        try {
            result = all_supported(backend, ggml_ext_linear_i8_tensorwise(&rc, x, w, ws, b, 256, 1.f), 0);
        } catch (const std::exception&) {
            result = false;
        }
        ggml_free(ctx);
        fprintf(stderr, "[ACCEL] large weights in %s\n", result ? "int8" : "fp16 (no int8 linear on this GPU)");
        return result;
    }();
    return ok;
}

namespace {
    struct Resident final : public DeviceResidencyManager {
        bool segmented_compute_enabled() const override { return false; }
        bool prefetch_enabled() const override { return false; }
        bool retains_idle_weights() const override { return true; }
        void register_runtime_owner(uintptr_t) override {}
        void remove_runtime_owner(uintptr_t) override {}
        bool fits_compute_backend_capacity(const DeviceMemoryRequest&, const std::vector<ggml_tensor*>&, bool) const override {
            return true;
        }
        bool assign_compute_backend(const std::vector<ggml_tensor*>&, ggml_backend_t) override { return true; }
        bool prepare_params(const std::vector<ggml_tensor*>&) override { return true; }
        void release_compute_backend_params(const std::vector<ggml_tensor*>&) override {}
        void evict_compute_backend_params(const std::vector<ggml_tensor*>&) override {}
        WeightResidencyInfo inspect_compute_backend_params(const std::vector<ggml_tensor*>&) const override {
            return WeightResidencyInfo{false, 0};
        }
        void update_runtime_residency(uintptr_t, ggml_backend_t, size_t) override {}
        bool ensure_compute_backend_capacity(const DeviceMemoryRequest&, const std::vector<ggml_tensor*>&,
                                             const std::vector<std::vector<ggml_tensor*>>&,
                                             const std::vector<ggml_tensor*>&) override {
            return true;
        }
        WeightPrefetchResult prefetch_params(uintptr_t, const std::vector<ggml_tensor*>&) override {
            return WeightPrefetchResult::AlreadyResident;
        }
        bool activate_prefetched_params(uintptr_t, const std::vector<ggml_tensor*>&) override { return true; }
        void clear_prefetched_params(uintptr_t) override {}
    };
}  // namespace

std::shared_ptr<DeviceResidencyManager> resident_manager() {
    // Runners hold their manager weakly: keep one alive for the process.
    static std::shared_ptr<DeviceResidencyManager> instance = std::make_shared<Resident>();
    return instance;
}

ggml_tensor* Params::add(ggml_type type, int64_t ne0, int64_t ne1, std::vector<uint8_t> bytes) {
    ggml_tensor* t = ggml_new_tensor_2d(ctx_, type, ne0, ne1);
    if (ggml_nbytes(t) != bytes.size())
        throw std::runtime_error("parameter size mismatch");
    pending_.emplace_back(t, std::move(bytes));
    return t;
}

ggml_tensor* Params::f32(const std::vector<float>& v, int64_t ne0, int64_t ne1) {
    std::vector<uint8_t> bytes(v.size() * sizeof(float));
    std::memcpy(bytes.data(), v.data(), bytes.size());
    return add(GGML_TYPE_F32, ne0, ne1, std::move(bytes));
}

ggml_tensor* Params::f16(const std::vector<float>& v, int64_t ne0, int64_t ne1) {
    std::vector<uint8_t> bytes(v.size() * sizeof(ggml_fp16_t));
    ggml_fp32_to_fp16_row(v.data(), reinterpret_cast<ggml_fp16_t*>(bytes.data()), static_cast<int64_t>(v.size()));
    return add(GGML_TYPE_F16, ne0, ne1, std::move(bytes));
}

ggml_tensor* Params::i8(std::vector<int8_t> v, int64_t ne0, int64_t ne1) {
    std::vector<uint8_t> bytes(v.size());
    std::memcpy(bytes.data(), v.data(), v.size());
    return add(GGML_TYPE_I8, ne0, ne1, std::move(bytes));
}

ggml_backend_buffer_t Params::upload(ggml_backend_t backend) {
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_, backend);
    if (!buf)
        throw std::runtime_error("could not allocate the weights on the GPU");
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto& [t, bytes] : pending_)
        ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
    pending_.clear();
    return buf;
}

// sd.cpp's regular Hadamard on one 256-group (core/cpu/int8.cpp: radix-4 butterflies on strides 1, 4, 16, 64, / 16).
static void rotate_group(float* v) {
    constexpr int group = 256;
    for (int i = 0; i < group; ++i)
        v[i] *= 1.f / 16.f;
    for (int stride = 1; stride < group; stride *= 4)
        for (int base = 0; base < group; base += 4 * stride)
            for (int j = 0; j < stride; ++j) {
                const int i   = base + j;
                const float a = v[i], b = v[i + stride], c = v[i + 2 * stride], d = v[i + 3 * stride];
                v[i]              = a + b + c - d;
                v[i + stride]     = a + b - c + d;
                v[i + 2 * stride] = a - b + c + d;
                v[i + 3 * stride] = -a + b + c + d;
            }
}

static Linear finish(Params& p, Linear l, const std::vector<float>& rows_nk, const std::vector<float>& bias, bool int8) {
    if (!bias.empty()) {
        if (static_cast<int64_t>(bias.size()) != l.n)
            throw std::runtime_error("bias size mismatch");
        l.b = p.f32(bias, l.n);
    }
    if (!int8) {
        l.kp = l.k;
        l.w  = l.k * l.n < 4096 ? p.f32(rows_nk, l.k, l.n) : p.f16(rows_nk, l.k, l.n);
        return l;
    }
    l.kp = (l.k + 255) / 256 * 256;
    std::vector<int8_t> q(static_cast<size_t>(l.kp * l.n));
    std::vector<float> scales(static_cast<size_t>(l.n));
    std::vector<float> row(static_cast<size_t>(l.kp));
    for (int64_t r = 0; r < l.n; ++r) {
        std::fill(row.begin(), row.end(), 0.f);
        std::memcpy(row.data(), rows_nk.data() + r * l.k, l.k * sizeof(float));
        float amax = 0.f;
        for (int64_t g = 0; g < l.kp; g += 256) {
            rotate_group(row.data() + g);
        }
        for (float v : row)
            amax = std::max(amax, std::fabs(v));
        const float s = amax / 127.f;
        scales[r]     = s;
        for (int64_t i = 0; i < l.kp; ++i)
            q[r * l.kp + i] = s == 0.f ? 0 : static_cast<int8_t>(std::max(-127.f, std::min(127.f, std::nearbyint(row[i] / s))));
    }
    l.w  = p.i8(std::move(q), l.kp, l.n);
    l.ws = p.f32(scales, l.n);
    return l;
}

Linear make_linear_kn(Params& p, const std::vector<float>& w_kn, int64_t k, int64_t n, const std::vector<float>& bias,
                      bool int8) {
    if (static_cast<int64_t>(w_kn.size()) != k * n)
        throw std::runtime_error("weight size mismatch");
    std::vector<float> rows(w_kn.size());
    for (int64_t i = 0; i < k; ++i)
        for (int64_t j = 0; j < n; ++j)
            rows[j * k + i] = w_kn[i * n + j];
    Linear l;
    l.k = k;
    l.n = n;
    return finish(p, l, rows, bias, int8);
}

Linear make_linear_nk(Params& p, const std::vector<float>& w_nk, int64_t k, int64_t n, const std::vector<float>& bias) {
    if (static_cast<int64_t>(w_nk.size()) != k * n)
        throw std::runtime_error("weight size mismatch");
    Linear l;
    l.k = k;
    l.n = n;
    return finish(p, l, w_nk, bias, false);
}

ggml_tensor* linear(GGMLRunnerContext* rc, ggml_tensor* x, const Linear& l) {
    ggml_context* ctx = rc->ggml_ctx;
    if (l.ws) {
        if (l.kp > l.k)
            x = ggml_pad(ctx, x, static_cast<int>(l.kp - l.k), 0, 0, 0);
        return ggml_ext_linear_i8_tensorwise(rc, x, l.w, l.ws, l.b, 256, 1.f);
    }
    ggml_tensor* y = ggml_mul_mat(ctx, l.w, x);
    return l.b ? ggml_add(ctx, y, l.b) : y;
}

}  // namespace polysprite_accel

using namespace polysprite_accel;

static void write_err(char* err, size_t cap, const std::string& msg) {
    if (err && cap) {
        std::snprintf(err, cap, "%s", msg.c_str());
    }
}

extern "C" void* polysprite_accel_load(const char* id, const polysprite_accel_tensor* weights, int32_t n_weights,
                                       char* err, size_t err_cap) {
    try {
        AccelFactory make = find_accel(id ? id : "");
        if (!make)
            throw std::runtime_error(std::string("no accelerator named ") + (id ? id : ""));
        if (!gpu_backend())
            throw std::runtime_error("no GPU backend");
        return make(Tensors(weights, n_weights)).release();
    } catch (const std::exception& e) {
        write_err(err, err_cap, e.what());
        return nullptr;
    }
}

extern "C" int32_t polysprite_accel_run(void* accel, const polysprite_accel_tensor* inputs, int32_t n_inputs,
                                        polysprite_accel_emit_fn emit, void* user, char* err, size_t err_cap) {
    try {
        static_cast<Accel*>(accel)->run(Tensors(inputs, n_inputs), emit, user);
        return 0;
    } catch (const std::exception& e) {
        write_err(err, err_cap, e.what());
        return 1;
    }
}

extern "C" void polysprite_accel_free(void* accel) {
    delete static_cast<Accel*>(accel);
}
