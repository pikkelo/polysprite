// Shared plumbing for the accelerators in this folder (see accel.h). One accelerator = one .cpp file that defines a
// factory and is listed in registry.cpp.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "accel.h"
#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "device_residency_manager.h"

namespace polysprite_accel {

// Named tensors passed in by the worker (weights or inputs).
class Tensors {
public:
    Tensors(const polysprite_accel_tensor* t, int32_t n) {
        for (int32_t i = 0; i < n; ++i)
            by_name_[t[i].name] = &t[i];
    }
    bool has(const std::string& name) const { return by_name_.count(name) != 0; }
    const polysprite_accel_tensor& get(const std::string& name) const {
        auto it = by_name_.find(name);
        if (it == by_name_.end())
            throw std::runtime_error("missing tensor " + name);
        return *it->second;
    }
    // The first of several names that exists (a bias can be either input of its Add).
    const polysprite_accel_tensor& first(std::initializer_list<std::string> names) const {
        for (const auto& n : names)
            if (has(n))
                return get(n);
        throw std::runtime_error("missing tensor " + *names.begin());
    }

private:
    std::unordered_map<std::string, const polysprite_accel_tensor*> by_name_;
};

int64_t numel(const polysprite_accel_tensor& t);
std::vector<float> to_f32(const polysprite_accel_tensor& t);
std::vector<int64_t> to_i64(const polysprite_accel_tensor& t);
void expect_shape(const polysprite_accel_tensor& t, std::initializer_list<int64_t> shape);

// The GPU backend accelerators run on (never the CPU: without a GPU the worker keeps ONNX Runtime).
ggml_backend_t gpu_backend();
// Whether this GPU runs sd.cpp's int8 convrot linear (group 256) itself, not through a CPU fallback.
bool gpu_runs_int8();
// Weights that stay resident while an accelerator is loaded.
std::shared_ptr<DeviceResidencyManager> resident_manager();

// Parameters created in a runner's params_ctx, uploaded once the buffer is allocated.
class Params {
public:
    explicit Params(ggml_context* ctx) : ctx_(ctx) {}
    ggml_tensor* f32(const std::vector<float>& v, int64_t ne0, int64_t ne1 = 1);
    ggml_tensor* f16(const std::vector<float>& v, int64_t ne0, int64_t ne1);
    ggml_tensor* i8(std::vector<int8_t> v, int64_t ne0, int64_t ne1);
    ggml_backend_buffer_t upload(ggml_backend_t backend);

private:
    ggml_tensor* add(ggml_type type, int64_t ne0, int64_t ne1, std::vector<uint8_t> bytes);
    ggml_context* ctx_;
    std::vector<std::pair<ggml_tensor*, std::vector<uint8_t>>> pending_;
};

// A linear layer: w [K(padded to KP), N] f16 or int8 (convrot group 256, per-row scale ws), bias [N] f32.
struct Linear {
    ggml_tensor* w  = nullptr;
    ggml_tensor* ws = nullptr;
    ggml_tensor* b  = nullptr;
    int64_t k = 0, kp = 0, n = 0;
};

// w_kn: ONNX MatMul layout [K][N]; w_nk: Gemm (transB) layout [N][K]. int8 quantizes like sd.cpp's converter:
// each output row is padded to a multiple of 256, rotated per 256-group, then scaled by max|row| / 127.
Linear make_linear_kn(Params& p, const std::vector<float>& w_kn, int64_t k, int64_t n, const std::vector<float>& bias,
                      bool int8);
Linear make_linear_nk(Params& p, const std::vector<float>& w_nk, int64_t k, int64_t n, const std::vector<float>& bias);
// x [K, ...] -> [N, ...]
ggml_tensor* linear(GGMLRunnerContext* rc, ggml_tensor* x, const Linear& l);

class Accel {
public:
    virtual ~Accel() = default;
    // Throws std::runtime_error on bad inputs or a failed compute.
    virtual void run(const Tensors& inputs, polysprite_accel_emit_fn emit, void* user) = 0;
};

using AccelFactory = std::unique_ptr<Accel> (*)(const Tensors& weights);

}  // namespace polysprite_accel
