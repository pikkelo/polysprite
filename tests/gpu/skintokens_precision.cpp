// Numerical regression for scalar F32 attention. No model weights needed.
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void check(ggml_backend_t backend, int k) {
    constexpr int m = 64, n = 512;
    auto * context = ggml_init({8U << 20, nullptr, true});
    if (!context) throw std::runtime_error("Cannot create precision-check graph");
    auto * a = ggml_new_tensor_2d(context, GGML_TYPE_F32, k, m);
    auto * b = ggml_new_tensor_2d(context, GGML_TYPE_F32, k, n);
    ggml_set_input(a); ggml_set_input(b);
    auto * output = ggml_mul_mat(context, a, b);
    ggml_prec_set_acc(output, GGML_PREC_F32);
    ggml_prec_set_src(output, GGML_PREC_F32, 1);
    auto * graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, output);
    auto * allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!allocator || !ggml_gallocr_alloc_graph(allocator, graph))
        throw std::runtime_error("Cannot allocate precision-check graph");
    std::vector<float> left(size_t(k) * m), right(size_t(k) * n, 0.0F), actual(m * n);
    for (int row = 0; row < m; ++row)
        for (int col = 0; col < k; ++col)
            left[size_t(row) * k + col] = float((col * 13 + row * 7) % 251 - 125) / 128.0F;
    // Sparse operands expose reads beyond the valid reduction range.
    for (int row = 0; row < n; ++row) {
        right[size_t(row) * k] = 0.25F;
        right[size_t(row) * k + k - 17] = 0.5F;
        right[size_t(row) * k + k - 1] = 1.0F;
    }
    ggml_backend_tensor_set(a, left.data(), 0, left.size() * sizeof(float));
    ggml_backend_tensor_set(b, right.data(), 0, right.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("Precision-check graph failed");
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double largest = 0;
    for (int row = 0; row < n; ++row) for (int col = 0; col < m; ++col) {
        const size_t base = size_t(col) * k;
        const double expected = double(left[base]) * 0.25 + double(left[base + k - 17]) * 0.5 + left[base + k - 1];
        const double error = std::abs(double(actual[size_t(row) * m + col]) - expected);
        if (!std::isfinite(error)) throw std::runtime_error("Nonfinite precision-check output");
        largest = std::max(largest, error);
    }
    ggml_gallocr_free(allocator);
    ggml_free(context);
    std::printf("F32 attention K=%d: max error %.9g\n", k, largest);
    if (largest > 1e-6) throw std::runtime_error("Scalar F32 attention lost contributions at the reduction boundary");
}

int main() try {
    auto * backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!backend) throw std::runtime_error("A GGML GPU backend is required");
    std::printf("Precision check: %s\n", ggml_backend_name(backend));
    for (int k : {64, 512, 54000, 54016}) check(backend, k);
    ggml_backend_free(backend);
    return 0;
} catch (const std::exception & error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
