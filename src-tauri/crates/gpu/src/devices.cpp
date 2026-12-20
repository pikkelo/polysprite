#include "ggml-backend.h"
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {
void copy_cstr(char * dst, size_t dst_cap, const char * src) {
    if (!dst || dst_cap == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    const size_t n = std::min(dst_cap - 1, std::strlen(src));
    std::memcpy(dst, src, n);
    dst[n] = '\0';
}

bool is_gpu_dev_type(enum ggml_backend_dev_type ty) {
    return ty == GGML_BACKEND_DEVICE_TYPE_GPU || ty == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

}  // namespace

struct polysprite_gpu_device {
    int32_t index;
    char name[128];
    char description[64];
    uint8_t discrete;
    uint64_t vram_total;
    uint64_t vram_free;
};

extern "C" int32_t polysprite_ggml_list_gpu_devices(polysprite_gpu_device * out, int32_t max_devices) noexcept {
    try {
        const size_t total_devs = ggml_backend_dev_count();
        int32_t gpu_idx = 0;
        for (size_t i = 0; i < total_devs; i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const enum ggml_backend_dev_type ty = ggml_backend_dev_type(dev);
            if (!is_gpu_dev_type(ty)) continue;
            if (out && gpu_idx < max_devices) {
                ggml_backend_dev_props props = {};
                ggml_backend_dev_get_props(dev, &props);
                auto & dst = out[gpu_idx];
                dst.index = gpu_idx;
                const char * human = (props.description && props.description[0]) ? props.description : props.name;
                copy_cstr(dst.name, sizeof(dst.name), human);
                copy_cstr(dst.description, sizeof(dst.description), props.name);
                dst.discrete = (ty == GGML_BACKEND_DEVICE_TYPE_GPU) ? 1 : 0;
                dst.vram_total = (uint64_t)props.memory_total;
                dst.vram_free = (uint64_t)props.memory_free;
            }
            gpu_idx++;
        }
        return gpu_idx;
    } catch (...) {
        return 0;
    }
}
