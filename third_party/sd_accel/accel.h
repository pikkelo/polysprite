// Polysprite model accelerators: native ggml versions of specific plugin ONNX models.
//
// The GPU worker matches a plugin's ONNX file by its sha256 against its own list (src-tauri/crates/gpu/src/accel.rs)
// and, for a match, runs the accelerator named there instead of ONNX Runtime: same inputs, same outputs. The weights
// come from that ONNX file: the worker hands over every initializer once per use, keyed "<consumer node>:<input>",
// so an accelerator asks for a weight by the node that reads it (ONNX tools rename and merge initializers freely).
//
// Built into sd.cpp's library through POLYSPRITE_ACCEL_DIR (third_party/patches/sd_cpp_anima.patch).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { POLYSPRITE_ACCEL_F32 = 0, POLYSPRITE_ACCEL_F16 = 1, POLYSPRITE_ACCEL_I64 = 2 };

typedef struct {
    const char* name;   // weights: "<consumer node>:<input index>"; inputs and outputs: the ONNX value name
    int32_t dtype;      // POLYSPRITE_ACCEL_*
    int32_t ndim;       // 0..4
    int64_t shape[4];   // ONNX order
    const void* data;   // row-major, little-endian; borrowed for the call
} polysprite_accel_tensor;

typedef void (*polysprite_accel_emit_fn)(const polysprite_accel_tensor* output, void* user);

// NULL with a message in err when the id is unknown, a weight is missing or this GPU can't run it.
void* polysprite_accel_load(const char* id, const polysprite_accel_tensor* weights, int32_t n_weights, char* err,
                            size_t err_cap);
// 0 when every output was emitted; otherwise nonzero with a message in err (the caller falls back to ONNX Runtime).
int32_t polysprite_accel_run(void* accel, const polysprite_accel_tensor* inputs, int32_t n_inputs,
                             polysprite_accel_emit_fn emit, void* user, char* err, size_t err_cap);
void polysprite_accel_free(void* accel);

#ifdef __cplusplus
}
#endif
