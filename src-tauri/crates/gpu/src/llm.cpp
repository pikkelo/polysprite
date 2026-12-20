// Private C ABI for the built-in language model, used only by the Polysprite GPU worker.
// libllama shares the worker's single patched GGML with sd.cpp and SkinTokens.
#include "llama.h"
#include "llama-ext.h"
#include "llama-grammar.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct cancelled : std::runtime_error {
    cancelled() : std::runtime_error("cancelled") {}
};
struct too_long : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct out_of_memory : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] {
        // llama_log_set also replaces GGML's callback, which sd.cpp owns; keep GGML's and quiet llama's own logs.
        ggml_log_callback ggml_callback = nullptr;
        void * ggml_user = nullptr;
        ggml_log_get(&ggml_callback, &ggml_user);
        llama_log_set(quiet_log, nullptr);
        ggml_log_set(ggml_callback, ggml_user);
        mtmd_log_set(quiet_log, nullptr);  // mtmd keeps its own callback; GGML's stays untouched
        llama_backend_init();
    });
}

void write_error(const char * message, char * error, size_t capacity) {
    if (!capacity) return;
    const auto length = std::min(capacity - 1, std::strlen(message));
    std::memcpy(error, message, length);
    error[length] = 0;
}

// What the caller is told is happening (`phase(user, kind, fraction)`).
enum phase_kind : int { PHASE_LOAD = 0, PHASE_PREPARE = 1, PHASE_READ = 2, PHASE_PICTURE = 3, PHASE_WRITE = 4 };
using phase_fn = void (*)(void *, int, float);

struct load_cancel {
    bool (*cancel)(void *);
    phase_fn phase;
    void * user;
};

bool load_progress(float fraction, void * context) {
    auto * c = static_cast<load_cancel *>(context);
    c->phase(c->user, PHASE_LOAD, fraction);
    return !c->cancel(c->user);
}

constexpr double MB = 1024.0 * 1024.0;

// What one GPU device would hold for a model + context, and what it has free.
struct device_use {
    double need_mb;
    double free_mb;
};

// VRAM each device keeps free after the load: other apps and Windows take some between the measurement and the
// load, and the card must never spill into shared memory.
constexpr double KEEP_FREE_MB = 512.0;

// The planner's view of a device set: does `uses` fit, with `extra_mb` (the image reader) on each device and
// `KEEP_FREE_MB` left over?
bool uses_fit(const std::vector<device_use> & uses, double extra_mb, double * primary_need) {
    bool ok = true;
    for (size_t i = 0; i < uses.size(); i++) {
        const auto & u = uses[i];
        const double need = u.need_mb + extra_mb;
        if (i == 0 && primary_need) *primary_need = need;
        if (need + KEEP_FREE_MB > u.free_mb) ok = false;
    }
    return ok;
}

struct offload_plan {
    int32_t gpu_layers;  // -1 = every layer and the output
    double need_mb;
    bool short_of_memory;  // every layer doesn't fit and `partial` was false: nothing was planned
    bool out_of_memory;
};

// `measure(n_gpu_layers, uses)` fills the GPU devices' needs at the requested context (empty when the model
// runs on the CPU). Every layer when that fits; else, only when `partial`, the most layers that fit (llama.cpp
// offloads the output first, then the last layers); else out of memory. Never spills.
template <typename Measure>
offload_plan plan_offload(int32_t n_layer, double extra_mb, bool partial, Measure && measure,
                          bool (*cancel)(void *), void * user) {
    std::vector<device_use> uses;
    if (cancel && cancel(user)) throw cancelled();
    measure(-1, uses);
    if (uses.empty()) return {0, 0.0, false, false};
    double need = 0.0;
    if (uses_fit(uses, extra_mb, &need)) return {-1, need, false, false};
    if (!partial) return {0, 0.0, true, false};
    // Largest k in [1, n_layer] (k = output + last k-1 layers) that fits; fitting is monotonic in k.
    int32_t lo = 0, hi = n_layer;
    double best_need = 0.0;
    while (lo < hi) {
        if (cancel && cancel(user)) throw cancelled();
        const int32_t mid = lo + (hi - lo + 1) / 2;
        uses.clear();
        measure(mid, uses);
        if (uses_fit(uses, extra_mb, &need)) {
            lo = mid;
            best_need = need;
        } else {
            hi = mid - 1;
        }
    }
    if (lo == 0) return {0, 0.0, false, true};
    return {lo, best_need, false, false};
}

void context_settings(llama_context_params & p, uint32_t n_ctx, int32_t flash_attn, int32_t kv_type) {
    p.n_ctx = n_ctx;
    p.n_batch = 2048;
    p.n_ubatch = 512;
    // Flash attention and the KV cache type are the caller's; by default llama.cpp's own.
    if (flash_attn == 0) p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (flash_attn == 1) p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (kv_type == 1) {
        p.type_k = GGML_TYPE_Q8_0;
        p.type_v = GGML_TYPE_Q8_0;
    }
}

bool is_gpu_dev(ggml_backend_dev_t dev) {
    const auto ty = ggml_backend_dev_type(dev);
    return ty == GGML_BACKEND_DEVICE_TYPE_GPU || ty == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

// llama.cpp's own memory simulation (what `--fit` uses): load the metadata with no allocations, make the
// context, and read how much each GPU device would hold (weights, KV cache, compute buffers with logits).
void measure_model(const char * path, int32_t n_gpu_layers, uint32_t n_ctx, int32_t flash_attn, int32_t kv_type,
                   std::vector<device_use> & out) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(path, mp), llama_model_free);
    if (!model) throw std::runtime_error("The language model file could not be loaded.");
    llama_context_params cp = llama_context_default_params();
    context_settings(cp, n_ctx, flash_attn, kv_type);
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) throw std::runtime_error("The language model could not be prepared.");
    const int32_t nd = llama_model_n_devices(model.get());
    std::vector<ggml_backend_dev_t> devs;
    for (int32_t i = 0; i < nd; i++) {
        ggml_backend_dev_t dev = llama_model_get_device(model.get(), i);
        if (!is_gpu_dev(dev)) continue;
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        devs.push_back(dev);
        out.push_back({0.0, (double)free_b / MB});
    }
    for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx.get())) {
        if (ggml_backend_buft_is_host(buft)) continue;
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        for (size_t i = 0; i < devs.size(); i++) {
            if (devs[i] == dev) out[i].need_mb += (double)mb.total() / MB;
        }
    }
}

bool ends_with(const std::string & s, const char * suffix) {
    const size_t slen = std::strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

bool is_thinking_control_token(const char * txt) {
    if (!txt || !*txt) return false;
    return std::strcmp(txt, "<|channel>") == 0
        || std::strcmp(txt, "<channel|>") == 0
        || std::strcmp(txt, "<think>") == 0
        || std::strcmp(txt, "</think>") == 0
        || std::strcmp(txt, "<|thought|>") == 0
        || std::strcmp(txt, "<|begin_of_thought|>") == 0
        || std::strcmp(txt, "<|end_of_thought|>") == 0;
}

}  // namespace

struct polysprite_llm_load_info {
    uint32_t n_ctx_used;
    int32_t gpu_layers;
    double est_vram_mb;
};

struct polysprite_llm_vram_plan {
    int32_t gpu_layers;
    double est_vram_mb;
    uint8_t short_of_memory;
    uint8_t out_of_memory;
};

// The planner on a synthetic single-GPU model (unit tests): `layer_weight_mb[n_layer]`, `layer_kv_mb_per_4k[n_layer]`,
// the output layer and the compute buffers; llama.cpp offloads the output first, then the last layers.
extern "C" void polysprite_llm_plan_vram_test(
    uint32_t n_ctx, uint32_t n_layer, const double * layer_weight_mb, const double * layer_kv_mb_per_4k,
    double output_mb, double compute_mb, double mmproj_mb, double free_dedicated_mb, double total_dedicated_mb,
    bool partial, polysprite_llm_vram_plan * out) noexcept {
    if (!out) return;
    try {
        auto measure = [&](int32_t ngl, std::vector<device_use> & uses) {
            if (total_dedicated_mb <= 0.0) return;
            const int32_t k = ngl < 0 ? (int32_t)n_layer + 1 : std::min<int32_t>(ngl, (int32_t)n_layer + 1);
            double need = compute_mb + (k >= 1 ? output_mb : 0.0);
            for (int32_t il = (int32_t)n_layer + 1 - k; il < (int32_t)n_layer; il++) {
                if (il < 0) continue;
                need += layer_weight_mb[il] + layer_kv_mb_per_4k[il] * (double)n_ctx / 4096.0;
            }
            uses.push_back({need, free_dedicated_mb});
        };
        const offload_plan plan = plan_offload((int32_t)n_layer + 1, mmproj_mb, partial, measure, nullptr, nullptr);
        *out = {plan.gpu_layers < 0 ? 999 : plan.gpu_layers, plan.need_mb, (uint8_t)(plan.short_of_memory ? 1 : 0),
                (uint8_t)(plan.out_of_memory ? 1 : 0)};
    } catch (...) {
        *out = {0, 0.0, 0, 1};
    }
}

// Whether `grammar` (GBNF) parses and has a root rule; no model needed.
extern "C" bool polysprite_llm_grammar_ok(const char * grammar) noexcept {
    try {
        llama_grammar_parser parser;
        return parser.parse(grammar) && parser.symbol_ids.count("root") > 0;
    } catch (...) {
        return false;
    }
}

struct polysprite_llm {
    llama_model * model = nullptr;
    llama_context * context = nullptr;
    mtmd_context * vision = nullptr;  // loaded on demand; swapped cleanly if mmproj_path changes
    std::vector<llama_token> cached;
    uint32_t n_ctx_used = 0;
    int32_t gpu_layers = 0;
    int32_t flash_attn = -1;
    double est_vram_mb = 0.0;
    ~polysprite_llm() {
        if (vision) mtmd_free(vision);
        if (context) llama_free(context);
        if (model) llama_model_free(model);
    }
};

// Run prompt-sized batches and one generation step now, so the GPU pipelines inference needs compile
// during loading, not during the first answer: a full batch, a second one over it (attention over
// earlier tokens), an odd-sized one, then one token. The driver caches compiled pipelines; with a cold
// cache, compiling them all takes about a minute.
static void warm_text(polysprite_llm * handle, bool (*cancel)(void *), void * user) {
    const llama_vocab * vocab = llama_model_get_vocab(handle->model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t big = (int32_t)std::min<uint32_t>(512, llama_n_ctx(handle->context) / 4);
    std::vector<llama_token> tokens(big);
    for (int32_t i = 0; i < big; i++) tokens[i] = (llama_token)((i * 7919 + 13) % n_vocab);
    if (llama_vocab_bos(vocab) >= 0) tokens[0] = llama_vocab_bos(vocab);
    const int32_t sizes[] = {big, big, std::max(1, big / 7), 1};
    for (int32_t n : sizes) {
        if (cancel(user)) throw cancelled();
        if (llama_decode(handle->context, llama_batch_get_one(tokens.data(), n))) {
            throw std::runtime_error("The language model failed to start.");
        }
    }
    llama_memory_clear(llama_get_memory(handle->context), true);
    handle->cached.clear();
}

struct polysprite_llm_image {
    const unsigned char * rgb;  // width * height * 3 bytes
    uint32_t width;
    uint32_t height;
};

struct polysprite_llm_stats {
    uint32_t prompt_tokens;
    uint32_t reused_tokens;
    uint32_t generated_tokens;
};

// Load at exactly `n_ctx` with every layer in dedicated GPU memory. When that doesn't fit: without `partial`,
// return 5 (short of memory) with nothing loaded, so the caller can free other engines first; with `partial`,
// offload as many layers as fit (never spill into shared memory).
// `flash_attn`: -1 llama.cpp's default, 0 off, 1 on. `kv_type`: 0 llama.cpp's default (f16), 1 q8_0.
// Returns 0 ok, 1 error, 2 cancelled, 4 out_of_memory (HTTP 507), 5 short of memory.
extern "C" int polysprite_llm_load(const char * path, uint32_t n_ctx, uint64_t mmproj_bytes, int32_t flash_attn,
                                   int32_t kv_type, bool partial, polysprite_llm ** out,
                                   polysprite_llm_load_info * info_out,
                                   bool (*cancel)(void *), phase_fn phase, void * user, char * error,
                                   size_t capacity) noexcept {
    *out = nullptr;
    if (info_out) *info_out = {0, 0, 0.0};
    try {
        if (cancel(user)) throw cancelled();
        init_once();
        phase(user, PHASE_LOAD, 0.0f);

        int32_t n_layer = 0;
        {
            llama_model_params mp = llama_model_default_params();
            mp.n_gpu_layers = 0;
            mp.no_alloc = true;
            mp.load_mode = LLAMA_LOAD_MODE_NONE;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> meta(llama_model_load_from_file(path, mp), llama_model_free);
            if (!meta) throw std::runtime_error("The language model file could not be loaded.");
            n_layer = llama_model_n_layer(meta.get());
        }
        // The image reader's weights plus its working buffers, on top of the model.
        const double mmproj_mb = (double)mmproj_bytes * 1.25 / MB;
        auto measure = [&](int32_t ngl, std::vector<device_use> & uses) {
            measure_model(path, ngl, n_ctx, flash_attn, kv_type, uses);
        };
        const offload_plan plan = plan_offload(n_layer + 1, mmproj_mb, partial, measure, cancel, user);
        if (plan.short_of_memory) return 5;
        if (plan.out_of_memory) {
            throw out_of_memory("Not enough dedicated GPU memory for this language model.");
        }

        auto handle = std::make_unique<polysprite_llm>();
        load_cancel progress{cancel, phase, user};
        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = plan.gpu_layers;
        model_params.progress_callback = load_progress;
        model_params.progress_callback_user_data = &progress;
        handle->model = llama_model_load_from_file(path, model_params);
        if (cancel(user)) throw cancelled();
        if (!handle->model) throw std::runtime_error("The language model file could not be loaded.");

        llama_context_params context_params = llama_context_default_params();
        context_settings(context_params, n_ctx, flash_attn, kv_type);
        handle->context = llama_init_from_model(handle->model, context_params);
        if (!handle->context) throw out_of_memory("The language model did not fit in dedicated GPU memory.");

        handle->n_ctx_used = llama_n_ctx(handle->context);
        handle->gpu_layers = plan.gpu_layers < 0 ? 999 : plan.gpu_layers;
        handle->flash_attn = flash_attn;
        handle->est_vram_mb = plan.need_mb;

        phase(user, PHASE_PREPARE, 0.0f);
        warm_text(handle.get(), cancel, user);
        if (cancel(user)) throw cancelled();

        if (info_out) {
            info_out->n_ctx_used = handle->n_ctx_used;
            info_out->gpu_layers = handle->gpu_layers;
            info_out->est_vram_mb = handle->est_vram_mb;
        }
        *out = handle.release();
        return 0;
    } catch (const cancelled & e) {
        write_error(e.what(), error, capacity);
        return 2;
    } catch (const out_of_memory & e) {
        write_error(e.what(), error, capacity);
        return 4;
    } catch (const std::exception & e) {
        write_error(e.what(), error, capacity);
    } catch (...) {
        write_error("The language model failed to load.", error, capacity);
    }
    return cancel(user) ? 2 : 1;
}

extern "C" void polysprite_llm_free(polysprite_llm * handle) noexcept {
    delete handle;
}

// Whether the loaded model is Gemma 4, whose prompt the worker writes itself (llm.rs `render_gemma4`).
extern "C" bool polysprite_llm_is_gemma4(polysprite_llm * handle) noexcept {
    try {
        const char * tmpl = llama_model_chat_template(handle->model, nullptr);
        char arch[64] = {};
        llama_model_meta_val_str(handle->model, "general.architecture", arch, sizeof(arch));
        return std::strcmp(arch, "gemma4") == 0 || (tmpl && std::strstr(tmpl, "<|turn>") != nullptr);
    } catch (...) {
        return false;
    }
}

// A conversation in the model's own chat format from its GGUF (llama.cpp's built-in formats; no Jinja).
// `thinking`: -1 as the format writes it, 0 off (an empty think block where the format has one), 1 on.
// Returns the length needed (write again with a larger buffer if it is at least `capacity`), or -1 when
// the model has no chat format llama.cpp knows.
extern "C" int32_t polysprite_llm_template(polysprite_llm * handle, const char * const * roles,
                                           const char * const * contents, size_t count,
                                           int32_t thinking, char * out, int32_t capacity) noexcept {
    try {
        const char * tmpl = llama_model_chat_template(handle->model, nullptr);
        if (!tmpl) return -1;
        std::vector<llama_chat_message> chat(count);
        for (size_t i = 0; i < count; i++) chat[i] = {roles[i], contents[i]};
        const int32_t needed = llama_chat_apply_template(tmpl, chat.data(), count, true, nullptr, 0);
        if (needed < 0) return -1;
        std::string formatted((size_t)needed, '\0');
        const int32_t written = llama_chat_apply_template(tmpl, chat.data(), count, true, formatted.data(), needed + 1);
        if (written < 0) return -1;
        formatted.resize((size_t)written);
        if (thinking == 0 && std::strstr(tmpl, "<think>") != nullptr) {
            if (ends_with(formatted, "<think>")) {
                formatted += "\n</think>\n";
            } else if (ends_with(formatted, "<think>\n")) {
                formatted += "</think>\n";
            } else if (std::strstr(tmpl, "enable_thinking") != nullptr && std::strstr(tmpl, "</think>") != nullptr
                       && !ends_with(formatted, "</think>\n\n")) {
                formatted += "<think>\n\n</think>\n\n";
            }
        }
        const int32_t len = (int32_t)formatted.size();
        if (out && capacity > 0) {
            const size_t n = std::min<size_t>((size_t)(capacity - 1), formatted.size());
            std::memcpy(out, formatted.data(), n);
            out[n] = '\0';
        }
        return len;
    } catch (...) {
        return -1;
    }
}

// Load (or swap) the mmproj that lets the model read images. 0 ok, 1 error, 2 cancelled.
extern "C" int polysprite_llm_vision(polysprite_llm * handle, const char * mmproj, bool (*cancel)(void *),
                                     phase_fn phase, void * user, char * error, size_t capacity) noexcept {
    try {
        if (handle->vision) {
            mtmd_free(handle->vision);
            handle->vision = nullptr;
        }
        if (!mmproj || !*mmproj) return 0;
        if (cancel(user)) throw cancelled();
        mtmd_context_params params = mtmd_context_params_default();
        params.use_gpu = true;
        if (handle->flash_attn == 0) params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        if (handle->flash_attn == 1) params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        params.print_timings = false;
        params.warmup = true;
        load_cancel progress{cancel, phase, user};
        phase(user, PHASE_LOAD, 0.0f);
        params.progress_callback = load_progress;
        params.progress_callback_user_data = &progress;
        handle->vision = mtmd_init_from_file(mmproj, handle->model, params);
        if (cancel(user)) {
            if (handle->vision) {
                mtmd_free(handle->vision);
                handle->vision = nullptr;
            }
            throw cancelled();
        }
        if (!handle->vision) throw std::runtime_error("The model's image reader (mmproj) could not be loaded.");
        if (!mtmd_support_vision(handle->vision)) {
            mtmd_free(handle->vision);
            handle->vision = nullptr;
            throw std::runtime_error("This mmproj file doesn't read images.");
        }
        // Read a preview-sized picture after text to compile the GPU pipelines during loading.
        // The image reader warms up only its encoder.
        if (cancel(user)) throw cancelled();
        phase(user, PHASE_PREPARE, 0.0f);
        const uint32_t side = 200;
        std::vector<unsigned char> blank(side * side * 3, 128);
        mtmd_bitmap * bitmap = mtmd_bitmap_init(side, side, blank.data());
        std::unique_ptr<mtmd_input_chunks, void (*)(mtmd_input_chunks *)> chunks(mtmd_input_chunks_init(), mtmd_input_chunks_free);
        std::string text;
        const size_t words = std::min<uint32_t>(1500, llama_n_ctx(handle->context) / 4);
        for (size_t i = 0; i < words; i++) text += " a";
        text += "\n" + std::string(mtmd_default_marker()) + "\n";
        mtmd_input_text input{text.c_str(), text.size(), false, true};
        const int32_t tokenized = mtmd_tokenize(handle->vision, chunks.get(), &input, &bitmap, 1);
        mtmd_bitmap_free(bitmap);
        llama_memory_t memory = llama_get_memory(handle->context);
        llama_memory_clear(memory, true);
        handle->cached.clear();
        llama_pos past = 0;
        const bool failed = tokenized || mtmd_helper_eval_chunks(handle->vision, handle->context, chunks.get(), 0, 0, 2048, true, &past);
        llama_memory_clear(memory, true);
        if (failed) {
            mtmd_free(handle->vision);
            handle->vision = nullptr;
            throw std::runtime_error("The model's image reader failed to start.");
        }
        return 0;
    } catch (const cancelled & e) {
        write_error(e.what(), error, capacity);
        return 2;
    } catch (const std::exception & e) {
        write_error(e.what(), error, capacity);
    } catch (...) {
        write_error("The model's image reader failed to load.", error, capacity);
    }
    return cancel(user) ? 2 : 1;
}

// Returns 0 ok, 1 error, 2 cancelled, 3 prompt too long for the context.
// `max_tokens` 0 means as many as the context has room for after the prompt.
// With images, `prompt` holds one mtmd_default_marker() ("<__media__>") per image, in order.
extern "C" int polysprite_llm_generate(
    polysprite_llm * handle, const char * prompt, const polysprite_llm_image * images, size_t n_images,
    const char * grammar, uint32_t max_tokens,
    float temperature, float top_p, uint32_t seed,
    bool (*cancel)(void *), phase_fn phase, void (*piece)(void *, const char *, size_t), void * user,
    polysprite_llm_stats * stats, char * error, size_t capacity) noexcept {
    llama_sampler * constraint = nullptr;
    llama_sampler * chain = nullptr;
    *stats = {0, 0, 0};
    try {
        if (cancel(user)) throw cancelled();
        llama_context * ctx = handle->context;
        const llama_vocab * vocab = llama_model_get_vocab(handle->model);
        llama_memory_t memory = llama_get_memory(ctx);
        if (n_images) {
            // Images: read the whole prompt again (image chunks don't go in the token cache).
            if (!handle->vision) throw std::runtime_error("This model can't read images.");
            std::vector<mtmd_bitmap *> bitmaps;
            for (size_t i = 0; i < n_images; i++) bitmaps.push_back(mtmd_bitmap_init(images[i].width, images[i].height, images[i].rgb));
            std::unique_ptr<mtmd_input_chunks, void (*)(mtmd_input_chunks *)> chunks(mtmd_input_chunks_init(), mtmd_input_chunks_free);
            mtmd_input_text text{prompt, std::strlen(prompt), false, true};
            const int32_t tokenized = mtmd_tokenize(handle->vision, chunks.get(), &text, bitmaps.data(), bitmaps.size());
            for (auto * b : bitmaps) mtmd_bitmap_free(b);
            if (tokenized == 1) throw std::runtime_error("The prompt and its images don't match.");
            if (tokenized) throw std::runtime_error("An image could not be read.");
            const size_t n_tokens = mtmd_helper_get_n_tokens(chunks.get());
            if (max_tokens == 0) max_tokens = n_tokens < llama_n_ctx(ctx) ? (uint32_t)(llama_n_ctx(ctx) - n_tokens) : 1;
            if (n_tokens + max_tokens > llama_n_ctx(ctx)) throw too_long("The request is too long for the language model.");
            stats->prompt_tokens = (uint32_t)n_tokens;
            llama_memory_clear(memory, true);
            handle->cached.clear();
            if (cancel(user)) throw cancelled();
            phase(user, PHASE_PICTURE, 0.0f);
            llama_pos past = 0;
            if (mtmd_helper_eval_chunks(handle->vision, ctx, chunks.get(), 0, 0, 2048, true, &past)) {
                llama_memory_clear(memory, true);
                throw std::runtime_error("The language model failed to read the prompt.");
            }
        } else {
            const size_t length = std::strlen(prompt);
            std::vector<llama_token> tokens(length + 16);
            int count = llama_tokenize(vocab, prompt, (int32_t)length, tokens.data(), (int32_t)tokens.size(), false, true);
            if (count < 0) {
                tokens.resize(-count);
                count = llama_tokenize(vocab, prompt, (int32_t)length, tokens.data(), (int32_t)tokens.size(), false, true);
            }
            if (count <= 0) throw std::runtime_error("The prompt is empty.");
            tokens.resize(count);
            const uint32_t n_ctx = llama_n_ctx(ctx);
            if (max_tokens == 0) max_tokens = tokens.size() < n_ctx ? (uint32_t)(n_ctx - tokens.size()) : 1;
            if (tokens.size() + max_tokens > n_ctx) throw too_long("The request is too long for the language model.");
            stats->prompt_tokens = (uint32_t)tokens.size();

            // Reuse the cached prefix (usually the system prompt); start over if the cache cannot drop its tail.
            size_t common = 0;
            while (common < handle->cached.size() && common < tokens.size() && handle->cached[common] == tokens[common]) common++;
            if (common == tokens.size()) common--;
            if (!llama_memory_seq_rm(memory, 0, (llama_pos)common, -1)) {
                llama_memory_clear(memory, true);
                common = 0;
            }
            handle->cached.assign(tokens.begin(), tokens.begin() + common);
            stats->reused_tokens = (uint32_t)common;
            phase(user, PHASE_READ, 0.0f);
            for (size_t i = common; i < tokens.size(); i += 2048) {
                if (cancel(user)) throw cancelled();
                const int batch = (int)std::min<size_t>(2048, tokens.size() - i);
                if (llama_decode(ctx, llama_batch_get_one(tokens.data() + i, batch))) {
                    llama_memory_clear(memory, true);
                    handle->cached.clear();
                    throw std::runtime_error("The language model failed to read the prompt.");
                }
                handle->cached.insert(handle->cached.end(), tokens.begin() + i, tokens.begin() + i + batch);
            }
        }

        phase(user, PHASE_WRITE, 0.0f);
        if (grammar && *grammar) {
            constraint = llama_sampler_init_grammar(vocab, grammar, "root");
            if (!constraint) throw std::runtime_error("The answer format is not valid.");
        }
        if (temperature > 0.0f) {
            // Applied to the top candidates only (see `choose`), so no top-k sampler here.
            chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p > 0.0f && top_p <= 1.0f ? top_p : 0.95f, 1));
            llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature));
            llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
        }
        const int n_vocab = llama_vocab_n_tokens(vocab);
        constexpr int TOP = 64;
        std::vector<llama_token_data> candidates(n_vocab);
        const auto allowed = [&](llama_token_data_array & arr) {
            llama_sampler_apply(constraint, &arr);
            size_t kept = 0;
            for (size_t i = 0; i < arr.size; i++)
                if (arr.data[i].logit != -INFINITY) arr.data[kept++] = arr.data[i];
            arr.size = kept;
            arr.selected = -1;
            arr.sorted = false;
        };
        // The 64 likeliest tokens, the grammar checked on those only; the whole vocabulary (slow:
        // the grammar runs on every token) only when none of them fits. Sampling picks among them.
        const auto choose = [&](const float * logits) -> llama_token {
            for (int i = 0; i < n_vocab; i++) candidates[i] = {i, logits[i], 0.0f};
            const auto by_logit = [](const llama_token_data & a, const llama_token_data & b) { return a.logit > b.logit; };
            const int top = std::min(TOP, n_vocab);
            std::nth_element(candidates.begin(), candidates.begin() + top - 1, candidates.end(), by_logit);
            llama_token_data_array arr = {candidates.data(), (size_t)top, -1, false};
            if (constraint) {
                allowed(arr);
                if (arr.size == 0) {
                    for (int i = 0; i < n_vocab; i++) candidates[i] = {i, logits[i], 0.0f};
                    arr = {candidates.data(), (size_t)n_vocab, -1, false};
                    allowed(arr);
                    if (arr.size == 0) throw std::runtime_error("The answer format allows no next token.");
                }
            }
            if (chain) {
                llama_sampler_apply(chain, &arr);
                return arr.data[arr.selected].id;
            }
            return std::max_element(arr.data, arr.data + arr.size, [](auto & a, auto & b) { return a.logit < b.logit; })->id;
        };

        uint32_t generated = 0;
        for (; generated < max_tokens; generated++) {
            if (cancel(user)) {
                stats->generated_tokens = generated;
                throw cancelled();
            }
            const float * logits = llama_get_logits_ith(ctx, -1);
            llama_token token = -1;
            if (!chain) {
                // Greedy: the best token, checked alone against the grammar (cheap and usually fine).
                token = (llama_token)(std::max_element(logits, logits + n_vocab) - logits);
                if (constraint) {
                    llama_token_data one = {token, logits[token], 0.0f};
                    llama_token_data_array single = {&one, 1, -1, false};
                    llama_sampler_apply(constraint, &single);
                    if (single.data[0].logit == -INFINITY) token = -1;
                }
            }
            if (token < 0) token = choose(logits);
            if (constraint) llama_sampler_accept(constraint, token);
            if (chain) llama_sampler_accept(chain, token);
            if (llama_vocab_is_eog(vocab, token)) break;

            if (llama_vocab_is_control(vocab, token)) {
                const char * ctrl = llama_vocab_get_text(vocab, token);
                if (is_thinking_control_token(ctrl)) {
                    piece(user, ctrl, std::strlen(ctrl));
                }
            } else {
                char text[256];
                const int n = llama_token_to_piece(vocab, token, text, sizeof text, 0, false);
                if (n > 0) {
                    piece(user, text, (size_t)n);
                } else if (n < 0) {
                    std::vector<char> big((size_t)(-n));
                    const int m = llama_token_to_piece(vocab, token, big.data(), (int32_t)big.size(), 0, false);
                    if (m > 0) piece(user, big.data(), (size_t)m);
                }
            }

            if (llama_decode(ctx, llama_batch_get_one(&token, 1))) {
                llama_memory_clear(memory, true);
                handle->cached.clear();
                throw std::runtime_error("The language model stopped while writing.");
            }
            if (!n_images) handle->cached.push_back(token);
        }
        stats->generated_tokens = generated;
        if (constraint) llama_sampler_free(constraint);
        if (chain) llama_sampler_free(chain);
        return 0;
    } catch (const cancelled & e) {
        write_error(e.what(), error, capacity);
        if (constraint) llama_sampler_free(constraint);
        if (chain) llama_sampler_free(chain);
        return 2;
    } catch (const too_long & e) {
        write_error(e.what(), error, capacity);
        if (constraint) llama_sampler_free(constraint);
        if (chain) llama_sampler_free(chain);
        return 3;
    } catch (const std::exception & e) {
        write_error(e.what(), error, capacity);
    } catch (...) {
        write_error("The language model failed.", error, capacity);
    }
    if (constraint) llama_sampler_free(constraint);
    if (chain) llama_sampler_free(chain);
    return cancel(user) ? 2 : 1;
}
