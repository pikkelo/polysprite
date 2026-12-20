// Private C ABI used only by the existing Polysprite inference worker.
#include "internal.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

extern "C" SKINTOKENS_API int polysprite_skintokens_v1(
    const char * bundle, const char * mesh_path,
    const char * skeleton_path, const char * output, unsigned humanoid, unsigned beams,
    bool (*cancel)(void *), void * user, char * error, size_t capacity) noexcept {
    struct cancellation_scope {
        cancellation_scope(bool (*callback)(void *), void * context) {
            skintokens::detail::cancel_callback = callback;
            skintokens::detail::cancel_context = context;
        }
        ~cancellation_scope() {
            skintokens::detail::cancel_callback = nullptr;
            skintokens::detail::cancel_context = nullptr;
        }
    } scope(cancel, user);
    const auto check = [&] {
        if (cancel(user)) throw std::runtime_error("cancelled");
    };
    try {
        check();
        skintokens::runtime_options runtime_options;
        runtime_options.device = skintokens::device_kind::automatic;
        auto model = skintokens::model::load(std::filesystem::u8path(bundle), runtime_options);
        if (!model) throw std::runtime_error(model.error().message);
        check();
        auto geometry = skintokens::load_glb_file(std::filesystem::u8path(mesh_path));
        if (!geometry) throw std::runtime_error(geometry.error().message);
        skintokens::generation_options options;
        options.humanoid22 = humanoid != 0;
        options.beams = beams;
        skintokens::result<skintokens::skin> binding;
        if (skeleton_path) {
            auto skeleton = skintokens::load_skeleton_glb_file(std::filesystem::u8path(skeleton_path));
            if (!skeleton) throw std::runtime_error(skeleton.error().message);
            binding = model->bind(*geometry, skeleton->rig, options);
        } else {
            binding = model->rig(*geometry, options);
        }
        check();
        if (!binding) throw std::runtime_error(binding.error().message);
        if (!binding->learned) throw std::runtime_error("Rigging did not produce learned skin weights.");
        skintokens::motion rest;
        rest.frames = 1;
        rest.frames_per_second = 30;
        rest.rig = binding->rig;
        rest.root_translations.assign(1, rest.rig.rest_positions.front());
        rest.local_rotations.assign(rest.rig.names.size(), {});
        auto saved = skintokens::save_skinned_animation_glb_file(
            std::filesystem::u8path(output), *geometry, *binding, rest);
        if (!saved) throw std::runtime_error(saved.error().message);
        check();
        return 0;
    } catch (const std::exception & exception) {
        if (capacity) {
            const auto length = std::min(capacity - 1, std::strlen(exception.what()));
            std::memcpy(error, exception.what(), length);
            error[length] = 0;
        }
    } catch (...) {
        if (capacity) error[0] = 0;
    }
    return cancel(user) ? 2 : 1;
}
