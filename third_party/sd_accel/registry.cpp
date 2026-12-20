// Every accelerator, by the id the worker's list names (src-tauri/crates/gpu/src/accel/mod.rs).
#include "accel_internal.hpp"

namespace polysprite_accel {

std::unique_ptr<Accel> make_unimate_v3(const Tensors& weights);  // unimate_v3.cpp

AccelFactory find_accel(const std::string& id) {
    static const std::pair<const char*, AccelFactory> accels[] = {
        {"unimate_v3", make_unimate_v3},
    };
    for (const auto& [name, make] : accels)
        if (id == name)
            return make;
    return nullptr;
}

}  // namespace polysprite_accel
