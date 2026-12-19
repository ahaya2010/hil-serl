#pragma once

#include <cmath>
#include <stdexcept>

namespace bottle {
// Monitor the wrench at stiffness frame K directly. On the commissioned robot,
// O_F_ext_hat_K moments include p_OK cross f_O; their norm is not the local
// tool torque norm. Do not subtract a guessed payload or a resting bias here.
template <typename State>
void check_local_wrench(const State& state, double force_limit, double torque_limit) {
    const auto& wrench = state.K_F_ext_hat_K;
    for (double value : wrench) {
        if (!std::isfinite(value)) throw std::runtime_error("Non-finite stiffness-frame wrench");
    }
    const double force = std::hypot(wrench[0], wrench[1], wrench[2]);
    const double torque = std::hypot(wrench[3], wrench[4], wrench[5]);
    if (force > force_limit) throw std::runtime_error("External force limit exceeded (K frame)");
    if (torque > torque_limit) throw std::runtime_error("External torque limit exceeded (K frame)");
}
}  // namespace bottle
