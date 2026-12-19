// Offline regression: this program has no robot connection or control APIs.
#include <array>
#include <limits>
#include <stdexcept>
#include <string>

#include "../serl_robot_infra/fr3_bottle/wrench_guard.hpp"

struct State {
    std::array<double, 6> O_F_ext_hat_K{};
    std::array<double, 6> K_F_ext_hat_K{};
};

void rejects(const State& state, const std::string& expected) {
    try {
        bottle::check_local_wrench(state, 8, 3);
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find(expected) != std::string::npos) return;
        throw;
    }
    throw std::runtime_error("Expected wrench guard rejection: " + expected);
}

int main() {
    State s;
    // A force of 7 N at a 0.5 m lever arm creates 3.5 Nm about the base,
    // with no local moment. Base-origin moment must not trigger the tool cap.
    s.O_F_ext_hat_K = {0, 0, 7, 0, -3.5, 0};
    s.K_F_ext_hat_K = {0, 0, 7, 0, 0, 0};
    bottle::check_local_wrench(s, 8, 3);
    s.O_F_ext_hat_K = {};
    s.K_F_ext_hat_K = {0, 0, 0, 2, 2, 2};
    rejects(s, "torque");  // Vector norm, not individual-axis thresholds.
    s.K_F_ext_hat_K = {6, 6, 0, 0, 0, 0};
    rejects(s, "force");
    for (int i = 0; i < 6; ++i) {
        s.K_F_ext_hat_K = {};
        s.K_F_ext_hat_K[i] = std::numeric_limits<double>::quiet_NaN();
        rejects(s, "Non-finite");
        s.K_F_ext_hat_K[i] = std::numeric_limits<double>::infinity();
        rejects(s, "Non-finite");
    }
    s.K_F_ext_hat_K = {8, 0, 0, 0, 3, 0};
    bottle::check_local_wrench(s, 8, 3);
    return 0;
}
