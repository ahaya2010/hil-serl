// Read-only, bounded arm-state recording. No control, recovery or gripper commands.
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include <franka/robot.h>

#include "json_output.hpp"

int main(int argc, char* argv[]) {
    try {
        const char* host = std::getenv("FR3_ROBOT_HOST");
        if (argc != 2 || !host || !*host) {
            throw std::runtime_error("Set FR3_ROBOT_HOST; usage: fr3_record_state OUTPUT_DIR");
        }
        const std::filesystem::path directory(argv[1]);
        std::ofstream output(directory / "arm_states.jsonl");
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output << std::setprecision(17) << std::boolalpha;
        franka::Robot robot(host, franka::RealtimeConfig::kIgnore);
        const auto beginning = std::chrono::steady_clock::now();
        auto previous = beginning - std::chrono::seconds(1);
        bool ready = false;
        robot.read([&](const franka::RobotState& state) {
            const auto now = std::chrono::steady_clock::now();
            if (now - previous < std::chrono::milliseconds(20)) return true;
            previous = now;
            if (now - beginning > std::chrono::seconds(120)) {
                throw std::runtime_error("Read-only recording exceeded 120 seconds");
            }
            output << "{\"host_received_monotonic_ns\":"
                   << std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count()
                   << ",\"robot_time_ms\":" << state.time.toMSec()
                   << ",\"robot_mode\":" << static_cast<int>(state.robot_mode)
                   << ",\"has_errors\":" << static_cast<bool>(state.current_errors);
            const auto field = [&](const char* name, const auto& values) {
                output << ',' << json_string(name) << ':';
                json_array(output, values);
            };
            field("q", state.q); field("dq", state.dq);
            field("tau_J", state.tau_J);
            field("tau_ext_hat_filtered", state.tau_ext_hat_filtered);
            field("O_T_EE", state.O_T_EE);
            field("O_T_EE_d", state.O_T_EE_d);
            field("O_T_EE_c", state.O_T_EE_c);
            field("O_F_ext_hat_K", state.O_F_ext_hat_K);
            field("K_F_ext_hat_K", state.K_F_ext_hat_K);
            field("EE_T_K", state.EE_T_K);
            field("F_T_EE", state.F_T_EE);
            output << "}\n";
            if (!ready) {
                output.flush();
                std::ofstream(directory / "state_ready").put('\n');
                ready = true;
            }
            return !std::filesystem::exists(directory / "STOP_STATE");
        });
        output.flush();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
