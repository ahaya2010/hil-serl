#include <chrono>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <sstream>
#include <string>

#include <franka/gripper.h>
#include <franka/robot.h>

#include "json_output.hpp"

// This binary has no motion, homing, recovery, load-setting or controller API.
// Robot and gripper measurements are separate reads, not synchronized samples.
int main(int argc, char* argv[]) {
    const char* host = std::getenv("FR3_ROBOT_HOST");
    const std::string mode = argc == 2 ? argv[1] : "--all";
    if (!host || !*host || argc > 2 ||
        (mode != "--arm" && mode != "--gripper" && mode != "--all")) {
        std::cerr << "Set FR3_ROBOT_HOST; usage: fr3_read_state [--arm|--gripper|--all]\n";
        return 2;
    }
    bool success = true;
    std::cout << std::setprecision(17) << std::boolalpha << '{';
    if (mode != "--gripper") {
        std::cout << "\"arm\":";
        try {
            // readOnce also creates a receive thread. Allow a non-RT thread for
            // this measurement-only binary; motion executors must use kEnforce.
            franka::Robot robot(host, franka::RealtimeConfig::kIgnore);
            const auto state = robot.readOnce();
            std::ostringstream body, errors;
            body << std::setprecision(17) << std::boolalpha;
            errors << state.current_errors;
            const auto received = std::chrono::system_clock::now().time_since_epoch();
            const auto monotonic = std::chrono::steady_clock::now().time_since_epoch();
            body << "{\"ok\":true,\"server_version\":" << robot.serverVersion()
                 << ",\"host_received_unix_ns\":"
                 << std::chrono::duration_cast<std::chrono::nanoseconds>(received).count()
                 << ",\"host_received_monotonic_ns\":"
                 << std::chrono::duration_cast<std::chrono::nanoseconds>(monotonic).count()
                 << ",\"robot_time_ms\":" << state.time.toMSec()
                 << ",\"robot_mode\":" << static_cast<int>(state.robot_mode)
                 << ",\"has_errors\":" << static_cast<bool>(state.current_errors)
                 << ",\"current_errors\":" << json_string(errors.str());
            const auto field = [&](const char* name, const auto& values) {
                body << ',' << json_string(name) << ':';
                json_array(body, values);
            };
            field("O_T_EE", state.O_T_EE);
            field("O_T_EE_d", state.O_T_EE_d);
            field("F_T_EE", state.F_T_EE);
            field("EE_T_K", state.EE_T_K);
            field("q", state.q);
            field("dq", state.dq);
            field("tau_J", state.tau_J);
            field("tau_ext_hat_filtered", state.tau_ext_hat_filtered);
            field("O_T_EE_c", state.O_T_EE_c);
            field("O_F_ext_hat_K", state.O_F_ext_hat_K);
            field("K_F_ext_hat_K", state.K_F_ext_hat_K);
            field("F_x_Cee", state.F_x_Cee);
            field("F_x_Cload", state.F_x_Cload);
            field("I_ee", state.I_ee);
            field("I_load", state.I_load);
            field("F_x_Ctotal", state.F_x_Ctotal);
            field("I_total", state.I_total);
            body << ",\"m_ee_kg\":" << state.m_ee
                 << ",\"m_load_kg\":" << state.m_load
                 << ",\"m_total_kg\":" << state.m_total << '}';
            std::cout << body.str();
        } catch (const std::exception& error) {
            success = false;
            std::cout << "{\"ok\":false,\"error\":" << json_string(error.what()) << '}';
        }
    }
    if (mode == "--all") {
        std::cout << ',';
    }
    if (mode != "--arm") {
        std::cout << "\"gripper\":";
        try {
            franka::Gripper gripper(host);
            const auto state = gripper.readOnce();
            const auto monotonic = std::chrono::steady_clock::now().time_since_epoch();
            std::cout << "{\"ok\":true,\"server_version\":" << gripper.serverVersion()
                      << ",\"host_received_monotonic_ns\":"
                      << std::chrono::duration_cast<std::chrono::nanoseconds>(monotonic).count()
                      << ",\"width_m\":" << state.width
                      << ",\"max_width_m\":" << state.max_width
                      << ",\"is_grasped\":" << state.is_grasped
                      << ",\"temperature_c\":" << state.temperature
                      << ",\"gripper_time_ms\":" << state.time.toMSec() << '}';
        } catch (const std::exception& error) {
            success = false;
            std::cout << "{\"ok\":false,\"error\":" << json_string(error.what()) << '}';
        }
    }
    std::cout << "}\n";
    return success ? 0 : 1;
}
