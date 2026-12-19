// Read-only model diagnostics. No control, load configuration or recovery APIs.
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include <franka/model.h>
#include <franka/robot.h>

#include "json_output.hpp"

int main(int argc, char** argv) {
    try {
        const char* host = std::getenv("FR3_ROBOT_HOST");
        if ((argc != 1 && argc != 2) || !host || !*host)
            throw std::runtime_error("Set FR3_ROBOT_HOST; optional argument is a saved seven-column joint sample file");
        franka::Robot robot(host, franka::RealtimeConfig::kIgnore);
        auto model = robot.loadModel();
        const auto state = robot.readOnce();
        const auto jacobian = model.bodyJacobian(franka::Frame::kStiffness, state);
        const auto gravity = model.gravity(state);
        std::ostringstream output, errors;
        errors << state.current_errors;
        output << std::setprecision(17) << std::boolalpha
               << "{\"ok\":true,\"motion_sent\":false,\"parameters_written\":false"
               << ",\"robot_mode\":" << static_cast<int>(state.robot_mode)
               << ",\"has_errors\":" << static_cast<bool>(state.current_errors)
               << ",\"current_errors\":" << json_string(errors.str());
        const auto field = [&](const char* name, const auto& values) {
            output << ',' << json_string(name) << ':';
            json_array(output, values);
        };
        field("q", state.q); field("dq", state.dq);
        field("tau_J", state.tau_J); field("tau_ext_hat_filtered", state.tau_ext_hat_filtered);
        field("O_T_EE", state.O_T_EE); field("F_T_EE", state.F_T_EE); field("EE_T_K", state.EE_T_K);
        field("O_F_ext_hat_K", state.O_F_ext_hat_K); field("K_F_ext_hat_K", state.K_F_ext_hat_K);
        field("body_jacobian_K_column_major", jacobian); field("model_gravity_Nm", gravity);
        field("O_ddP_O", state.O_ddP_O);
        field("model_gravity_basis_x", model.gravity(state, {{1., 0., 0.}}));
        field("model_gravity_basis_y", model.gravity(state, {{0., 1., 0.}}));
        field("model_gravity_basis_z", model.gravity(state, {{0., 0., 1.}}));
        field("joint_contact", state.joint_contact); field("cartesian_contact", state.cartesian_contact);
        field("joint_collision", state.joint_collision); field("cartesian_collision", state.cartesian_collision);
        output << ",\"m_ee_kg\":" << state.m_ee << ",\"m_load_kg\":" << state.m_load;
        if (argc == 2) {
            std::ifstream input(argv[1]);
            if (!input) throw std::runtime_error("Cannot read saved joint samples");
            output << ",\"saved_joint_model_samples\":[";
            std::string line;
            std::size_t count = 0;
            while (std::getline(input, line)) {
                if (++count > 1000) throw std::runtime_error("Too many saved samples");
                std::istringstream row(line);
                auto saved = state;
                for (double& value : saved.q) {
                    if (!(row >> value) || !std::isfinite(value))
                        throw std::runtime_error("Invalid saved joint sample");
                }
                std::string extra;
                if (row >> extra) throw std::runtime_error("Trailing saved joint coefficients");
                if (count > 1) output << ',';
                output << '{' << "\"q\":"; json_array(output, saved.q);
                field("model_gravity_basis_x", model.gravity(saved, {{1., 0., 0.}}));
                field("model_gravity_basis_y", model.gravity(saved, {{0., 1., 0.}}));
                field("model_gravity_basis_z", model.gravity(saved, {{0., 0., 1.}}));
                output << '}';
            }
            output << ']';
        }
        output << "}\n";
        std::cout << output.str();
        return 0;
    } catch (const std::exception& error) {
        std::cout << "{\"ok\":false,\"motion_sent\":false,\"parameters_written\":false,\"error\":"
                  << json_string(error.what()) << "}\n";
        return 1;
    }
}
