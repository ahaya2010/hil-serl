// Offline timing-limit checks; no robot libraries or connection APIs.
#include <limits>
#include <stdexcept>

#include "../serl_robot_infra/fr3_bottle/feedback_guard.hpp"

void rejects(double period, bool first) {
    try {
        bottle::check_feedback_period(period, first, .002);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("Invalid feedback period was accepted");
}

int main() {
    bottle::check_feedback_period(0, true, .002);
    bottle::check_feedback_period(.001, false, .002);
    bottle::check_feedback_period(.002, false, .002);
    rejects(0, false);
    rejects(.003, false);
    rejects(.003, true);
    rejects(-.001, true);
    rejects(std::numeric_limits<double>::quiet_NaN(), false);
    rejects(std::numeric_limits<double>::infinity(), false);
    return 0;
}
