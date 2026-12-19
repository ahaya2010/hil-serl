#pragma once

#include <cmath>
#include <stdexcept>

namespace bottle {
inline void check_feedback_period(double period, bool first, double limit) {
    if (!std::isfinite(period) || period < 0 || period > limit || (!first && period == 0)) {
        throw std::runtime_error("Feedback period limit exceeded");
    }
}
}  // namespace bottle
