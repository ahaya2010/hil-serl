#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <Eigen/Geometry>

namespace bottle {
using Pose = std::array<double, 16>;

inline Eigen::Matrix4d matrix(const Pose& pose) {
    const Eigen::Matrix4d value = Eigen::Map<const Eigen::Matrix4d>(pose.data());
    const Eigen::Matrix3d rotation = value.topLeftCorner<3, 3>();
    if (!value.allFinite() ||
        (value.row(3) - Eigen::RowVector4d(0, 0, 0, 1)).norm() > 1e-7 ||
        (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm() > 1e-5 ||
        std::abs(rotation.determinant() - 1) > 1e-5) {
        throw std::runtime_error("Invalid finite column-major pose");
    }
    return value;
}

inline double angle(const Pose& first, const Pose& second) {
    const Eigen::Matrix3d relative = matrix(first).topLeftCorner<3, 3>().transpose() *
                                     matrix(second).topLeftCorner<3, 3>();
    return std::acos(std::clamp((relative.trace() - 1) / 2, -1.0, 1.0));
}

inline double distance(const Pose& first, const Pose& second) {
    return (matrix(first).topRightCorner<3, 1>() - matrix(second).topRightCorner<3, 1>()).norm();
}

class Trajectory {
 public:
    Trajectory(const Pose& start, const Pose& target, double duration)
        : start_(matrix(start)), target_(matrix(target)), duration_(duration),
          first_(start_.topLeftCorner<3, 3>()), last_(target_.topLeftCorner<3, 3>()) {
        if (!std::isfinite(duration) || duration < 2 || duration > 120) {
            throw std::runtime_error("Duration must be between 2 and 120 seconds");
        }
        first_.normalize();
        last_.normalize();
    }

    Pose at(double elapsed) const {
        const double u = std::clamp(elapsed / duration_, 0.0, 1.0);
        const double s = u * u * u * (10 + u * (-15 + 6 * u));
        Eigen::Matrix4d value = Eigen::Matrix4d::Identity();
        value.topRightCorner<3, 1>() = (1 - s) * start_.topRightCorner<3, 1>() +
                                      s * target_.topRightCorner<3, 1>();
        value.topLeftCorner<3, 3>() = first_.slerp(s, last_).normalized().toRotationMatrix();
        Pose result{};
        Eigen::Map<Eigen::Matrix4d>(result.data()) = value;
        return result;
    }

 private:
    Eigen::Matrix4d start_, target_;
    double duration_;
    Eigen::Quaterniond first_, last_;
};

template <std::size_t Size>
inline void finite(const std::array<double, Size>& values) {
    for (const double value : values) {
        if (!std::isfinite(value)) throw std::runtime_error("Nonfinite feedback/request");
    }
}

inline void workspace(const Pose& pose, const std::array<double, 3>& low,
                      const std::array<double, 3>& high) {
    matrix(pose);
    finite(low);
    finite(high);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (low[axis] >= high[axis] || pose[12 + axis] < low[axis] || pose[12 + axis] > high[axis]) {
            throw std::runtime_error("EE outside configured workspace");
        }
    }
}
}  // namespace bottle
