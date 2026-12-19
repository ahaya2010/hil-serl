// Native FR3 asynchronous joint-position bridge. No ROS or external 1 kHz servo.
// Commands enter over an inherited local SOCK_SEQPACKET fd. No network listener.
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <sys/socket.h>
#include <unistd.h>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <nlohmann/json.hpp>
#include <franka/active_control_base.h>
#include <franka/model.h>
#include <franka/robot.h>

using Json = nlohmann::json;
using Vector7 = Eigen::Matrix<double, 7, 1>;
using Vector6 = Eigen::Matrix<double, 6, 1>;
using Matrix67 = Eigen::Matrix<double, 6, 7>;
using Clock = std::chrono::steady_clock;
volatile std::sig_atomic_t interrupted = 0;
void signal_handler(int) { interrupted = 1; }
long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
template <int N> Eigen::Matrix<double, N, 1> vector(const Json& j) {
    require(j.is_array() && j.size() == N, "Invalid vector dimension");
    Eigen::Matrix<double, N, 1> result;
    for (int i = 0; i < N; ++i) result[i] = j.at(i).get<double>();
    require(result.allFinite(), "Non-finite vector");
    return result;
}
Eigen::Matrix4d transform(const std::array<double, 16>& values) {
    return Eigen::Map<const Eigen::Matrix4d>(values.data());
}
double positive(const Json& j, const char* name, double maximum) {
    const double value = j.at(name).get<double>();
    require(std::isfinite(value) && value > 0 && value <= maximum, std::string("Invalid ") + name);
    return value;
}
struct Limits {
    Eigen::Vector3d low, high;
    Vector7 qlow, qhigh;
    Eigen::Matrix4d ee_tcp;
    double linear, angular, linear_acceleration, angular_acceleration;
    double joint_speed, joint_step, tracking, radius, angle, force, torque;
    bool translation_only, finite_rt_axis, startup_relative, workspace_initialized, smooth_wide;
    std::string collision_profile;
    Json audit;
    explicit Limits(const Json& j) : audit(j) {
        require(j.at("reviewed").get<bool>(), "Limits/payload/TCP must be reviewed before motion");
        const auto image=j.at("system_image").get<std::string>();
        require(image=="5.9.2" || image=="5.10.0", "Revalidate this deployment for a different System Image");
        if(image=="5.10.0") {
            require(j.at("expected_server_version").get<int>()==10,
                    "5.10 deployment requires reviewed protocol 10");
            require(!j.at("expected_robot_model").get<std::string>().empty(),
                    "5.10 deployment requires a reviewed robot model");
        }
        smooth_wide=j.value("profile",std::string())=="wide-teleop-v2";
        startup_relative=smooth_wide || j.value("profile",std::string())=="wide-teleop-v1";
        workspace_initialized=!startup_relative;
        if(startup_relative) {
            require(j.at("workspace_origin")=="startup_tcp" &&
                    !j.contains("reviewed_reference_pose") && !j.contains("workspace_low") &&
                    !j.contains("workspace_high") && !j.contains("motion_profile"),
                    "Wide teleop needs a fresh startup TCP origin, not fixed/waypoint limits");
            low=vector<3>(j.at("workspace_offset_low"));
            high=vector<3>(j.at("workspace_offset_high"));
            require((low.array()<0).all() && (high.array()>0).all(),
                    "Relative workspace must contain the startup TCP");
        } else {
            low = vector<3>(j.at("workspace_low")); high = vector<3>(j.at("workspace_high"));
        }
        qlow = vector<7>(j.at("q_min")); qhigh = vector<7>(j.at("q_max"));
        require((low.array() < high.array()).all() && (qlow.array() < qhigh.array()).all(), "Empty limits");
        // FR3 limits read from this robot's 5.9.2 URDF. Retain a 0.02 rad
        // interior margin even if an edited deployment file widens its bounds.
        const Vector7 model_low=(Vector7()<<-2.9007,-1.8361,-2.9007,-3.077,-2.8763,.4398,-3.0508).finished();
        const Vector7 model_high=(Vector7()<<2.9007,1.8361,2.9007,-.1169,2.8763,4.6216,3.0508).finished();
        require((qlow.array()>=model_low.array()+.02-1e-9).all() &&
                (qhigh.array()<=model_high.array()-.02+1e-9).all(), "Joint limits need 0.02 rad interior margin");
        const auto tcp = vector<16>(j.at("EE_T_TCP"));
        ee_tcp = Eigen::Map<const Eigen::Matrix4d>(tcp.data());
        const auto rotation = ee_tcp.block<3,3>(0,0);
        require((ee_tcp.row(3) - Eigen::RowVector4d(0,0,0,1)).norm() < 1e-8 &&
                (rotation.transpose()*rotation-Eigen::Matrix3d::Identity()).norm() < 1e-6 &&
                std::abs(rotation.determinant()-1.) < 1e-6, "Invalid TCP transform");
        finite_rt_axis=j.value("motion_profile",std::string())=="axis-rt-waypoints-v3";
        require(!finite_rt_axis || j.value("profile",std::string())=="axis-trial-50mm",
                "RT waypoint limits require the fixed 50 mm axis workspace");
        linear = positive(j, "linear_speed_m_s", smooth_wide ? .1 : (finite_rt_axis ? .05 : .01));
        angular = positive(j, "angular_speed_rad_s", smooth_wide ? .5 : .1);
        linear_acceleration = positive(j, "linear_acceleration_m_s2", smooth_wide ? .25 : .05);
        angular_acceleration = positive(j, "angular_acceleration_rad_s2", smooth_wide ? 1. : .2);
        joint_speed = positive(j, "joint_speed_rad_s", smooth_wide ? .5 : .15);
        joint_step = positive(j, "joint_step_rad", .01);
        tracking = positive(j, "tracking_error_rad", .05);
        const bool axis_trial=j.value("profile",std::string())=="axis-trial-50mm";
        radius = smooth_wide ? 0. : positive(j, "session_radius_m", startup_relative ? .4 : (axis_trial ? .052 : .03));
        angle = positive(j, "session_angle_rad", smooth_wide ? M_PI : (startup_relative ? .5235987755982988 : .3));
        force = positive(j, "force_limit_N", smooth_wide ? 50. : 20.);
        torque = positive(j, "torque_limit_Nm", smooth_wide ? 40. : 5.);
        translation_only = j.value("translation_only", false);
        collision_profile = j.value("collision_profile", std::string("preserve"));
        if(smooth_wide) {
            require(j.at("workspace_shape")=="box" && !j.contains("session_radius_m") &&
                    collision_profile=="preserve" && force<=50. && torque<=40. &&
                    tracking<=.01 && low.cwiseAbs().maxCoeff()<=1. &&
                    high.cwiseAbs().maxCoeff()<=1., "Invalid quintic teleop workspace/guards");
            positive(j,"joint_acceleration_rad_s2",1.);
            positive(j,"joint_jerk_rad_s3",20.);
            const double horizon=positive(j,"smoothing_seconds",1.5);
            require(horizon>=.1,"Quintic smoothing horizon must be >= 0.1 s");
        } else if(startup_relative) {
            require(collision_profile=="preserve" && force<=10. && torque<=3. &&
                    linear<=.005 && angular<=.005 && joint_speed<=.03 &&
                    joint_step<=.001 && tracking<=.01 &&
                    linear_acceleration<=.005 && angular_acceleration<=.02 &&
                    low.cwiseAbs().maxCoeff()<=radius && high.cwiseAbs().maxCoeff()<=radius,
                    "Wide teleop preserves collision settings and low-speed/force guards");
        }
        require(collision_profile=="preserve" || collision_profile=="libfranka_0_20_5_examples" ||
                collision_profile=="axis_rt_50mm_v3",
                "Unknown collision profile");
        if(finite_rt_axis || collision_profile=="axis_rt_50mm_v3")
            require(finite_rt_axis && collision_profile=="axis_rt_50mm_v3" &&
                    force<=15. && torque<=5. && angular<=.05 &&
                    tracking<=.01 && radius<=.052 && angle<=.035,
                    "RT axis profile exceeds its reviewed bounds");
        if(collision_profile=="libfranka_0_20_5_examples") {
            const bool expanded=j.value("profile",std::string())=="free-space-v3";
            require(force<=10. && torque<=3. && linear<=.005 && angular<=.005 &&
                    radius<=(axis_trial ? .052 : (expanded ? .03 : .02)) && angle<=(expanded ? .08726646260 : .05235987756),
                    "Collision profile only reviewed for restricted 10 N / 3 Nm free-space commissioning");
        }
    }
    void initialize_workspace(const Eigen::Matrix4d& initial) {
        if(!startup_relative) return;
        require(!workspace_initialized,"Startup workspace cannot be recentered during a session");
        require(initial.allFinite() &&
                (initial.row(3)-Eigen::RowVector4d(0,0,0,1)).norm()<1e-8 &&
                (initial.block<3,3>(0,0).transpose()*initial.block<3,3>(0,0)-
                 Eigen::Matrix3d::Identity()).norm()<1e-6 &&
                std::abs(initial.block<3,3>(0,0).determinant()-1.)<1e-6,
                "Invalid startup TCP pose");
        low+=initial.block<3,1>(0,3);
        high+=initial.block<3,1>(0,3);
        std::array<double,16> reference{};
        Eigen::Map<Eigen::Matrix4d>(reference.data())=initial;
        audit["reviewed_reference_pose"]=reference;
        if(!smooth_wide) audit["reviewed_workspace_radius_m"]=radius;
        audit["reviewed_workspace_angle_rad"]=angle;
        audit["workspace_low"]=std::array<double,3>{low[0],low[1],low[2]};
        audit["workspace_high"]=std::array<double,3>{high[0],high[1],high[2]};
        workspace_initialized=true;
    }
    void deployment_model(int server_version, const std::string& model) const {
        require(server_version==10,"Revalidate robot protocol version");
        if(audit.at("system_image")=="5.10.0") {
            require(model==audit.at("expected_robot_model").get<std::string>(),
                    "Robot model differs from reviewed 5.10 deployment");
        }
    }
    void payload(const franka::RobotState& s) const {
        require(std::abs(s.m_ee-audit.at("expected_m_ee_kg").get<double>()) < 1e-5 &&
                std::abs(s.m_load-audit.at("expected_m_load_kg").get<double>()) < 1e-5,
                "Robot payload differs from reviewed configuration");
        for (const auto& field : {"F_T_EE", "EE_T_K"}) {
            const auto expected = vector<16>(audit.at(field));
            const auto& actual = std::string(field)=="F_T_EE" ? s.F_T_EE : s.EE_T_K;
            require((expected-Eigen::Map<const Eigen::Matrix<double,16,1>>(actual.data())).norm()<1e-6,
                    "Robot tool/stiffness frame changed");
        }
        for (const auto& item : {std::make_pair("F_x_Cee", &s.F_x_Cee),
                                 std::make_pair("F_x_Cload", &s.F_x_Cload)}) {
            require((vector<3>(audit.at(item.first))-
                     Eigen::Map<const Eigen::Vector3d>(item.second->data())).norm()<1e-6,
                    "Robot payload center of mass changed; recheck local configuration");
        }
        for (const auto& item : {std::make_pair("I_ee", &s.I_ee),
                                 std::make_pair("I_load", &s.I_load)}) {
            require((vector<9>(audit.at(item.first))-
                     Eigen::Map<const Eigen::Matrix<double,9,1>>(item.second->data())).norm()<1e-6,
                    "Robot payload inertia changed; recheck local configuration");
        }
    }
    void pose(const Eigen::Matrix4d& tcp, const Eigen::Matrix4d& initial) const {
        require(workspace_initialized && tcp.allFinite() && initial.allFinite(),
                "Workspace uninitialized or non-finite pose");
        const Eigen::Vector3d p = tcp.block<3,1>(0,3);
        require((p.array()>=low.array()).all() && (p.array()<=high.array()).all(), "TCP outside reviewed workspace");
        if(audit.contains("reviewed_reference_pose")) {
            const auto values=vector<16>(audit.at("reviewed_reference_pose"));
            const Eigen::Matrix4d reference=Eigen::Map<const Eigen::Matrix4d>(values.data());
            const bool axis_trial=audit.value("profile",std::string())=="axis-trial-50mm";
            if(!smooth_wide) require((p-reference.block<3,1>(0,3)).norm()<=positive(audit,"reviewed_workspace_radius_m",
                    startup_relative ? .4 : (axis_trial ? .052 : .03)),
                    "TCP outside fixed reviewed radius; restarting cannot extend clearance");
            require(Eigen::AngleAxisd(reference.block<3,3>(0,0).transpose()*tcp.block<3,3>(0,0)).angle()
                    <=positive(audit,"reviewed_workspace_angle_rad",smooth_wide ? M_PI : (startup_relative ? .5235987755982988 : .3)),
                    "TCP outside fixed reviewed orientation; restarting cannot extend clearance");
        }
        if(!smooth_wide) require((p-initial.block<3,1>(0,3)).norm() <= radius, "Session translation limit");
        require(Eigen::AngleAxisd(initial.block<3,3>(0,0).transpose()*tcp.block<3,3>(0,0)).angle()<=angle,
                "Session rotation limit");
    }
    bool reference_step_allowed(const Eigen::Matrix4d& current,
                                const Eigen::Matrix4d& next,
                                const Eigen::Matrix4d& initial) const {
        // Reserve 0.5 mm / 0.1 degree before the hard measured-state guard.
        // If already in that margin, permit inward steps without recentering.
        if(!workspace_initialized || !current.allFinite() || !next.allFinite() ||
           !initial.allFinite()) return false;
        const auto within=[](double before,double after,double bound,double margin) {
            return after<=bound && after<=std::max(bound-margin,before);
        };
        const Eigen::Vector3d p=current.block<3,1>(0,3), n=next.block<3,1>(0,3);
        for(int i=0;i<3;++i)
            if(!within(p[i],n[i],high[i],.0005) ||
               !within(-p[i],-n[i],-low[i],.0005)) return false;
        const auto around=[&](const Eigen::Matrix4d& origin,double r,double a) {
            const auto angle_from=[&](const Eigen::Matrix4d& pose) {
                return Eigen::AngleAxisd(origin.block<3,3>(0,0).transpose()*pose.block<3,3>(0,0)).angle();
            };
            return (smooth_wide || within((p-origin.block<3,1>(0,3)).norm(),
                          (n-origin.block<3,1>(0,3)).norm(),r,.0005)) &&
                   within(angle_from(current),angle_from(next),a,a>=M_PI-1e-9 ? 0. : .001745329252);
        };
        if(!around(initial,radius,angle)) return false;
        if(audit.contains("reviewed_reference_pose")) {
            const auto values=vector<16>(audit.at("reviewed_reference_pose"));
            const Eigen::Matrix4d fixed=Eigen::Map<const Eigen::Matrix4d>(values.data());
            if(!around(fixed,smooth_wide ? 0. : audit.at("reviewed_workspace_radius_m").get<double>(),
                       audit.at("reviewed_workspace_angle_rad").get<double>())) return false;
        }
        return true;
    }
    void state(const franka::RobotState& s, const Eigen::Matrix4d& initial) const {
        require(!static_cast<bool>(s.current_errors), "Robot reports errors");
        require(s.robot_mode==franka::RobotMode::kMove || s.robot_mode==franka::RobotMode::kIdle,
                "Robot not Idle/Move");
        const Vector7 q = Eigen::Map<const Vector7>(s.q.data());
        require(q.allFinite() && (q.array()>=qlow.array()).all() && (q.array()<=qhigh.array()).all(),
                "Measured joints outside reviewed limits");
        const Vector6 wrench = Eigen::Map<const Vector6>(s.K_F_ext_hat_K.data());
        require(wrench.allFinite(), "Non-finite estimated K-frame wrench");
        require(wrench.head<3>().norm()<=force && wrench.tail<3>().norm()<=torque,
                "Estimated K-frame wrench exceeds software norm limit: force="+std::to_string(wrench.head<3>().norm())+
                " N (limit "+std::to_string(force)+"), torque="+std::to_string(wrench.tail<3>().norm())+
                " Nm (limit "+std::to_string(torque)+")");
        pose(transform(s.O_T_EE)*ee_tcp, initial);
        payload(s);
    }
};
// Exact collision arrays from libfranka 0.20.5 examples/examples_common.cpp.
// Do not copy its impedance setters: this profile changes collision behavior only.
// Successful return acknowledges a write, not a readback or physical validation.
template <class Robot> Json configure_collision(Robot& robot, const Limits& limits) {
    Json report={{"type","collision_configuration"},{"profile",limits.collision_profile},
                 {"software_force_norm_N",limits.force},{"software_torque_norm_Nm",limits.torque}};
    if(limits.collision_profile=="preserve") {
        report["applied"]=false;
        report["controller_thresholds"]="unknown_retained";
        return report;
    }
    std::array<double,7> joint_accel, joint_nominal;
    std::array<double,6> cartesian_accel, cartesian_nominal;
    joint_accel.fill(20.); joint_nominal.fill(10.);
    cartesian_accel.fill(20.); cartesian_nominal.fill(10.);
    if(limits.collision_profile=="axis_rt_50mm_v3") {
        auto cartesian_upper_nominal=cartesian_nominal;
        // Keep the 10 N contact indication. The upper translation thresholds
        // exceed our 15 N norm stop; rotational/joint arrays stay unchanged.
        for(size_t i=0;i<3;++i) cartesian_upper_nominal[i]=20.;
        robot.setCollisionBehavior(joint_accel,joint_accel,joint_nominal,joint_nominal,
                                   cartesian_accel,cartesian_accel,cartesian_nominal,cartesian_upper_nominal);
        report["applied"]=true;
        report["joint_lower_upper_acceleration_Nm"]=joint_accel;
        report["joint_lower_upper_nominal_Nm"]=joint_nominal;
        report["cartesian_lower_upper_acceleration_N_N_N_Nm_Nm_Nm"]=cartesian_accel;
        report["cartesian_lower_nominal_N_N_N_Nm_Nm_Nm"]=cartesian_nominal;
        report["cartesian_upper_nominal_N_N_N_Nm_Nm_Nm"]=cartesian_upper_nominal;
        report["restored_on_exit"]=false;
        report["readback_available"]=false;
        return report;
    }
    robot.setCollisionBehavior(joint_accel,joint_accel,joint_nominal,joint_nominal,
                               cartesian_accel,cartesian_accel,cartesian_nominal,cartesian_nominal);
    report["applied"]=true;
    report["joint_lower_upper_acceleration_Nm"]=joint_accel;
    report["joint_lower_upper_nominal_Nm"]=joint_nominal;
    report["cartesian_lower_upper_acceleration_N_N_N_Nm_Nm_Nm"]=cartesian_accel;
    report["cartesian_lower_upper_nominal_N_N_N_Nm_Nm_Nm"]=cartesian_nominal;
    report["restored_on_exit"]=false;
    return report;
}
struct Command {
    long long sequence, sent;
    bool enabled;
    Vector6 action;
};
Command parse_command(const Json& j, long long last_seq, long long now) {
    Command c{j.at("sequence").get<long long>(), j.at("sent_monotonic_ns").get<long long>(),
              j.at("enabled").get<bool>(), vector<6>(j.at("action"))};
    require(c.sequence>last_seq && c.sent>0 && now>=c.sent && now-c.sent<=150000000,
            "Stale, future or replayed command");
    require(c.action.cwiseAbs().maxCoeff()<=1., "Action outside normalized bounds");
    if (!c.enabled) c.action.setZero();
    return c;
}
Vector7 next_joint_target(const Vector7& previous, const Vector7& delta) {
    // Integrate the commanded reference, including during nonzero input. Feeding
    // measured q back into each target injects tracking error and encoder noise
    // into the trajectory and makes the requested speed depend on compliance.
    return previous+delta;
}
struct InputRamp {
    Vector6 velocity=Vector6::Zero();
    Vector6 update(const Vector6& action, bool enabled, double dt, const Limits& limits) {
        require(std::isfinite(dt) && dt>0 && dt<=.05, "Invalid integration period");
        if(!enabled) {velocity.setZero();return velocity;}
        for(int offset : {0,3}) {
            Eigen::Vector3d desired=action.segment<3>(offset);
            desired/=std::max(1.,desired.norm());
            desired*=offset==0 ? limits.linear : limits.angular;
            if(desired.isZero(0.)) {velocity.segment<3>(offset).setZero();continue;}
            const Eigen::Vector3d change=desired-velocity.segment<3>(offset);
            const double max_change=(offset==0 ? limits.linear_acceleration : limits.angular_acceleration)*dt;
            velocity.segment<3>(offset)+=change*std::min(1.,max_change/std::max(1e-12,change.norm()));
        }
        // A disabled/released/zero input never leaves a queued ramp-down motion.
        // The native point-to-point generator handles the final physical stop.
        return velocity*dt;
    }
};
Vector7 bound_joint_delta(const Vector7& delta, double dt, const Limits& limits) {
    const double maximum=std::min(limits.joint_step,limits.joint_speed*dt);
    return delta*std::min(1.,maximum/std::max(1e-12,delta.cwiseAbs().maxCoeff()));
}
void send_json(int fd, const Json& j) {
    const std::string encoded=j.dump();
    const auto sent=send(fd, encoded.data(), encoded.size(), MSG_DONTWAIT|MSG_NOSIGNAL);
    require(sent==static_cast<ssize_t>(encoded.size()), "State consumer disconnected or queue full");
}
Json state_json(const franka::RobotState& s, const franka::Model& model, long long received) {
    const auto jac=model.zeroJacobian(franka::Frame::kEndEffector,s);
    const Vector6 twist=Eigen::Map<const Matrix67>(jac.data())*Eigen::Map<const Vector7>(s.dq.data());
    std::array<double,6> velocity{}; Eigen::Map<Vector6>(velocity.data())=twist;
    return {{"type","state"},{"host_received_monotonic_ns",received},{"robot_time_ms",s.time.toMSec()},
        {"q",s.q},{"dq",s.dq},{"q_d",s.q_d},{"dq_d",s.dq_d},{"ddq_d",s.ddq_d},
        {"tau_J",s.tau_J},{"tau_J_d",s.tau_J_d},{"tau_ext_hat_filtered",s.tau_ext_hat_filtered},
        {"O_T_EE",s.O_T_EE},{"F_T_EE",s.F_T_EE},
        {"EE_T_K",s.EE_T_K},{"O_dP_EE",velocity},{"O_F_ext_hat_K",s.O_F_ext_hat_K},
        {"K_F_ext_hat_K",s.K_F_ext_hat_K},{"m_ee_kg",s.m_ee},{"m_load_kg",s.m_load},
        {"F_x_Cee",s.F_x_Cee},{"F_x_Cload",s.F_x_Cload},{"I_ee",s.I_ee},{"I_load",s.I_load},
        {"joint_contact",s.joint_contact},{"joint_collision",s.joint_collision},
        {"cartesian_contact",s.cartesian_contact},{"cartesian_collision",s.cartesian_collision},
        {"robot_mode",static_cast<int>(s.robot_mode)},{"has_errors",static_cast<bool>(s.current_errors)},
        {"current_errors",static_cast<std::string>(s.current_errors)},
        {"last_motion_errors",static_cast<std::string>(s.last_motion_errors)},
        {"control_command_success_rate",s.control_command_success_rate}};
}
struct Watchdog {
    std::function<void()> stop;
    std::atomic<bool> done{false}, tripped{false};
    std::atomic<long long> command_ns{now_ns()}, state_ns{now_ns()};
    std::thread thread;
    explicit Watchdog(std::function<void()> stop_action):stop(std::move(stop_action)),thread([this]{
        while (!done) {
            const auto now=now_ns();
            if (interrupted || now-command_ns>150000000 || now-state_ns>100000000) {
                tripped=true;
                std::cerr<<Json({{"type","watchdog_stop"},{"signal",bool(interrupted)},
                    {"command_age_ms",(now-command_ns.load())/1e6},
                    {"state_age_ms",(now-state_ns.load())/1e6}}).dump()<<'\n';
                try {stop();} catch(const std::exception& e) {std::cerr<<"watchdog stop: "<<e.what()<<'\n';}
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }) {}
    ~Watchdog(){done=true;thread.join();}
};

Vector7 holding_reference(const franka::RobotState& state) {
    const Vector7 measured=Eigen::Map<const Vector7>(state.q.data());
    const Vector7 desired=Eigen::Map<const Vector7>(state.q_d.data());
    require(measured.allFinite() && desired.allFinite() &&
            (desired-measured).cwiseAbs().maxCoeff()<=.005,
            "Initial desired/measured joint discrepancy; inspect robot before control");
    return desired;
}

int main(int argc,char** argv) {
    std::signal(SIGINT,signal_handler); std::signal(SIGTERM,signal_handler);
    try {
        require(argc>=2,"Use --check-limits LIMITS.json, --inspect, --monitor FD, or --control FD LIMITS.json");
        const std::string mode=argv[1];
        if(mode=="--check-limits") {
            require(argc==3,"Use --check-limits LIMITS.json");
            std::ifstream file(argv[2]); require(bool(file),"Cannot read limits");
            Json j; file>>j; const Limits checked(j);
            std::cout<<Json({{"valid",true},{"motion_started",false},
                {"profile",checked.audit.value("profile",std::string("legacy"))}}).dump()<<'\n';
            return 0;
        }
        require((mode=="--inspect" && argc==2) || (mode=="--monitor" && argc==3) ||
                (mode=="--control" && argc==4),"Invalid mode/arguments");
        const bool control=mode=="--control";
        std::unique_ptr<Limits> limits;
        if(control) {
            std::ifstream file(argv[3]); require(bool(file),"Cannot read limits");
            Json j; file>>j; limits=std::make_unique<Limits>(j);
            require(!limits->finite_rt_axis,"RT axis profile is restricted to the finite waypoint executor");
            require(!limits->smooth_wide,"Quintic profile requires wide_teleop.cpp synchronous backend");
        }
        const char* host=std::getenv("FR3_ROBOT_HOST"); require(host && *host,"Set FR3_ROBOT_HOST");
        franka::Robot robot(host,franka::RealtimeConfig::kIgnore);
        auto model=robot.loadModel();
        auto state=robot.readOnce();
        if(mode=="--inspect") {
            auto data=state_json(state,model,now_ns());
            data["server_version"]=robot.serverVersion();
            data["model_description"]=robot.getRobotModel();
            data["motion_started"]=false;
            std::cout<<data.dump(2)<<'\n'; return 0;
        }
        const int fd=std::stoi(argv[2]); require(fd>=3,"Invalid IPC fd");
        const Eigen::Matrix4d initial=transform(state.O_T_EE)*(control ? limits->ee_tcp : Eigen::Matrix4d::Identity());
        const Vector7 initial_target=control && limits->audit.at("system_image")=="5.10.0"
            ? holding_reference(state) : Vector7(Eigen::Map<const Vector7>(state.q.data()));
        std::unique_ptr<franka::ActiveControlBase> active;
        std::unique_ptr<Watchdog> watchdog;
        if(control) {
            limits->initialize_workspace(initial);
            limits->deployment_model(robot.serverVersion(),robot.getRobotModel());
            limits->state(state,initial);
            require(state.robot_mode==franka::RobotMode::kIdle,"Robot must be Idle before starting control");
            require(Eigen::Map<const Vector7>(state.dq.data()).cwiseAbs().maxCoeff()<.01,"Robot must be stationary");
            if(limits->startup_relative) {
                const Json session={{"type","control_session"},{"origin_source","native_startup_O_T_EE_times_EE_T_TCP"},
                    {"captured_monotonic_ns",now_ns()},{"resolved_limits",limits->audit}};
                std::cerr<<session.dump()<<std::endl;
                send_json(fd,session);
            }
            std::cerr<<configure_collision(robot,*limits).dump()<<std::endl;
            active=robot.startAsyncJointPositionControl(
                research_interface::robot::Move::ControllerMode::kJointImpedance,
                std::vector<double>(7,limits->joint_speed));
            watchdog=std::make_unique<Watchdog>([&robot]{robot.stop();});
        }
        long long last_seq=-1,last_sent=0,last_update=0,last_output=0;
        long long last_state_received=now_ns();
        Vector7 target=initial_target;
        InputRamp ramp;
        std::deque<Json> history;
        bool requested_stop=false;
        try {
            while(!interrupted) {
                state=active ? active->readOnce().first : robot.readOnce();
                const auto received=now_ns();
                last_state_received=received;
                if(control) {
                    watchdog->state_ns=received;
                    require(!watchdog->tripped,"Watchdog latched; explicit restart required");
                    limits->state(state,initial);
                    require((target-Eigen::Map<const Vector7>(state.q.data())).cwiseAbs().maxCoeff()<=limits->tracking,
                            "Joint target tracking error");
                }
                char buffer[8192];
                std::optional<Command> command;
                for(int count=0; count<64; ++count) {
                    const auto size=recv(fd,buffer,sizeof(buffer),MSG_DONTWAIT);
                    if(size<0 && (errno==EAGAIN || errno==EWOULDBLOCK)) break;
                    require(size>0 && size<static_cast<ssize_t>(sizeof(buffer)),"IPC closed/oversized packet");
                    const auto incoming=Json::parse(buffer,buffer+size);
                    if(incoming.value("stop",false)) {requested_stop=true;break;}
                    command=parse_command(incoming,last_seq,now_ns());
                    require(command->sent>last_sent,"Non-increasing command timestamp");
                    last_seq=command->sequence; last_sent=command->sent;
                    require(count<63,"Command flood");
                }
                if(requested_stop) break;
                if(command && control) {
                    require(received-last_update>=20000000,"Command burst rejected");
                    const auto& c=*command;
                    require(!limits->translation_only || c.action.tail<3>().isZero(0.),
                            "Rotation input disabled during translation-only commissioning");
                    watchdog->command_ns=c.sent;
                    const double dt=last_update==0 ? .05 : std::min(.05,(received-last_update)/1e9);
                    const Vector6 requested=ramp.update(c.action,c.enabled,dt,*limits);
                    std::array<double,7> reference_array{};
                    Eigen::Map<Vector7>(reference_array.data())=target;
                    const auto values=model.zeroJacobian(franka::Frame::kEndEffector,reference_array,state.F_T_EE,state.EE_T_K);
                    Matrix67 jac=Eigen::Map<const Matrix67>(values.data());
                    const auto reference_pose=transform(model.pose(franka::Frame::kEndEffector,reference_array,state.F_T_EE,state.EE_T_K));
                    const Eigen::Vector3d offset=reference_pose.block<3,3>(0,0)*limits->ee_tcp.block<3,1>(0,3);
                    for(int i=0;i<7;++i) jac.block<3,1>(0,i)+=jac.block<3,1>(3,i).cross(offset);
                    Vector7 delta=jac.transpose()*(jac*jac.transpose()+.0001*Eigen::Matrix<double,6,6>::Identity()).ldlt().solve(requested);
                    require(delta.allFinite(),"IK failed");
                    delta=bound_joint_delta(delta,dt,*limits);
                    const Vector7 candidate=next_joint_target(target,delta);
                    std::array<double,7> candidate_array{};
                    Eigen::Map<Vector7>(candidate_array.data())=candidate;
                    const auto candidate_pose=transform(model.pose(franka::Frame::kEndEffector,candidate_array,state.F_T_EE,state.EE_T_K));
                    const bool workspace_limited=!limits->reference_step_allowed(
                        reference_pose*limits->ee_tcp,candidate_pose*limits->ee_tcp,initial);
                    if(workspace_limited) {
                        delta.setZero();
                        ramp.velocity.setZero();
                    }
                    target=next_joint_target(target,delta);
                    require((target-Eigen::Map<const Vector7>(state.q.data())).cwiseAbs().maxCoeff()<=limits->tracking,
                            "Joint target tracking error before write");
                    require((target.array()>=limits->qlow.array()).all() && (target.array()<=limits->qhigh.array()).all(),"IK joint limit");
                    std::array<double,7> target_array{}; Eigen::Map<Vector7>(target_array.data())=target;
                    limits->pose(transform(model.pose(franka::Frame::kEndEffector,target_array,state.F_T_EE,state.EE_T_K))*limits->ee_tcp,initial);
                    active->writeOnce(franka::JointPositions(target_array));
                    last_update=now_ns();
                    const Vector6 effective=jac*delta;
                    std::array<double,6> applied{};
                    for(int i=0;i<6;++i) applied[i]=effective[i]/(.05*(i<3?limits->linear:limits->angular));
                    send_json(fd,{{"type","ack"},{"accepted_sequence",c.sequence},{"sent_monotonic_ns",c.sent},
                        {"accepted_monotonic_ns",last_update},{"q_target",target_array},{"effective_action",applied},
                        {"integration_dt_s",dt},{"target_generator","integrated_reference_v2"},
                        {"workspace_limited",workspace_limited}});
                }
                if(received-last_output>=10000000) {
                    auto packet=state_json(state,model,received);
                    if(control) {
                        history.push_back(packet);
                        if(history.size()>300) history.pop_front();
                    }
                    send_json(fd,packet); last_output=received;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        } catch(...) {
            if(active) {try {robot.stop();} catch(const std::exception& e) {std::cerr<<"stop failed: "<<e.what()<<'\n';}}
            // Preserve the actual triggering sample even if it falls between
            // published state packets. Stop first; diagnostics never delay it.
            try {
                for(auto& sample:history) {sample["type"]="pre_fault_state";std::cerr<<sample.dump()<<'\n';}
                auto fault=state_json(state,model,last_state_received);
                fault["type"]="fault_state";
                fault["logged_monotonic_ns"]=now_ns();
                fault["last_received_command_sequence"]=last_seq;
                fault["watchdog_tripped"]=watchdog ? watchdog->tripped.load() : false;
                std::cerr<<fault.dump()<<'\n';
            } catch(...) {}
            watchdog.reset(); active.reset(); throw;
        }
        if(active) robot.stop();
        watchdog.reset(); active.reset();
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
