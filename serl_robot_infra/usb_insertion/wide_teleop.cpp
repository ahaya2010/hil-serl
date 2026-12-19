// Online C2 quintic teleoperation. IK/planning/JSON run outside the 1 kHz loop.
#define main legacy_bridge_main
#include "native_bridge.cpp"
#undef main
#include "quintic.hpp"
#include "realtime_diagnostics.hpp"
#include "gripper_control.hpp"
#include "motion_trace.hpp"
#include <franka/exception.h>
#include <franka/joint_velocity_limits.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <pthread.h>
#include <sched.h>

namespace wide_teleop {
constexpr const char* planner_revision="critical_velocity_quintic_envelope_v3";
using teleop::Quintic;
using teleop::Reference;
using JointArray=std::array<double,7>;
void rt_require(bool condition,const char* message) {
    if(!condition) throw std::runtime_error(message);
}
JointArray joints(const Vector7& q) {
    JointArray out{};Eigen::Map<Vector7>(out.data())=q;return out;
}
struct ControllerSettings {
    std::string name;
    franka::ControllerMode mode;
    std::optional<JointArray> joint_stiffness;
    std::optional<std::array<double,6>> cartesian_stiffness;
    explicit ControllerSettings(const Json& config)
        : name(config.value("controller",std::string("joint-impedance"))) {
        require(name=="joint-impedance" || name=="cartesian-impedance","Unknown internal controller");
        mode=name=="joint-impedance" ? franka::ControllerMode::kJointImpedance :
                                      franka::ControllerMode::kCartesianImpedance;
        if(config.contains("joint_stiffness")) {
            require(name=="joint-impedance","Joint stiffness requires joint-impedance");
            const auto values=vector<7>(config.at("joint_stiffness"));
            require((values.array()>=0.).all() && (values.array()<=14250.).all(),
                    "Joint stiffness must be in [0,14250] Nm/rad");
            joint_stiffness=joints(values);
        }
        if(config.contains("cartesian_stiffness")) {
            require(name=="cartesian-impedance","Cartesian stiffness requires cartesian-impedance");
            const auto values=vector<6>(config.at("cartesian_stiffness"));
            for(int i=0;i<6;++i)
                require(values[i]>=(i<3 ? 10. : 1.) && values[i]<=(i<3 ? 3000. : 300.),
                        "Cartesian stiffness outside SDK limits");
            std::array<double,6> output{};Eigen::Map<Vector6>(output.data())=values;
            cartesian_stiffness=output;
        }
    }
    template<class Robot> void apply(Robot& robot) const {
        if(joint_stiffness) robot.setJointImpedance(*joint_stiffness);
        if(cartesian_stiffness) robot.setCartesianImpedance(*cartesian_stiffness);
    }
    Json audit() const {
        return {{"controller",name},{"motion_generator","joint_positions"},
            {"joint_stiffness_Nm_rad",joint_stiffness ? Json(*joint_stiffness) : Json(nullptr)},
            {"cartesian_stiffness_K_frame",cartesian_stiffness ? Json(*cartesian_stiffness) : Json(nullptr)},
            {"stiffness_source",joint_stiffness || cartesian_stiffness ? "explicit_launch_parameters" :
                                                                    "preserved_robot_setting_not_read_back"}};
    }
};
void set_scheduling(pthread_t thread,int policy,int priority) {
    sched_param parameter{};parameter.sched_priority=priority;
    require(pthread_setschedparam(thread,policy,&parameter)==0,"Cannot configure thread scheduling");
    int actual=-1;sched_param checked{};
    require(pthread_getschedparam(thread,&actual,&checked)==0 &&
            actual==policy && checked.sched_priority==priority,"Thread scheduling verification failed");
}
int requested_control_cpu() {
    const char* setting=std::getenv("FR3_CONTROL_CPU");
    if(!setting || !*setting) return -1;
    size_t end=0;const std::string value(setting);
    const int cpu=std::stoi(value,&end);
    require(end==value.size() && cpu>=0 && cpu<CPU_SETSIZE,"Invalid FR3_CONTROL_CPU");
    cpu_set_t allowed;CPU_ZERO(&allowed);
    require(pthread_getaffinity_np(pthread_self(),sizeof(allowed),&allowed)==0 &&
            CPU_ISSET(cpu,&allowed),"FR3_CONTROL_CPU is outside the allowed CPU set");
    return cpu;
}
void pin_control_thread(int cpu) {
    if(cpu<0) return;
    cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(cpu,&mask);
    require(pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask)==0,
            "Cannot pin control thread to FR3_CONTROL_CPU");
}
Json scheduling_info(const char* name) {
    int policy=-1;sched_param parameter{};
    require(pthread_getschedparam(pthread_self(),&policy,&parameter)==0,"Cannot read thread scheduling");
    cpu_set_t mask;CPU_ZERO(&mask);
    require(pthread_getaffinity_np(pthread_self(),sizeof(mask),&mask)==0,"Cannot read thread affinity");
    std::vector<int> cpus;
    for(int cpu=0;cpu<CPU_SETSIZE;++cpu) if(CPU_ISSET(cpu,&mask)) cpus.push_back(cpu);
    return {{"type","thread_scheduling"},{"role",name},{"tid",syscall(SYS_gettid)},
        {"policy",policy},{"priority",parameter.sched_priority},{"allowed_cpus",cpus}};
}
struct Plan {
    Quintic curve;
    uint64_t start_ms{};
    long long sequence=-1,sent{};
    bool limited=false;
    Quintic brake{};
    bool has_brake=false;
    double smoothing_duration=.4;
    double duration() const {return curve.duration+(has_brake ? brake.duration : 0.);}
    Reference at(uint64_t stamp) const {
        const double t=stamp>start_ms ? (stamp-start_ms)*.001 : 0.;
        return has_brake && t>curve.duration ? brake.at(t-curve.duration) : curve.at(t);
    }
};
// The supervisor has a bounded search budget. Exhaustion is recoverable
// because every installed Plan already contains a checked path to rest.
// max_checks also permits deterministic deadline injection without sleeping.
struct PlanningBudget {
    long long deadline_ns=std::numeric_limits<long long>::max();
    size_t max_checks=std::numeric_limits<size_t>::max(),checks=0;
    bool exhausted=false;
    bool available() {
        if(exhausted || now_ns()>=deadline_ns || checks>=max_checks) {
            exhausted=true;return false;
        }
        ++checks;return true;
    }
};
// Use the exact position-dependent envelope parsed by the pinned SDK from the
// connected robot's URDF. Static joint speed/position limits alone are insufficient.
struct JointVelocityEnvelope {
    franka::JointVelocityLimitsConfig sdk;
    static constexpr double position_margin=.0005,velocity_margin=.001;
    explicit JointVelocityEnvelope(const std::string& description):sdk(description) {
        for(const auto& p:sdk.getJointParams())
            require(std::isfinite(p.max_velocity) && p.max_velocity>0 &&
                    std::isfinite(p.velocity_offset) && p.velocity_offset>=0 &&
                    std::isfinite(p.deceleration_limit) && p.deceleration_limit>0 &&
                    std::isfinite(p.lower_position_limit) && std::isfinite(p.upper_position_limit) &&
                    p.lower_position_limit<p.upper_position_limit,"Invalid URDF joint velocity envelope");
    }
    bool bounded(const Quintic& curve,PlanningBudget* budget=nullptr,int depth=8) const {
        if(budget && !budget->available()) return false;
        if(!curve.b.allFinite()) return false;
        // Velocity bounds are monotone in position. Control polygons bound
        // both q and dq on the WHOLE interval, not only at sample instants.
        const auto low=sdk.getLowerJointVelocityLimits(joints(
            curve.b.rowwise().minCoeff().array()-position_margin));
        const auto high=sdk.getUpperJointVelocityLimits(joints(
            curve.b.rowwise().maxCoeff().array()+position_margin));
        const auto v=curve.velocities();
        if((v.rowwise().minCoeff().array()>=Eigen::Map<const Vector7>(low.data()).array()+velocity_margin-1e-10).all() &&
           (v.rowwise().maxCoeff().array()<=Eigen::Map<const Vector7>(high.data()).array()-velocity_margin+1e-10).all())
            return true;
        if(depth==0) return false;
        Quintic left,right;left.duration=right.duration=curve.duration*.5;
        auto work=curve.b;
        left.b.col(0)=work.col(0);right.b.col(5)=work.col(5);
        for(int n=5;n>0;--n) {
            for(int i=0;i<n;++i) work.col(i)=.5*(work.col(i)+work.col(i+1));
            left.b.col(6-n)=work.col(0);right.b.col(n-1)=work.col(n-1);
        }
        return bounded(left,budget,depth-1) && bounded(right,budget,depth-1);
    }
    Json audit() const {
        Json parameters=Json::array();
        for(const auto& p:sdk.getJointParams())
            parameters.push_back({{"max_velocity",p.max_velocity},{"velocity_offset",p.velocity_offset},
                {"deceleration_limit",p.deceleration_limit},{"lower_position_limit",p.lower_position_limit},
                {"upper_position_limit",p.upper_position_limit}});
        return {{"source","connected_robot_URDF_via_libfranka_JointVelocityLimitsConfig"},
            {"position_margin_rad",position_margin},{"velocity_margin_rad_s",velocity_margin},
            {"validation","continuous_Bezier_convex_hull_subdivision"},
            {"joints",parameters}};
    }
};
struct Feedback {
    franka::RobotState state;
    Reference reference;
    long long received{},sequence=-1;
    bool settled=false;
};
struct Channels {
    teleop::Queue<Plan,4> plans;
    teleop::Queue<Feedback,128> feedback;
    std::atomic<bool> stop{false},done{false};
    std::atomic<long long> state_ns{now_ns()};
    teleop::PublishedFailure callback_failure,control_failure;
    teleop::CycleTrace<512> cycles;
    teleop::CycleStatistics cycle_statistics;
    franka::RobotState last_callback_state{};
    Reference last_callback_reference{};
};

struct SmoothStop {
    bool requested=false;
    long long began_ns=0;
    void request(Channels& channels,long long now) {
        if(!requested) began_ns=now;
        requested=true;
        // Every pending/active plan already ends at rest. Do not interrupt
        // its polynomial when a camera/writer/client asks to shut down.
        channels.stop=true;
    }
    void supervise(std::atomic<long long>& command_ns,long long now) const {
        if(!requested) return;
        require(now-began_ns<4000000000LL,"Smooth shutdown did not settle within 4 seconds");
        // Only this bounded, terminal braking phase replaces client heartbeats.
        // Feedback, force, tracking and callback timing checks remain active.
        command_ns=now;
    }
};

struct CycleMeasurement {
    teleop::CycleTiming& cycle;
    teleop::CycleStatistics& statistics;
    ~CycleMeasurement() {
        cycle.callback_duration_ns=now_ns()-cycle.host_ns;
        statistics.observe(cycle);
    }
};

void check_realtime_failure(const Channels& channels) {
    // Must run before the stale-feedback check, including after a queue drain.
    for(const auto& fault:{channels.callback_failure.get(),channels.control_failure.get()})
        if(fault.error) std::rethrow_exception(fault.error);
}

Json cycle_json(const teleop::CycleTiming& cycle) {
    return {{"type","realtime_cycle"},{"host_monotonic_ns",cycle.host_ns},
        {"robot_time_ms",cycle.robot_ms},{"robot_period_ms",cycle.robot_period_ms},
        {"host_interval_ms",cycle.host_interval_ns/1e6},
        {"callback_duration_us",cycle.callback_duration_ns/1e3},
        {"active_sequence",cycle.active_sequence},
        {"control_command_success_rate",cycle.command_success_rate},{"cpu",cycle.cpu}};
}

struct Kinematics {
    Eigen::Matrix4d tcp;
    Matrix67 jac;
};
Kinematics kinematics(const franka::Model& model,const franka::RobotState& state,
                      const Vector7& q,const Limits& limits) {
    const auto a=joints(q);
    const auto ee=transform(model.pose(franka::Frame::kEndEffector,a,state.F_T_EE,state.EE_T_K));
    const auto raw=model.zeroJacobian(franka::Frame::kEndEffector,a,state.F_T_EE,state.EE_T_K);
    Matrix67 jac=Eigen::Map<const Matrix67>(raw.data());
    const Eigen::Vector3d offset=ee.block<3,3>(0,0)*limits.ee_tcp.block<3,1>(0,3);
    for(int i=0;i<7;++i) jac.block<3,1>(0,i)+=jac.block<3,1>(3,i).cross(offset);
    return {ee*limits.ee_tcp,jac};
}
std::array<double,6> effective_action(const franka::Model& model,const Feedback& feedback,
                                    const Limits& limits) {
    const auto k=kinematics(model,feedback.state,feedback.reference.q,limits);
    const Vector6 velocity=k.jac*feedback.reference.v;
    std::array<double,6> result{};
    for(int i=0;i<6;++i) result[i]=velocity[i]/(i<3 ? limits.linear : limits.angular);
    return result;
}

// The convex hull bound covers every instant of q/dq/ddq/jerk. Cartesian
// checks use a dense grid plus an interior margin; they are not collision IK.
bool feasible(const Quintic& curve,const franka::Model& model,const franka::RobotState& state,
              const Limits& limits,const Eigen::Matrix4d& initial,
              const JointVelocityEnvelope& envelope,PlanningBudget* budget=nullptr) {
    if(budget && !budget->available()) return false;
    if(!curve.bounded(limits.qlow,limits.qhigh,limits.joint_speed,
            limits.audit.at("joint_acceleration_rad_s2"),
            limits.audit.at("joint_jerk_rad_s3")) || !envelope.bounded(curve,budget)) return false;
    const int count=static_cast<int>(std::ceil(curve.duration/.005));
    Vector6 previous=Vector6::Zero();
    const auto begin=kinematics(model,state,curve.at(0.).q,limits).tcp;
    const auto pose_inside=[&](const Eigen::Matrix4d& tcp) {
        // Reserve at least 2 mm, increased by one sampling interval of travel.
        const double margin=.002+limits.linear*.005;
        const auto start=begin.block<3,1>(0,3),p=tcp.block<3,1>(0,3);
        for(int i=0;i<3;++i)
            if(p[i]<limits.low[i] || p[i]>limits.high[i] ||
               p[i]<std::min(limits.low[i]+margin,start[i])-1e-9 ||
               p[i]>std::max(limits.high[i]-margin,start[i])+1e-9) return false;
        const double angle=Eigen::AngleAxisd(initial.block<3,3>(0,0).transpose()*
                                             tcp.block<3,3>(0,0)).angle();
        return angle<=limits.angle && (limits.angle>=M_PI-1e-9 ||
            angle<=std::max(limits.angle-.01,Eigen::AngleAxisd(initial.block<3,3>(0,0).transpose()*
                                             begin.block<3,3>(0,0)).angle())+1e-9);
    };
    for(int n=0;n<=count;++n) {
        if(budget && !budget->available()) return false;
        const auto ref=curve.at(curve.duration*n/count);
        const auto k=kinematics(model,state,ref.q,limits);
        const Vector6 velocity=k.jac*ref.v;
        if(!pose_inside(k.tcp) || velocity.head<3>().norm()>limits.linear+1e-7 ||
           velocity.tail<3>().norm()>limits.angular+1e-7) return false;
        if(n) {
            const Vector6 a=(velocity-previous)/(curve.duration/count);
            if(a.head<3>().norm()>limits.linear_acceleration+1e-7 ||
               a.tail<3>().norm()>limits.angular_acceleration+1e-7) return false;
        }
        previous=velocity;
    }
    return true;
}

std::optional<Quintic> fit(const Reference& from,const Vector7& velocity,const Limits& limits,
                          PlanningBudget* budget=nullptr) {
    double duration=limits.audit.at("smoothing_seconds");
    for(int i=0;i<12 && duration<=2.;++i,duration*=1.2) {
        if(budget && !budget->available()) return std::nullopt;
        auto p=Quintic::transition(from,velocity,duration);
        if(p.derivatives_bounded(limits.joint_speed,
                limits.audit.at("joint_acceleration_rad_s2"),
                limits.audit.at("joint_jerk_rad_s3")))
            return p;
    }
    return std::nullopt;
}

std::optional<Plan> prepare(const Command& command,const Plan& previous,uint64_t start_ms,
             const franka::Model& model,const franka::RobotState& state,
             const Limits& limits,const Eigen::Matrix4d& initial,
             const JointVelocityEnvelope& envelope,PlanningBudget* budget=nullptr) {
    if(budget && !budget->available()) return std::nullopt;
    const auto from=previous.at(start_ms);
    const auto k=kinematics(model,state,from.q,limits);
    Vector6 velocity=command.action;
    for(int offset:{0,3})
        velocity.segment<3>(offset)*=(offset ? limits.angular : limits.linear)/
            std::max(1.,velocity.segment<3>(offset).norm());
    Vector7 desired=k.jac.transpose()*(k.jac*k.jac.transpose()+
        .0001*Eigen::Matrix<double,6,6>::Identity()).ldlt().solve(velocity);
    require(desired.allFinite(),"IK velocity failed");
    desired*=std::min(1.,limits.joint_speed/std::max(1e-12,desired.cwiseAbs().maxCoeff()));
    // Only execute the first 100 ms of the smoothing curve before braking.
    // At 20 Hz this gives the next input time to replace the plan. Both the
    // prefix and its entire C2 braking tail are checked and sent to the RT
    // thread together, so rejecting the next input cannot exhaust a horizon.
    const bool zero=command.action.isZero(0.);
    for(double scale:{1.,.5,.25,.125,0.}) {
        if(budget && !budget->available()) return std::nullopt;
        const auto fitted=fit(from,desired*scale,limits,budget);
        if(!fitted) continue;
        for(double stretch:{1.,1.5,2.,3.}) {
            if(budget && !budget->available()) return std::nullopt;
            const double horizon=fitted->duration*stretch;
            if(horizon>2.) continue;
            const auto curve=zero ? Quintic::transition(from,Vector7::Zero(),horizon) :
                Quintic::velocity_response(from,desired*scale,horizon,std::min(.1,horizon));
            if(!feasible(curve,model,state,limits,initial,envelope,budget)) continue;
            Plan result{curve,start_ms,command.sequence,command.sent,scale<1. || stretch>1.};
            result.smoothing_duration=horizon;
            if(!zero) {
                const auto braking=fit(curve.at(curve.duration),Vector7::Zero(),limits,budget);
                if(!braking || !feasible(*braking,model,state,limits,initial,envelope,budget)) continue;
                result.brake=*braking;result.has_brake=true;
            }
            return result;
        }
        if(zero) break; // All scales would request the same zero velocity.
    }
    return std::nullopt;
}

// A complete result can still be stale after OS descheduling. Never queue it.
// Returning false leaves the already validated active plan and tail unchanged.
bool install_plan(const std::optional<Plan>& next,long long feedback_received,
                  long long now,Channels& channels,Plan& planned) {
    if(!next || now-feedback_received>=20000000) return false;
    require(channels.plans.push(*next),"Quintic plan queue full");
    planned=*next;return true;
}

Json acknowledgement(const Command& command,const Feedback& latest,const Plan& planned,
                     const franka::Model& model,const Limits& limits,
                     bool applied,const char* status) {
    return {{"type","ack"},{"accepted_sequence",command.sequence},
        {"sent_monotonic_ns",command.sent},{"accepted_monotonic_ns",now_ns()},
        {"q_target",joints(latest.reference.q)},{"effective_action",effective_action(model,latest,limits)},
        {"target_generator","online_c2_quintic_1khz"},{"quintic_duration_s",planned.smoothing_duration},
        {"stop_horizon_s",planned.duration()},{"trajectory_sequence",latest.sequence},
        {"command_applied",applied},{"planner_status",status},
        {"workspace_limited",!applied || planned.limited},{"motion_settled",latest.settled}};
}

void report_error(int fd,const std::exception_ptr& error,long long sequence) noexcept {
    try {
        std::string message="Unknown native control error";
        try {std::rethrow_exception(error);}
        catch(const std::exception& e) {message=e.what();}
        catch(...) {}
        const Json packet={{"type","error"},{"error",message},{"sequence",sequence},
            {"host_monotonic_ns",now_ns()}};
        // Send before blocking stop/diagnostic cleanup so a planner failure
        // cannot be disguised as the client's 40 ms acknowledgement timeout.
        try {send_json(fd,packet);}catch(...) {}
        std::cerr<<packet.dump()<<std::endl;
    }catch(...) {}
}

void fast_check(const franka::RobotState& state,const Reference& reference,
                const Limits& limits,const Eigen::Matrix4d& initial) {
    const Vector7 q=Eigen::Map<const Vector7>(state.q.data());
    const Vector6 wrench=Eigen::Map<const Vector6>(state.K_F_ext_hat_K.data());
    rt_require(!state.current_errors && q.allFinite() && wrench.allFinite(),"Invalid/error robot state");
    rt_require((q.array()>=limits.qlow.array()).all() && (q.array()<=limits.qhigh.array()).all(),
            "Measured joint limit");
    Eigen::Index joint;
    const double error=(reference.q-q).cwiseAbs().maxCoeff(&joint);
    if(error>limits.tracking) {
        const Vector7 desired=Eigen::Map<const Vector7>(state.q_d.data());
        throw std::runtime_error("Joint target tracking error: joint="+std::to_string(joint+1)+
            ", target_minus_measured_rad="+std::to_string(reference.q[joint]-q[joint])+
            ", target_minus_internal_desired_rad="+std::to_string(reference.q[joint]-desired[joint])+
            ", internal_desired_minus_measured_rad="+std::to_string(desired[joint]-q[joint])+
            ", limit_rad="+std::to_string(limits.tracking));
    }
    const double force=wrench.head<3>().norm(),torque=wrench.tail<3>().norm();
    if(force>limits.force || torque>limits.torque)
        throw std::runtime_error("Estimated K-frame wrench exceeds software norm limit: force="+
            std::to_string(force)+" N (limit "+std::to_string(limits.force)+"), torque="+
            std::to_string(torque)+" Nm (limit "+std::to_string(limits.torque)+")");
    // No JSON/payload parsing/model calls in the callback.
    const auto tcp=transform(state.O_T_EE)*limits.ee_tcp;
    const auto p=tcp.block<3,1>(0,3);
    rt_require(tcp.allFinite() && (p.array()>=limits.low.array()).all() &&
            (p.array()<=limits.high.array()).all(),"Measured TCP outside workspace");
    rt_require(Eigen::AngleAxisd(initial.block<3,3>(0,0).transpose()*tcp.block<3,3>(0,0)).angle()
            <=limits.angle,"Measured orientation limit");
}

// Post-run analysis only. Model construction from saved URDF opens no robot
// connection. Use the same SDK FK/Jacobian and TCP offset as the controller.
int offline_kinematics(const char* metadata_path,const char* input_path,const char* output_path) {
    std::ifstream metadata_file(metadata_path),input(input_path);
    require(bool(metadata_file) && bool(input),"Cannot read offline kinematics inputs");
    Json metadata;metadata_file>>metadata;
    franka::Model model(metadata.at("model_description").get<std::string>());
    const auto flange=metadata.at("F_T_EE").get<std::array<double,16>>();
    const auto stiffness=metadata.at("EE_T_K").get<std::array<double,16>>();
    const auto tcp_offset=transform(metadata.at("EE_T_TCP").get<std::array<double,16>>());
    std::ofstream output(output_path);require(bool(output),"Cannot write offline kinematics");
    std::string line;
    while(std::getline(input,line)) {
        const auto row=Json::parse(line);Json result;
        for(const auto& keys:std::array<std::array<const char*,3>,3>{{
                {{"q_target","dq_target","target"}},{{"q_d","dq_d","internal"}},{{"q","dq","measured"}}}}) {
            const auto q=joints(vector<7>(row.at(keys[0])));
            const auto dq=vector<7>(row.at(keys[1]));
            const auto ee=transform(model.pose(franka::Frame::kEndEffector,q,flange,stiffness));
            const auto raw=model.zeroJacobian(franka::Frame::kEndEffector,q,flange,stiffness);
            Matrix67 jac=Eigen::Map<const Matrix67>(raw.data());
            const Eigen::Vector3d offset=ee.block<3,3>(0,0)*tcp_offset.block<3,1>(0,3);
            for(int j=0;j<7;++j) jac.block<3,1>(0,j)+=jac.block<3,1>(3,j).cross(offset);
            const Eigen::Matrix4d tcp=ee*tcp_offset;
            std::array<double,16> pose{};Eigen::Map<Eigen::Matrix4d>(pose.data())=tcp;
            std::array<double,6> twist{};Eigen::Map<Vector6>(twist.data())=jac*dq;
            result[std::string("tcp_")+keys[2]]=pose;
            result[std::string("twist_")+keys[2]]=twist;
        }
        output<<result.dump()<<'\n';require(bool(output),"Offline kinematics output failed");
    }
    return 0;
}

int run(int fd,const Json& config) {
    Limits limits(config);require(limits.smooth_wide,"Need wide-teleop-v2 limits");
    const ControllerSettings controller(config);
    const int control_cpu=requested_control_cpu();
    std::ifstream kernel("/sys/kernel/realtime");std::string rt;kernel>>rt;
    require(rt=="1","Quintic 1 kHz teleoperation requires PREEMPT_RT");
    const char* host=std::getenv("FR3_ROBOT_HOST");require(host && *host,"Set FR3_ROBOT_HOST");
    franka::Robot robot(host,franka::RealtimeConfig::kEnforce);
    // libfranka 0.20.5 raises the CONSTRUCTING thread to FIFO/99. This
    // thread does IK, JSON and logging; never let it or its children inherit
    // that policy accidentally. Only the servo loop runs at FIFO/99.
    set_scheduling(pthread_self(),SCHED_OTHER,0);
    pthread_setname_np(pthread_self(),"fr3-supervisor");
    std::cerr<<scheduling_info("supervisor").dump()<<'\n';
    auto model=robot.loadModel();
    auto state=robot.readOnce();
    const auto initial=transform(state.O_T_EE)*limits.ee_tcp;
    limits.initialize_workspace(initial);
    const auto description=robot.getRobotModel();
    limits.deployment_model(robot.serverVersion(),description);
    const JointVelocityEnvelope envelope(description);
    limits.state(state,initial);
    require(state.robot_mode==franka::RobotMode::kIdle &&
            Eigen::Map<const Vector7>(state.dq.data()).cwiseAbs().maxCoeff()<.01 &&
            Eigen::Map<const Vector7>(state.dq_d.data()).cwiseAbs().maxCoeff()<.001,
            "Need stationary Idle robot before quintic control");
    const Reference start{holding_reference(state),Vector7::Zero(),Vector7::Zero()};
    Plan planned{Quintic::transition(start,Vector7::Zero(),.4),state.time.toMSec(),-1,0,false};
    require(envelope.bounded(planned.curve),
            "Startup joint reference outside SDK velocity envelope margin; move away from joint limit before starting");
    auto channels=std::make_unique<Channels>();
    auto trace=std::make_unique<teleop::MotionTrace>(config.value("motion_trace_path",std::string()),
        Json{{"planner_revision",planner_revision},{"model_description",description},
            {"F_T_EE",state.F_T_EE},{"EE_T_K",state.EE_T_K},{"EE_T_TCP",config.at("EE_T_TCP")},
            {"controller_settings",controller.audit()}});
    controller.apply(robot);
    const Json session={{"type","control_session"},{"origin_source","native_startup_O_T_EE_times_EE_T_TCP"},
        {"captured_monotonic_ns",now_ns()},{"resolved_limits",limits.audit},
        {"control","synchronous_joint_position_1khz"},{"trajectory","online_c2_quintic"},
        {"motion_trace_nominal_hz",config.contains("motion_trace_path") ? 1000 : 0},
        {"controller_settings",controller.audit()},{"joint_velocity_envelope",envelope.audit()},
        {"command_lookahead_ms",25},{"planner_revision",planner_revision},
        {"planning_budget_ms",12},{"motion_prefix_ms",100},{"fallback","validated_brake_then_hold"},
        {"smooth_shutdown",true},{"shutdown_timeout_ms",4000},
        {"host_callback_deadline_enforced",false},{"robot_feedback_period_deadline_enforced",false},
        {"robot_feedback_period_limit_ms",nullptr},
        {"control_cpu_requested",control_cpu<0 ? Json(nullptr) : Json(control_cpu)}};
    send_json(fd,session);std::cerr<<session.dump()<<std::endl;
    std::cerr<<configure_collision(robot,limits).dump()<<std::endl;
    require(mlockall(MCL_CURRENT|MCL_FUTURE)==0,"Cannot lock process memory for realtime control");
    Watchdog watchdog([&]{channels->stop=true;robot.stop();});
    // Above normal planning work, below the servo. No heavy computation runs
    // here; the watchdog sleeps between checks and remains independent of IK.
    set_scheduling(watchdog.thread.native_handle(),SCHED_FIFO,80);
    pthread_setname_np(watchdog.thread.native_handle(),"fr3-watchdog");
    std::cerr<<Json({{"type","thread_scheduling"},{"role","watchdog"},
        {"policy",SCHED_FIFO},{"priority",80},{"verified",true}}).dump()<<'\n';
    std::thread realtime([&] {
        try {
            pin_control_thread(control_cpu);
            set_scheduling(pthread_self(),SCHED_FIFO,99);
            pthread_setname_np(pthread_self(),"fr3-control");
            std::cerr<<scheduling_info("control").dump()<<'\n';
            Plan active=planned,pending;
            bool has_pending=false;
            long long last_host=0,last_feedback=0,reported_sequence=-2;
            robot.control([&](const franka::RobotState& s,franka::Duration period) {
                return teleop::capture_callback_failure(channels->callback_failure,now_ns,[&] {
                    const auto now=now_ns();
                    auto& cycle=channels->cycles.append({now,last_host ? now-last_host : 0,0,
                        active.sequence,s.time.toMSec(),period.toMSec(),s.control_command_success_rate});
                    cycle.cpu=sched_getcpu();
                    CycleMeasurement measurement{cycle,channels->cycle_statistics};
                    channels->last_callback_state=s;
                    channels->state_ns=now;
                    // Host intervals and robot feedback periods are diagnostic only.
                    // libfranka/robot communication errors still propagate normally.
                    last_host=now;watchdog.state_ns=now;
                    rt_require(!interrupted && !watchdog.tripped,"Interrupted/watchdog stop");
                    if(!has_pending) has_pending=channels->plans.pop(pending);
                    if(has_pending && s.time.toMSec()>=pending.start_ms) {
                        rt_require(s.time.toMSec()-pending.start_ms<=2,"Quintic plan arrived late");
                        const auto old=active.at(pending.start_ms),next=pending.at(pending.start_ms);
                        rt_require((old.q-next.q).norm()<1e-9 && (old.v-next.v).norm()<1e-9 &&
                                (old.a-next.a).norm()<1e-8,"Quintic C2 splice mismatch");
                        active=pending;has_pending=false;
                    }
                    cycle.active_sequence=active.sequence;
                    const auto reference=active.at(s.time.toMSec());
                    channels->last_callback_reference=reference;
                    const bool at_end=s.time.toMSec()>=active.start_ms+active.duration()*1000.;
                    const bool hold_curve=active.curve.velocities().cwiseAbs().maxCoeff()<1e-8 &&
                        (!active.has_brake || active.brake.velocities().cwiseAbs().maxCoeff()<1e-8);
                    const bool settled=!has_pending && (at_end || hold_curve) &&
                        reference.v.cwiseAbs().maxCoeff()<1e-5 &&
                        reference.a.cwiseAbs().maxCoeff()<1e-4 &&
                        Eigen::Map<const Vector7>(s.dq_d.data()).cwiseAbs().maxCoeff()<.001 &&
                        Eigen::Map<const Vector7>(s.dq.data()).cwiseAbs().maxCoeff()<.01;
                    rt_require(s.time.toMSec()<=active.start_ms+active.duration()*1000.+2. ||
                            reference.v.norm()<1e-8,"Quintic horizon expired while moving");
                    fast_check(s,reference,limits,initial);
                    if(now-last_feedback>=5000000 || active.sequence!=reported_sequence) {
                        rt_require(channels->feedback.push({s,reference,now,active.sequence,settled}),
                                "Realtime feedback queue full");
                        last_feedback=now;reported_sequence=active.sequence;
                    }
                    auto output=franka::JointPositions(joints(reference.q));
                    trace->submit(s,reference,now,active.sequence);
                    if(channels->stop && settled) return franka::MotionFinished(output);
                    return output;
                });
            },controller.mode,true,100.);
        } catch(...) {channels->control_failure.publish(std::current_exception(),now_ns());}
        channels->done=true;
    });
    teleop::Failure supervisor_failure;
    Feedback latest{};bool have_state=false;
    SmoothStop shutdown;
    std::optional<Command> waiting;
    long long last_seq=-1,last_sent=0,last_output=0;
    const auto startup_began=now_ns();
    std::deque<Json> history;
    bool previous_zero=true;
    try {
        while(!channels->done) {
            check_realtime_failure(*channels);
            require(!interrupted && !watchdog.tripped,"Interrupted/watchdog stopped");
            Feedback sample;
            while(channels->feedback.pop(sample)) {latest=sample;have_state=true;}
            if(!have_state) {
                require(now_ns()-startup_began<5000000000LL,"No realtime feedback during startup");
                // No motion input is accepted before the first hold feedback.
                watchdog.state_ns=watchdog.command_ns=now_ns();
                std::this_thread::sleep_for(std::chrono::milliseconds(1));continue;
            }
            // If the supervisor was descheduled after draining, retry before
            // declaring a fresh producer stale based on the older snapshot.
            if(now_ns()-latest.received>=40000000)
                while(channels->feedback.pop(sample)) latest=sample;
            check_realtime_failure(*channels);
            state=latest.state;
            if(now_ns()-latest.received>=40000000)
                throw std::runtime_error("Realtime feedback is stale: feedback_age_ms="+
                    std::to_string((now_ns()-latest.received)/1e6)+", callback_age_ms="+
                    std::to_string((now_ns()-channels->state_ns.load())/1e6));
            limits.state(state,initial);
            if(latest.received-last_output>=10000000) {
                auto data=state_json(state,model,latest.received);
                data["q_target"]=joints(latest.reference.q);
                data["dq_target"]=joints(latest.reference.v);
                data["ddq_target"]=joints(latest.reference.a);
                data["motion_settled"]=latest.settled;
                data["active_sequence"]=latest.sequence;
                send_json(fd,data);last_output=latest.received;
                history.push_back(data);if(history.size()>300) history.pop_front();
            }
            if(waiting && latest.sequence==waiting->sequence) {
                send_json(fd,acknowledgement(*waiting,latest,planned,model,limits,true,
                    waiting->action.isZero(0.) ? "braking" : "tracking"));
                waiting.reset();
            }
            char data[8192];
            const auto size=recv(fd,data,sizeof(data),MSG_DONTWAIT);
            if(size<0) require(errno==EAGAIN || errno==EWOULDBLOCK,"IPC read failed");
            if(size>=0) {
                require(size>0 && size<static_cast<ssize_t>(sizeof(data)),"IPC closed/oversized");
                const auto request=Json::parse(data,data+size);
                if(request.value("stop",false)) {
                    shutdown.request(*channels,now_ns());
                    std::cerr<<Json({{"type","smooth_shutdown"},{"host_monotonic_ns",now_ns()},
                        {"settled_at_request",latest.settled},{"active_sequence",latest.sequence}}).dump()<<'\n';
                } else {
                    require(!waiting && !shutdown.requested,"Command flood or command after stop");
                    const auto command=parse_command(request,last_seq,now_ns());
                    require(command.sent>last_sent,"Non-increasing command timestamp");
                    require(!limits.translation_only || command.action.tail<3>().isZero(0.),
                            "Rotation disabled by deployment");
                    last_seq=command.sequence;last_sent=command.sent;watchdog.command_ns=command.sent;
                    const bool zero=command.action.isZero(0.);
                    if(zero && previous_zero) {
                        // Repeated zero heartbeats must not restart the braking polynomial.
                        send_json(fd,acknowledgement(command,latest,planned,model,limits,true,
                            latest.settled ? "holding" : "braking"));
                    } else {
                        const auto began=now_ns();
                        PlanningBudget budget;
                        budget.deadline_ns=std::min(began+12000000,latest.received+18000000);
                        const auto received=latest.received;
                        const auto next=prepare(command,planned,state.time.toMSec()+25,
                                                model,state,limits,initial,envelope,&budget);
                        check_realtime_failure(*channels);
                        const auto completed=now_ns();
                        const bool applied=install_plan(next,received,completed,*channels,planned);
                        const char* status=applied ? "tracking" :
                            (budget.exhausted || completed-received>=20000000 ?
                                "budget_brake" : "constraint_brake");
                        if(applied) waiting=command;
                        else {
                            // The original input is acknowledged as handled,
                            // but explicitly not installed as a new trajectory.
                            while(channels->feedback.pop(sample)) latest=sample;
                            send_json(fd,acknowledgement(command,latest,planned,model,limits,false,status));
                        }
                        std::cerr<<Json({{"type",applied ? "quintic_plan" : "quintic_fallback"},
                            {"sequence",command.sequence},{"action",request.at("action")},
                            {"start_robot_ms",planned.start_ms},{"duration_s",planned.smoothing_duration},
                            {"stop_horizon_s",planned.duration()},{"planning_ms",(completed-began)/1e6},
                            {"validation_checks",budget.checks},{"planner_status",status},
                            {"limited",planned.limited}}).dump()<<'\n';
                    }
                    previous_zero=zero;
                }
            }
            shutdown.supervise(watchdog.command_ns,now_ns());
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    } catch(...) {
        supervisor_failure={std::current_exception(),now_ns()};
        channels->stop=true;
        report_error(fd,supervisor_failure.error,last_seq);
        try {robot.stop();}catch(...) {}
    }
    if(realtime.joinable()) realtime.join();
    watchdog.done=true;
    trace->finish();
    std::cerr<<trace->audit().dump()<<'\n';
    munlockall();
    const auto& statistics=channels->cycle_statistics;
    std::cerr<<Json({{"type","realtime_summary"},{"cycles",statistics.count},
        {"max_robot_period_ms",statistics.max_robot_period_ms},
        {"robot_periods_over_1ms",statistics.robot_periods_over_1ms},
        {"max_host_interval_ms",statistics.max_host_interval_ns/1e6},
        {"max_callback_duration_us",statistics.max_callback_duration_ns/1e3},
        {"min_command_success_rate",statistics.min_command_success_rate},
        {"first_cpu",statistics.first_cpu},{"last_cpu",statistics.last_cpu},
        {"cpu_migrations",statistics.cpu_migrations}}).dump()<<'\n';
    const auto callback_failure=channels->callback_failure.get();
    const auto control_failure=channels->control_failure.get();
    if(supervisor_failure.error || control_failure.error || callback_failure.error) {
        const auto summary=teleop::failure_summary(supervisor_failure,callback_failure,control_failure);
        const auto error=std::make_exception_ptr(std::runtime_error(summary));
        if(!supervisor_failure.error) report_error(fd,error,last_seq);
        try {robot.stop();}catch(...) {}
        for(const auto& named:std::array<std::pair<const char*,teleop::Failure>,3>{{
                {"supervisor",supervisor_failure},{"callback",callback_failure},
                {"libfranka_control",control_failure}}})
            if(named.second.error) std::cerr<<Json({{"type","control_failure"},{"source",named.first},
                {"detected_monotonic_ns",named.second.detected_ns},
                {"error",teleop::failure_text(named.second.error)}}).dump()<<'\n';
        for(size_t i=0;i<channels->cycles.size();++i)
            std::cerr<<cycle_json(channels->cycles.at(i)).dump()<<'\n';
        if(channels->cycles.size()) {
            auto last=state_json(channels->last_callback_state,model,
                                channels->cycles.at(channels->cycles.size()-1).host_ns);
            last["q_target"]=joints(channels->last_callback_reference.q);
            last["dq_target"]=joints(channels->last_callback_reference.v);
            last["ddq_target"]=joints(channels->last_callback_reference.a);
            last["type"]="last_callback_state";std::cerr<<last.dump()<<'\n';
        }
        // Exceptions raised by libfranka itself may bypass our callback.
        // Preserve the library's final robot errors and filtered commands too.
        if(control_failure.error) try {std::rethrow_exception(control_failure.error);}
        catch(const franka::ControlException& e) {
            for(const auto& row:e.log)
                std::cerr<<Json({{"type","libfranka_control_record"},
                    {"robot_time_ms",row.state.time.toMSec()},
                    {"current_errors",static_cast<std::string>(row.state.current_errors)},
                    {"last_motion_errors",static_cast<std::string>(row.state.last_motion_errors)},
                    {"control_command_success_rate",row.state.control_command_success_rate},
                    {"q",row.state.q},{"q_d",row.state.q_d},{"dq_d",row.state.dq_d},
                    {"command_q",row.command.joint_positions.q}}).dump()<<'\n';
        }catch(...) {}
        for(auto data:history) {data["type"]="pre_fault_state";std::cerr<<data.dump()<<'\n';}
        auto fault=state_json(state,model,latest.received);fault["type"]="fault_state";
        fault["state_source"]="last_supervisor_sample";
        std::cerr<<fault.dump()<<std::endl;
        std::rethrow_exception(error);
    }
    return 0;
}
}  // namespace wide_teleop

#ifndef WIDE_TELEOP_NO_MAIN
int main(int argc,char** argv) {
    std::signal(SIGINT,signal_handler);std::signal(SIGTERM,signal_handler);
    try {
        require(argc>=3,"Use --check-limits FILE or --control FD FILE");
        const std::string mode=argv[1];
        if(mode=="--offline-kinematics") {
            require(argc==5,"Use --offline-kinematics MODEL_JSON INPUT_JSONL OUTPUT_JSONL");
            return wide_teleop::offline_kinematics(argv[2],argv[3],argv[4]);
        }
        require((mode=="--check-limits" && argc==3) ||
                ((mode=="--control" || mode=="--gripper") && argc==4),"Invalid arguments");
        std::ifstream file(argv[mode=="--check-limits" ? 2 : 3]);require(bool(file),"Cannot read limits");
        Json config;file>>config;
        if(mode=="--gripper") {
            const int fd=std::stoi(argv[2]);require(fd>=3,"Invalid IPC fd");
            return run_gripper(fd,config);
        }
        Limits limits(config);require(limits.smooth_wide,"Need wide-teleop-v2");
        const wide_teleop::ControllerSettings controller(config);
        if(mode=="--check-limits") {
            std::cout<<Json({{"valid",true},{"motion_started",false},{"profile","wide-teleop-v2"},
                {"trajectory","online_c2_quintic_1khz"},
                {"planner_revision",wide_teleop::planner_revision},
                {"motion_trace_format","fr3-motion-trace-v1"},
                {"controller_settings",controller.audit()}}).dump()<<'\n';return 0;
        }
        const int fd=std::stoi(argv[2]);require(fd>=3,"Invalid IPC fd");
        return wide_teleop::run(fd,config);
    }catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
#endif
