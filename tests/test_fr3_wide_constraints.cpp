// Offline: native controller dispatch and SDK rate-limited replay of a real failure.
#define WIDE_TELEOP_NO_MAIN
#include "../serl_robot_infra/usb_insertion/wide_teleop.cpp"
#include <franka/lowpass_filter.h>
#include <franka/rate_limiting.h>
#include <cassert>

using namespace wide_teleop;
template<class F> void rejects(F&& operation) {
    bool rejected=false;try {operation();}catch(const std::exception&) {rejected=true;}
    assert(rejected);
}
Json read(const char* path) {
    std::ifstream file(path);require(bool(file),"Missing offline fixture");Json data;file>>data;return data;
}
struct FakeRobot {
    int joint_calls=0,cartesian_calls=0;
    JointArray joint{};
    std::array<double,6> cartesian{};
    void setJointImpedance(const JointArray& value) {++joint_calls;joint=value;}
    void setCartesianImpedance(const std::array<double,6>& value) {++cartesian_calls;cartesian=value;}
};
void controller_test() {
    FakeRobot robot;
    const ControllerSettings defaults(Json::object());
    assert(defaults.mode==franka::ControllerMode::kJointImpedance);
    defaults.apply(robot);
    assert(robot.joint_calls==0 && robot.cartesian_calls==0);
    const ControllerSettings cart(Json{{"controller","cartesian-impedance"},
                                       {"cartesian_stiffness",{1000,1000,1000,100,100,100}}});
    assert(cart.mode==franka::ControllerMode::kCartesianImpedance);
    cart.apply(robot);
    assert(robot.cartesian_calls==1 && robot.joint_calls==0 && robot.cartesian[5]==100);
    const ControllerSettings joint(Json{{"controller","joint-impedance"},
                                       {"joint_stiffness",{600,600,600,600,250,150,50}}});
    joint.apply(robot);
    assert(robot.joint_calls==1 && robot.joint[6]==50);
    for(const Json& invalid:{
            Json{{"controller","position"}}, Json{{"joint_stiffness",{600,600}}},
            Json{{"joint_stiffness",{-1,600,600,600,250,150,50}}},
            Json{{"joint_stiffness",{14251,600,600,600,250,150,50}}},
            Json{{"controller","cartesian-impedance"},{"joint_stiffness",{600,600,600,600,250,150,50}}},
            Json{{"controller","cartesian-impedance"},{"cartesian_stiffness",{1000,1000,1000,301,100,100}}},
            Json{{"controller","cartesian-impedance"},{"cartesian_stiffness",{9,1000,1000,100,100,100}}}})
        rejects([&]{ControllerSettings settings(invalid);});
}

// Reproduce libfranka 0.20.5's joint-position conversion. This is an ideal
// tracking model, not a simulation of joint dynamics or contact.
void sdk_step(const Reference& reference,franka::RobotState& state,
              const JointVelocityEnvelope& envelope) {
    auto filtered=joints(reference.q);
    for(int i=0;i<7;++i)
        filtered[i]=franka::lowpassFilter(.001,filtered[i],state.q_d[i],100.);
    const auto command=franka::limitRate(envelope.sdk.getUpperJointVelocityLimits(state.q_d),
        envelope.sdk.getLowerJointVelocityLimits(state.q_d),franka::kMaxJointAcceleration,
        franka::kMaxJointJerk,filtered,state.q_d,state.dq_d,state.ddq_d);
    for(int i=0;i<7;++i) {
        const double v=(command[i]-state.q_d[i])/.001;
        state.ddq_d[i]=(v-state.dq_d[i])/.001;
        state.dq_d[i]=v;
    }
    state.q=state.q_d=command;state.dq=state.dq_d;
}

int main(int argc,char** argv) {
    assert(argc==4 || argc==5);
    std::ofstream trace;
    if(argc==5) {trace.open(argv[4]);assert(trace);}
    controller_test();
    const auto description=read(argv[1]).at("model_description").get<std::string>();
    const auto recording=read(argv[2]),config=read(argv[3]);
    franka::Model model(description);
    const JointVelocityEnvelope envelope(description);
    franka::RobotState state{};
    state.F_T_EE=recording.at("F_T_EE").get<std::array<double,16>>();
    state.EE_T_K=recording.at("EE_T_K").get<std::array<double,16>>();
    state.q=state.q_d=recording.at("initial_q").get<JointArray>();
    Limits limits(config);
    const Vector7 zero=Vector7::Zero();
    const Reference origin{Eigen::Map<const Vector7>(state.q.data()),zero,zero};
    const auto initial=kinematics(model,state,origin.q,limits).tcp;
    limits.initialize_workspace(initial);
    // Requested wide-session software thresholds. Check both configuration
    // bounds and the actual callback, including the historical 10.008141 N stop.
    {
        auto revised=config;
        revised["force_limit_N"]=50.;revised["torque_limit_Nm"]=40.;
        Limits raised(revised);raised.initialize_workspace(initial);
        assert(raised.collision_profile=="preserve" && raised.tracking==limits.tracking);
        for(const auto& item:std::array<std::pair<const char*,double>,4>{{
                {"force_limit_N",50.001},{"torque_limit_Nm",40.001},
                {"force_limit_N",0.},{"torque_limit_Nm",-1.}}}) {
            auto invalid=revised;invalid[item.first]=item.second;
            rejects([&]{Limits bad_limits(invalid);});
        }
        auto sample=state;
        sample.O_T_EE=model.pose(franka::Frame::kEndEffector,state.q,state.F_T_EE,state.EE_T_K);
        sample.K_F_ext_hat_K={10.008141,0,0,0,0,0};
        rejects([&]{fast_check(sample,origin,limits,initial);});
        fast_check(sample,origin,raised,initial);
        sample.K_F_ext_hat_K={0,0,0,3.0048,0,0};
        rejects([&]{fast_check(sample,origin,limits,initial);});
        fast_check(sample,origin,raised,initial);
        sample.K_F_ext_hat_K={30,40,0,24,32,0};  // Norms, not per-axis caps.
        fast_check(sample,origin,raised,initial);
        sample.K_F_ext_hat_K[0]+=.001;
        rejects([&]{fast_check(sample,origin,raised,initial);});
        sample.K_F_ext_hat_K={0,0,0,24,32.001,0};
        rejects([&]{fast_check(sample,origin,raised,initial);});
        sample.K_F_ext_hat_K={0,0,0,0,0,0};
        sample.K_F_ext_hat_K[0]=std::numeric_limits<double>::quiet_NaN();
        rejects([&]{fast_check(sample,origin,raised,initial);});
    }
    Plan plan{Quintic::transition(origin,zero,.6),0,-1,0,false};
    assert(envelope.bounded(plan.curve));
    // Both directions of every joint use the model's own envelope, not a
    // hard-coded J1 workaround. Reversing away from the boundary remains valid.
    for(int joint=0;joint<7;++joint) for(int direction:{-1,1}) {
        const auto& p=envelope.sdk[joint];
        const double distance=std::pow(p.velocity_offset+.01+
            franka::kJointVelocityLimitsTolerance[joint],2)/(2*p.deceleration_limit);
        Reference near=origin;
        near.q[joint]=direction>0 ? p.upper_position_limit-distance-envelope.position_margin :
                                   p.lower_position_limit+distance+envelope.position_margin;
        assert(envelope.bounded(Quintic::transition(near,zero,.01)));
        near.v[joint]=direction*.05;
        assert(!envelope.bounded(Quintic::transition(near,near.v,.01)));
        near.v[joint]=-direction*.01;
        assert(envelope.bounded(Quintic::transition(near,near.v,.01)));
    }

    const auto old=recording.at("last_pre_fault_state");
    Reference recorded{vector<7>(old.at("q_target")),vector<7>(old.at("dq_target")),
                       vector<7>(old.at("ddq_target"))};
    assert((recorded.q.array()>=limits.qlow.array()).all() &&
           (recorded.q.array()<=limits.qhigh.array()).all());
    assert(recorded.v.cwiseAbs().maxCoeff()<limits.joint_speed);
    // The old static guard accepted this reference, but the SDK cannot send it.
    const auto measured_qd=old.at("q_d").get<JointArray>();
    const auto cap=envelope.sdk.getUpperJointVelocityLimits(measured_qd);
    assert(recorded.v[0]>cap[0]+.03);
    assert(!envelope.bounded(Quintic::transition(recorded,zero,.6)));
    auto diagnostics=state;
    diagnostics.q=old.at("q").get<JointArray>();diagnostics.q_d=measured_qd;
    diagnostics.O_T_EE=model.pose(franka::Frame::kEndEffector,diagnostics.q,state.F_T_EE,state.EE_T_K);
    auto bad=recorded;bad.q[0]=diagnostics.q[0]+.011;
    try {
        fast_check(diagnostics,bad,limits,initial);
        assert(false);
    }catch(const std::runtime_error& error) {
        assert(std::string(error.what()).find("joint=1")!=std::string::npos);
        assert(std::string(error.what()).find("target_minus_internal_desired_rad=")!=std::string::npos);
    }

    double max_gap=0,max_planning_ms=0,max_q1=state.q[0],jerk_square_sum=0,max_jerk=0;
    int plans=0,fallbacks=0,limited=0;
    uint64_t stamp=0;
    Reference last=origin;
    auto advance=[&](uint64_t until) {
        for(;stamp<until;) {
            const auto ref=plan.at(++stamp);
            assert((ref.v.array().abs()<=limits.joint_speed+1e-8).all());
            assert(((ref.a-last.a)/.001).cwiseAbs().maxCoeff()<=10.001);
            sdk_step(ref,state,envelope);
            const Vector7 jerk=(ref.a-last.a)/.001;
            jerk_square_sum+=jerk.squaredNorm();
            max_jerk=std::max(max_jerk,jerk.cwiseAbs().maxCoeff());
            if(trace) trace<<Json({{"t",stamp*.001},{"q_target",joints(ref.q)},
                {"dq_target",joints(ref.v)},{"ddq_target",joints(ref.a)},
                {"q_d",state.q_d},{"dq_d",state.dq_d}}).dump()<<'\n';
            max_gap=std::max(max_gap,(ref.q-Eigen::Map<const Vector7>(state.q_d.data())).cwiseAbs().maxCoeff());
            max_q1=std::max(max_q1,ref.q[0]);
            last=ref;
        }
    };
    int sequence=0;
    for(const auto& action:recording.at("actions")) {
        const auto splice=uint64_t(25+50*sequence);
        advance(splice);
        Command command{sequence++,1,true,vector<6>(action)};
        const auto before=plan.at(splice);
        const auto began=now_ns();
        const auto next=prepare(command,plan,splice,model,state,limits,initial,envelope);
        max_planning_ms=std::max(max_planning_ms,(now_ns()-began)/1e6);
        if(next) {
            assert((next->at(splice).q-before.q).norm()<1e-9);
            assert((next->at(splice).v-before.v).norm()<1e-9);
            assert((next->at(splice).a-before.a).norm()<1e-8);
            assert(envelope.bounded(next->curve));
            if(next->has_brake) assert(envelope.bounded(next->brake));
            plan=*next;++plans;limited+=next->limited;
        } else ++fallbacks;
    }
    advance(stamp+3000);
    assert(plan.at(stamp).v.norm()<1e-8);
    assert(max_gap<.002 && max_q1>2.8);
    assert(limited+fallbacks>0);
    std::cout<<Json({{"hardware_opened",false},{"controller_dispatch","passed"},
        {"all_seven_joint_envelopes_both_directions","passed"},
        {"recorded_J1_requested_velocity",recorded.v[0]},{"SDK_J1_upper_velocity_at_qd",cap[0]},
        {"recorded_reference_rejected_by_new_envelope",true},{"replayed_actions",sequence},
        {"plans",plans},{"limited_plans",limited},{"constraint_fallbacks",fallbacks},
        {"max_reference_to_SDK_desired_rad",max_gap},{"max_J1_reference_rad",max_q1},
        {"max_planning_ms_without_deadline",max_planning_ms},
        {"joint_jerk_rms_rad_s3",std::sqrt(jerk_square_sum/(stamp*7))},
        {"joint_jerk_peak_rad_s3",max_jerk},
        {"software_wrench_limit_regression_passed",true},
        {"wide_force_limit_N",50.},{"wide_torque_limit_Nm",40.},
        {"final_settled",true}}).dump(2)<<'\n';
}
