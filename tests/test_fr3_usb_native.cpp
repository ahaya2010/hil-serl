// Compile real parser/guards, but never construct a Robot or open a socket.
#define main bridge_entry_point_not_called
#include "../serl_robot_infra/usb_insertion/native_bridge.cpp"
#undef main
#include <cassert>

template <class F> void rejects(F&& fn) {
    bool rejected=false;
    try {fn();} catch(const std::exception&) {rejected=true;}
    assert(rejected);
}
struct CollisionRecorder {
    int calls=0;
    bool fail=false;
    Json arguments;
    template <class... Arrays> void setCollisionBehavior(const Arrays&... arrays) {
        ++calls; arguments=Json::array({arrays...});
        if(fail) throw std::runtime_error("controller rejected configuration");
    }
};
int main() {
    const Vector7 held=Vector7::Zero();
    assert(next_joint_target(held,Vector7::Zero()).isApprox(held));
    // Ten requested increments must produce ten increments, regardless of
    // measurement lag. The old measured+delta path stalled behind the request.
    Vector7 integrated=held;
    for(int i=0;i<10;++i) integrated=next_joint_target(integrated,Vector7::Constant(.0001));
    assert(integrated.isApprox(Vector7::Constant(.001)));
    assert(next_joint_target(integrated,Vector7::Zero()).isApprox(integrated));
    Json command={{"sequence",1},{"sent_monotonic_ns",1000000000LL},
                  {"enabled",true},{"action",{.1,0.,0.,0.,0.,0.}}};
    assert(parse_command(command,0,1050000000LL).action[0]==.1);
    rejects([&]{parse_command(command,1,1050000000LL);});
    rejects([&]{parse_command(command,0,1200000000LL);});
    rejects([&]{parse_command(command,0,999999999LL);});
    command["action"][0]=2.; rejects([&]{parse_command(command,0,1050000000LL);});
    command["action"][0]=.1; command["enabled"]=false;
    assert(parse_command(command,0,1050000000LL).action.norm()==0.);
    Json config={{"reviewed",false}}; rejects([&]{Limits limits(config);});
    const std::array<double,16> identity={1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1};
    config={{"reviewed",true},{"system_image","5.9.2"},
        {"workspace_low",{-.01,-.01,-.01}},{"workspace_high",{.01,.01,.01}},
        {"q_min",{-2.8807,-1.8161,-2.8807,-3.057,-2.8563,.4598,-3.0308}},
        {"q_max",{2.8807,1.8161,2.8807,-.1369,2.8563,4.6016,3.0308}},
        {"EE_T_TCP",identity},{"F_T_EE",identity},{"EE_T_K",identity},
        {"expected_m_ee_kg",0.},{"expected_m_load_kg",0.},
        {"F_x_Cee",{0.,0.,0.}},{"F_x_Cload",{0.,0.,0.}},
        {"I_ee",std::array<double,9>{}},{"I_load",std::array<double,9>{}},
        {"linear_speed_m_s",.005},{"angular_speed_rad_s",.05},
        {"linear_acceleration_m_s2",.01},{"angular_acceleration_rad_s2",.1},
        {"joint_speed_rad_s",.1},{"joint_step_rad",.005},{"tracking_error_rad",.03},
        {"session_radius_m",.01},{"session_angle_rad",.1},
        {"force_limit_N",5.},{"torque_limit_Nm",1.}};
    Limits limits(config);
    Json right=config;
    right["system_image"]="5.10.0";
    rejects([&]{Limits invalid(right);});
    right["expected_server_version"]=10;
    right["expected_robot_model"]="reviewed-right-arm-model";
    right["torque_limit_Nm"]=2.;
    Limits right_limits(right);
    right_limits.deployment_model(10,"reviewed-right-arm-model");
    rejects([&]{right_limits.deployment_model(9,"reviewed-right-arm-model");});
    rejects([&]{right_limits.deployment_model(10,"different-model");});
    right["system_image"]="5.11.0"; rejects([&]{Limits invalid(right);});
    InputRamp ramp;
    Vector6 input=Vector6::Zero();input[0]=1.;input[5]=1.;
    const Vector6 first=ramp.update(input,true,.05,limits);
    assert(std::abs(first[0]-.000025)<1e-12 && std::abs(first[5]-.00025)<1e-12);
    for(int i=0;i<20;++i) ramp.update(input,true,.05,limits);
    assert(std::abs(ramp.velocity[0]-.005)<1e-12 && std::abs(ramp.velocity[5]-.05)<1e-12);
    assert(ramp.update(input,false,.05,limits).isZero(0.));
    assert(ramp.velocity.isZero(0.));
    ramp.update(input,true,.05,limits);
    assert(ramp.update(Vector6::Zero(),true,.05,limits).isZero(0.));
    rejects([&]{ramp.update(input,true,.2,limits);});
    assert(bound_joint_delta(Vector7::Constant(.1),.02,limits).isApprox(Vector7::Constant(.002)));
    assert(bound_joint_delta(Vector7::Constant(.1),.05,limits).isApprox(Vector7::Constant(.005)));
    franka::RobotState measured{};
    measured.q={0,0,0,-1,0,1,0};
    measured.robot_mode=franka::RobotMode::kIdle;
    measured.O_T_EE=measured.F_T_EE=measured.EE_T_K=identity;
    measured.q_d=measured.q;
    measured.q_d[0]=.0002;
    assert(std::abs(holding_reference(measured)[0]-.0002)<1e-12);
    measured.q_d[0]=.006;
    rejects([&]{holding_reference(measured);});
    measured.q_d=measured.q;
    limits.state(measured,Eigen::Matrix4d::Identity());
    measured.K_F_ext_hat_K={0,0,0,1.5,0,0};
    right_limits.state(measured,Eigen::Matrix4d::Identity());
    rejects([&]{limits.state(measured,Eigen::Matrix4d::Identity());});
    measured.K_F_ext_hat_K={0,0,0,1.5,1.5,0};
    rejects([&]{right_limits.state(measured,Eigen::Matrix4d::Identity());});
    measured.K_F_ext_hat_K={};
    measured.q[0]=2.89845; // Actual starting pose must fail before starting control.
    rejects([&]{limits.state(measured,Eigen::Matrix4d::Identity());});
    measured.q[0]=0;measured.K_F_ext_hat_K[0]=6;
    rejects([&]{limits.state(measured,Eigen::Matrix4d::Identity());});
    measured.K_F_ext_hat_K[0]=0;measured.m_load=.1;
    rejects([&]{limits.state(measured,Eigen::Matrix4d::Identity());});
    measured.m_load=0; measured.F_x_Cee[0]=.01;
    rejects([&]{limits.state(measured,Eigen::Matrix4d::Identity());});
    measured.F_x_Cee[0]=0; measured.I_ee[0]=.01;
    rejects([&]{limits.state(measured,Eigen::Matrix4d::Identity());});
    measured.I_ee[0]=0;
    CollisionRecorder recorder;
    assert(!configure_collision(recorder,limits).at("applied").get<bool>() && recorder.calls==0);
    Json candidate=config;
    candidate["collision_profile"]="libfranka_0_20_5_examples";
    candidate["force_limit_N"]=10.; candidate["torque_limit_Nm"]=3.;
    candidate["angular_speed_rad_s"]=.005; candidate["session_angle_rad"]=.05;
    Limits v2(candidate);
    assert(configure_collision(recorder,v2).at("applied").get<bool>() && recorder.calls==1);
    for(size_t i=0;i<8;++i) {
        assert(recorder.arguments.at(i).size()==(i<4 ? 7 : 6));
        for(const auto& value:recorder.arguments.at(i))
            assert(value.get<double>()==((i%4)<2 ? 20. : 10.));
    }
    recorder.fail=true; rejects([&]{configure_collision(recorder,v2);});
    Json fast=config;
    fast["profile"]="axis-trial-50mm";fast["motion_profile"]="axis-rt-waypoints-v3";
    fast["collision_profile"]="axis_rt_50mm_v3";
    fast["linear_speed_m_s"]=.05;fast["angular_speed_rad_s"]=.05;
    fast["force_limit_N"]=15.;fast["torque_limit_Nm"]=5.;
    fast["tracking_error_rad"]=.01;fast["session_angle_rad"]=.035;
    fast["session_radius_m"]=.052;
    Limits fast_limits(fast);recorder.fail=false;
    configure_collision(recorder,fast_limits);
    assert(recorder.arguments[2]==recorder.arguments[3]);
    assert(recorder.arguments[6]==Json({10.,10.,10.,10.,10.,10.}));
    assert(recorder.arguments[7]==Json({20.,20.,20.,10.,10.,10.}));
    auto bad_fast=fast;bad_fast["force_limit_N"]=15.01;
    rejects([&]{Limits invalid(bad_fast);});
    bad_fast=fast;bad_fast["torque_limit_Nm"]=5.01;
    rejects([&]{Limits invalid(bad_fast);});
    bad_fast=fast;bad_fast["linear_speed_m_s"]=.0501;
    rejects([&]{Limits invalid(bad_fast);});
    bad_fast=fast;bad_fast["profile"]="free-space-v3";
    rejects([&]{Limits invalid(bad_fast);});
    bad_fast=fast;bad_fast.erase("motion_profile");
    rejects([&]{Limits invalid(bad_fast);});
    // Former trip and larger residual pass; absolute norms still stop immediately.
    measured.K_F_ext_hat_K={3.870833,0,0,1.001212,0,0};
    v2.state(measured,Eigen::Matrix4d::Identity());
    measured.K_F_ext_hat_K={10,0,0,3,0,0};
    v2.state(measured,Eigen::Matrix4d::Identity());
    measured.K_F_ext_hat_K={8,8,0,0,0,0};
    rejects([&]{v2.state(measured,Eigen::Matrix4d::Identity());});
    measured.K_F_ext_hat_K={0,0,0,2.2,2.2,0};
    rejects([&]{v2.state(measured,Eigen::Matrix4d::Identity());});
    measured.K_F_ext_hat_K[3]=std::numeric_limits<double>::quiet_NaN();
    rejects([&]{v2.state(measured,Eigen::Matrix4d::Identity());});
    candidate["torque_limit_Nm"]=3.01; rejects([&]{Limits invalid(candidate);});
    candidate["torque_limit_Nm"]=3.;
    candidate["session_radius_m"]=.03; candidate["session_angle_rad"]=.08726646259971647;
    rejects([&]{Limits invalid(candidate);}); // v2 stays restricted.
    candidate["profile"]="free-space-v3";
    candidate["workspace_low"]={-.03,-.03,-.03};
    candidate["workspace_high"]={.03,.03,.03};
    candidate["reviewed_reference_pose"]=identity;
    candidate["reviewed_workspace_radius_m"]=.03;
    candidate["reviewed_workspace_angle_rad"]=.08726646259971647;
    Limits v3(candidate);
    const Eigen::Matrix4d origin=Eigen::Matrix4d::Identity();
    Eigen::Matrix4d edge=origin, proposed=origin;
    edge(0,3)=.0294; proposed(0,3)=.0296;
    assert(!v3.reference_step_allowed(edge,proposed,origin));
    proposed(0,3)=.02945;
    assert(v3.reference_step_allowed(edge,proposed,origin));
    edge(0,3)=.0299; proposed(0,3)=.0298;
    assert(v3.reference_step_allowed(edge,proposed,origin)); // Inward from margin.
    proposed(0,3)=.0301;
    assert(!v3.reference_step_allowed(edge,proposed,origin));
    rejects([&]{v3.pose(proposed,origin);}); // Hard measured guard remains.
    edge=origin; proposed=origin;
    proposed.block<3,3>(0,0)=Eigen::AngleAxisd(.087,Eigen::Vector3d::UnitZ()).toRotationMatrix();
    assert(!v3.reference_step_allowed(edge,proposed,origin));
    edge=proposed;
    proposed.block<3,3>(0,0)=Eigen::AngleAxisd(.086,Eigen::Vector3d::UnitZ()).toRotationMatrix();
    assert(v3.reference_step_allowed(edge,proposed,origin));
    proposed(1,3)=std::numeric_limits<double>::quiet_NaN();
    assert(!v3.reference_step_allowed(edge,proposed,origin));
    Eigen::Matrix4d moved=Eigen::Matrix4d::Identity();
    moved(0,3)=.025; v3.pose(moved,Eigen::Matrix4d::Identity());
    moved(0,3)=.031; rejects([&]{v3.pose(moved,moved);}); // Restart cannot widen fixed clearance.
    moved=Eigen::Matrix4d::Identity();
    moved.block<3,3>(0,0)=Eigen::AngleAxisd(.09,Eigen::Vector3d::UnitZ()).toRotationMatrix();
    rejects([&]{v3.pose(moved,moved);});
    candidate["session_angle_rad"]=.09; rejects([&]{Limits invalid(candidate);});
    candidate["session_angle_rad"]=.08; candidate["torque_limit_Nm"]=3.01;
    rejects([&]{Limits invalid(candidate);});
    candidate["torque_limit_Nm"]=3.; candidate["collision_profile"]="typo";
    rejects([&]{Limits invalid(candidate);});
    candidate["collision_profile"]="libfranka_0_20_5_examples";
    candidate["session_radius_m"]=.052;candidate["session_angle_rad"]=.035;
    rejects([&]{Limits invalid(candidate);});
    candidate["profile"]="axis-trial-50mm";
    Limits axis_trial(candidate);
    candidate["session_radius_m"]=.053;rejects([&]{Limits invalid(candidate);});
    Json wide=config;
    wide["profile"]="wide-teleop-v1";
    wide["workspace_origin"]="startup_tcp";
    wide.erase("workspace_low");wide.erase("workspace_high");
    wide["workspace_offset_low"]={-.2,-.2,-.02};
    wide["workspace_offset_high"]={.2,.2,.2};
    wide["session_radius_m"]=.2;wide["session_angle_rad"]=.2617993877991494;
    wide["angular_speed_rad_s"]=.005;wide["angular_acceleration_rad_s2"]=.02;
    wide["linear_acceleration_m_s2"]=.005;
    wide["joint_speed_rad_s"]=.03;wide["joint_step_rad"]=.001;
    wide["tracking_error_rad"]=.01;
    wide["force_limit_N"]=10.;wide["torque_limit_Nm"]=3.;
    wide["collision_profile"]="preserve";
    Limits wide_limits(wide);
    Eigen::Matrix4d wide_origin=Eigen::Matrix4d::Identity();
    wide_origin.block<3,3>(0,0)=Eigen::AngleAxisd(.8,Eigen::Vector3d::UnitY()).toRotationMatrix();
    wide_origin.block<3,1>(0,3)=Eigen::Vector3d(.5,.1,.3);
    rejects([&]{wide_limits.pose(wide_origin,wide_origin);});
    assert(!wide_limits.reference_step_allowed(wide_origin,wide_origin,wide_origin));
    wide_limits.initialize_workspace(wide_origin);
    rejects([&]{wide_limits.initialize_workspace(wide_origin);}); // Never recenter in-session.
    assert(wide_limits.low.isApprox(Eigen::Vector3d(.3,-.1,.28))); // Offsets are BASE axes.
    wide_limits.pose(wide_origin,wide_origin);
    Eigen::Matrix4d wide_edge=wide_origin, wide_next=wide_origin;
    wide_edge(0,3)+=.1994;wide_next(0,3)+=.1996;
    assert(!wide_limits.reference_step_allowed(wide_edge,wide_next,wide_origin));
    wide_next(0,3)=wide_edge(0,3)-.001;
    assert(wide_limits.reference_step_allowed(wide_edge,wide_next,wide_origin));
    wide_next=wide_origin;wide_next(0,3)+=.201;
    rejects([&]{wide_limits.pose(wide_next,wide_origin);});
    rejects([&]{wide_limits.pose(wide_next,wide_next);}); // Frozen reference even if caller changes initial.
    wide_next=wide_origin;wide_next(0,3)+=.15;wide_next(1,3)+=.15;
    rejects([&]{wide_limits.pose(wide_next,wide_origin);}); // Cube diagonal exceeds spherical radius.
    wide_next=wide_origin;wide_next(2,3)-=.021;
    rejects([&]{wide_limits.pose(wide_next,wide_origin);}); // Asymmetric table-side bound.
    wide_next=wide_origin;
    wide_next.block<3,3>(0,0)=wide_origin.block<3,3>(0,0)*
        Eigen::AngleAxisd(.27,Eigen::Vector3d::UnitZ()).toRotationMatrix();
    rejects([&]{wide_limits.pose(wide_next,wide_origin);});
    const int previous_calls=recorder.calls;
    assert(!configure_collision(recorder,wide_limits).at("applied").get<bool>());
    assert(recorder.calls==previous_calls);
    auto invalid_wide=wide;
    for(const auto& field:{"force_limit_N","torque_limit_Nm","linear_speed_m_s",
                          "angular_speed_rad_s","joint_speed_rad_s","joint_step_rad",
                          "tracking_error_rad","linear_acceleration_m_s2","angular_acceleration_rad_s2"}) {
        invalid_wide=wide;invalid_wide[field]=wide.at(field).get<double>()*1.1;
        rejects([&]{Limits invalid(invalid_wide);});
    }
    invalid_wide=wide;invalid_wide["session_radius_m"]=.401;
    rejects([&]{Limits invalid(invalid_wide);});
    invalid_wide=wide;invalid_wide["session_angle_rad"]=.524;
    rejects([&]{Limits invalid(invalid_wide);});
    invalid_wide=wide;invalid_wide["collision_profile"]="libfranka_0_20_5_examples";
    rejects([&]{Limits invalid(invalid_wide);});
    invalid_wide=wide;invalid_wide["reviewed_reference_pose"]=identity;
    rejects([&]{Limits invalid(invalid_wide);});
    invalid_wide=wide;invalid_wide["profile"]="free-space-v3";
    rejects([&]{Limits invalid(invalid_wide);}); // Relative profile cannot bypass old guards.
    auto wide_state=measured;
    wide_state.K_F_ext_hat_K={};
    Eigen::Map<Eigen::Matrix4d>(wide_state.O_T_EE.data())=wide_origin;
    wide_limits.state(wide_state,wide_origin);
    wide_state.K_F_ext_hat_K[3]=3.01;
    rejects([&]{wide_limits.state(wide_state,wide_origin);});
    config["q_max"][0]=2.9;
    rejects([&]{Limits invalid(config);});
    for(bool command_timeout : {true,false}) {
        std::atomic<int> stopped{0};
        Watchdog watchdog([&stopped]{++stopped;});
        if(command_timeout) watchdog.command_ns=now_ns()-151000000;
        else watchdog.state_ns=now_ns()-101000000;
        const auto deadline=now_ns()+1000000000;
        while(stopped==0 && now_ns()<deadline) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        assert(stopped==1 && watchdog.tripped);
    }
    std::cout<<"Native parser, joint/payload/wrench limits and watchdog guards: passed; no hardware opened\n";
}
