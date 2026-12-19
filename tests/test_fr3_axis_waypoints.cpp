// Guard regression checks; never constructs a Robot or opens a robot connection.
#define AXIS_WAYPOINTS_NO_MAIN
#include "../serl_robot_infra/usb_insertion/axis_waypoints.cpp"
#include <cassert>

int main(int argc,char** argv) {
    using namespace axis_waypoints;
    const Eigen::Vector3d a(0,0,0), b(.005,0,0);
    assert(corridor({.002,0,0},a,b)==0.);
    assert(std::abs(corridor({.002,.0013,0},a,b)-.0013)<1e-12);
    assert(std::abs(corridor({.0063,0,0},a,b)-.0013)<1e-12);
    assert(std::abs(corridor({-.0013,0,0},a,b)-.0013)<1e-12);
    assert(std::abs(corridor({0,0,.0013},a,a)-.0013)<1e-12);
    assert(corridor({.002,0,0},b,a)==0.);
    assert(startup_window(0,500000000));
    assert(!startup_window(0,500000001));
    assert(!startup_window(1,0));
    assert(!startup_window(120,1000000));
    const Eigen::Matrix3d identity=Eigen::Matrix3d::Identity();
    const auto turn=[](double angle,const Eigen::Vector3d& axis) {
        return Eigen::AngleAxisd(angle,axis).toRotationMatrix();
    };
    assert(rotation_corridor(turn(.015,Eigen::Vector3d::UnitZ()),identity,
                             turn(.03,Eigen::Vector3d::UnitZ()))<1e-12);
    assert(rotation_corridor(turn(.036,Eigen::Vector3d::UnitZ()),identity,
                             turn(.03,Eigen::Vector3d::UnitZ()))>.005);
    assert(rotation_corridor(turn(.006,Eigen::Vector3d::UnitY()),identity,
                             turn(.03,Eigen::Vector3d::UnitZ()))>.005);
    Eigen::Matrix4d restore=Eigen::Matrix4d::Identity();
    restore.block<3,3>(0,0)=turn(.03,Eigen::Vector3d::UnitZ());
    restore(0,3)=.007;
    assert(leg_points(restore,Eigen::Matrix4d::Identity())==20);
    std::cout<<"Waypoint corridor guards: lateral, overshoot, reversal and hold passed; no hardware\n";
    if(argc==2 || argc==3) {
        const std::filesystem::path dir=argv[1];
        const auto saved=read_json(dir/"plan.json");
        const auto snapshot=read_json(argc==3 ? std::filesystem::path(argv[2]) : dir/"before.json");
        auto test_config=read_json(dir/"limits.json");
        if(argc==3) {
            test_config["motion_profile"]="axis-rt-waypoints-v3";
            test_config["collision_profile"]="axis_rt_50mm_v3";
            test_config["linear_speed_m_s"]=.05;test_config["angular_speed_rad_s"]=.05;
            test_config["joint_speed_rad_s"]=.15;test_config["force_limit_N"]=15.;test_config["torque_limit_Nm"]=5.;
        }
        const Limits limits(test_config);
        franka::Model model(saved.at("model_description").get<std::string>());
        franka::RobotState state{};
        state.robot_mode=franka::RobotMode::kIdle;
        state.q=snapshot.at("q").get<Joint>();state.q_d=snapshot.at("q_d").get<Joint>();
        state.O_T_EE=snapshot.at("O_T_EE").get<Pose>();
        state.F_T_EE=snapshot.at("F_T_EE").get<Pose>();state.EE_T_K=snapshot.at("EE_T_K").get<Pose>();
        state.m_ee=snapshot.at("m_ee_kg");state.m_load=snapshot.at("m_load_kg");
        state.F_x_Cee=snapshot.at("F_x_Cee").get<std::array<double,3>>();
        state.F_x_Cload=snapshot.at("F_x_Cload").get<std::array<double,3>>();
        state.I_ee=snapshot.at("I_ee").get<std::array<double,9>>();
        state.I_load=snapshot.at("I_load").get<std::array<double,9>>();
        auto plan=make_plan(state,saved.at("model_description"),model,limits,
                            {{"O_T_EE",saved.at("origin")},{"first_leg",0}});
        check(plan,model,state,limits);
        auto remaining=make_plan(state,saved.at("model_description"),model,limits,
                                {{"O_T_EE",saved.at("origin")},{"first_leg",1}});
        check(remaining,model,state,limits);
        assert(remaining.at("segments").size()==12);
        assert(remaining.at("segments").at(1).at("name")=="+X return");
        assert(remaining.at("origin")==plan.at("origin"));
        auto reject=[&](const Json& bad) {
            bool rejected=false;
            try {check(bad,model,state,limits);}catch(const std::exception&){rejected=true;}
            assert(rejected);
        };
        auto bad=plan;bad["points"].erase(5);reject(bad);
        bad=plan;bad["origin"][12]=bad["origin"][12].get<double>()+.01;reject(bad);
        bad=plan;bad["segments"][1]["end_index"]=100;reject(bad);
        bad=plan;bad["points"][5]["q"][0]=bad["points"][5]["q"][0].get<double>()+.1;reject(bad);
        bad=plan;bad["joint_velocity_rad_s"]=.2;reject(bad);
        auto fast_config=read_json(dir/"limits.json");
        fast_config["motion_profile"]="axis-rt-waypoints-v3";
        fast_config["collision_profile"]="axis_rt_50mm_v3";
        fast_config["linear_speed_m_s"]=.05;fast_config["angular_speed_rad_s"]=.05;
        fast_config["joint_speed_rad_s"]=.15;
        fast_config["force_limit_N"]=15.;fast_config["torque_limit_Nm"]=5.;
        const Limits fast(fast_config);
        const auto fast_plan=make_plan(state,saved.at("model_description"),model,fast,
                                      {{"O_T_EE",saved.at("origin")},{"first_leg",1}});
        const auto fast_report=check(fast_plan,model,state,fast);
        assert(fast_plan.at("joint_velocity_rad_s").get<double>()>SPEED);
        assert(fast_plan.at("joint_velocity_rad_s").get<double>()<=.1);
        assert(fast_report.at("predicted_max_linear_speed_m_s").get<double>()<.045);
        auto unsafe_snapshot=snapshot;
        unsafe_snapshot["has_errors"]=true;
        bool rejected=false;
        try {planning_snapshot(unsafe_snapshot);}catch(const std::exception&){rejected=true;}
        assert(rejected);
        unsafe_snapshot["has_errors"]=false;unsafe_snapshot["robot_mode"]=2;
        rejected=false;
        try {planning_snapshot(unsafe_snapshot);}catch(const std::exception&){rejected=true;}
        assert(rejected);
        std::cout<<"Offline plans preserve original origin, support completed +X skip, and reject missing targets, origin shifts, wrong leg metadata, altered joints and raised speed\n";
    }
}
