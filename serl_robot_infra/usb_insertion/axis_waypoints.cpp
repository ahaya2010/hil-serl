// Finite six-direction probe: precompute every waypoint, send once, then wait
// for it to settle. Recording cannot block the native state/guard loop.
#define AXIS_PLAYBACK_NO_MAIN
#include "axis_playback.cpp"

namespace axis_waypoints {
using namespace axis_playback;
constexpr double SPEED = .005;  // rad/s, controller-side joint velocity bound
constexpr double STEP = .005;   // m, maximum Cartesian increment
constexpr double MEASURED_ANGULAR_SPEED = .01;  // rad/s; pose guard remains .005 rad
double joint_speed(const Limits& limits) {return limits.finite_rt_axis ? .10 : SPEED;}
double linear_speed(const Limits& limits) {return limits.finite_rt_axis ? .05 : .005;}
double angular_speed(const Limits& limits) {return limits.finite_rt_axis ? .05 : .005;}

// Model-only input for offline planning while the physical robot is stopped.
// Its synthetic Idle mode cannot authorize execution: --check/--execute always
// acquire a fresh, unmodified RobotState from the hardware.
franka::RobotState planning_snapshot(const Json& snapshot) {
    require(!snapshot.at("has_errors").get<bool>(),"Recorded robot has errors");
    require(snapshot.at("robot_mode")==0 || snapshot.at("robot_mode")==1,
            "Draft requires a recorded stationary Other/Idle state");
    franka::RobotState state{};
    state.robot_mode=franka::RobotMode::kIdle;
    state.q=snapshot.at("q").get<Joint>();state.q_d=snapshot.at("q_d").get<Joint>();
    state.dq=snapshot.at("dq").get<Joint>();
    state.O_T_EE=snapshot.at("O_T_EE").get<Pose>();
    state.F_T_EE=snapshot.at("F_T_EE").get<Pose>();
    state.EE_T_K=snapshot.at("EE_T_K").get<Pose>();
    state.K_F_ext_hat_K=snapshot.at("K_F_ext_hat_K").get<std::array<double,6>>();
    state.m_ee=snapshot.at("m_ee_kg");state.m_load=snapshot.at("m_load_kg");
    state.F_x_Cee=snapshot.at("F_x_Cee").get<std::array<double,3>>();
    state.F_x_Cload=snapshot.at("F_x_Cload").get<std::array<double,3>>();
    state.I_ee=snapshot.at("I_ee").get<std::array<double,9>>();
    state.I_load=snapshot.at("I_load").get<std::array<double,9>>();
    return state;
}

double selected_speed(const Json& points,const franka::RobotState& state,
                      const franka::Model& model,const Limits& limits,const Joint& initial) {
    double speed=joint_speed(limits);
    if(!limits.finite_rt_axis) return speed;
    Vector7 previous=Eigen::Map<const Vector7>(initial.data());
    for(const auto& point:points) {
        const Vector7 q=vector<7>(point.at("q")),delta=q-previous;
        const double excursion=delta.cwiseAbs().maxCoeff();
        if(excursion>1e-10) {
            const Vector7 direction=delta/excursion;
            for(int n=0;n<=100;++n) {
                const auto raw=model.zeroJacobian(franka::Frame::kEndEffector,
                    joints(previous+delta*(n/100.)),state.F_T_EE,state.EE_T_K);
                const Vector6 twist=Eigen::Map<const Matrix67>(raw.data())*direction;
                speed=std::min({speed,.8*linear_speed(limits)/std::max(1e-12,twist.head<3>().norm()),
                               .8*angular_speed(limits)/std::max(1e-12,twist.tail<3>().norm())});
            }
        }
        previous=q;
    }
    require(speed>0 && std::isfinite(speed),"Invalid path-dependent speed");
    return speed;
}
// Enabling joint impedance can take up the measured/desired holding offset,
// independently of the position generator. Bound that one startup transition
// separately; never apply this allowance to an axis waypoint.
bool startup_window(size_t index, long long elapsed_ns) {
    return index==0 && elapsed_ns<=500000000;
}

double corridor(const Eigen::Vector3d& p, const Eigen::Vector3d& a,
                const Eigen::Vector3d& b) {
    const Eigen::Vector3d d = b-a;
    const double u = d.squaredNorm() > 1e-14
        ? std::clamp((p-a).dot(d)/d.squaredNorm(), 0., 1.) : 0.;
    return (p-(a+u*d)).norm();
}

double rotation_corridor(const Eigen::Matrix3d& current,const Eigen::Matrix3d& from,
                         const Eigen::Matrix3d& to) {
    const Eigen::AngleAxisd goal(from.transpose()*to),actual(from.transpose()*current);
    if(goal.angle()<1e-10) return actual.angle();
    const double along=std::clamp(goal.axis().dot(actual.axis()*actual.angle()),0.,goal.angle());
    const Eigen::Matrix3d closest=from*Eigen::AngleAxisd(along,goal.axis()).toRotationMatrix();
    return Eigen::AngleAxisd(closest.transpose()*current).angle();
}

int leg_points(const Eigen::Matrix4d& from,const Eigen::Matrix4d& to) {
    const double distance=(to.block<3,1>(0,3)-from.block<3,1>(0,3)).norm();
    const double angle=Eigen::AngleAxisd(from.block<3,3>(0,0).transpose()*to.block<3,3>(0,0)).angle();
    return std::max({1,static_cast<int>(std::ceil(distance/STEP-1e-8)),
                    static_cast<int>(std::ceil(angle/.0015-1e-8))});
}

Eigen::Matrix4d leg_pose(const Eigen::Matrix4d& from,const Eigen::Matrix4d& to,double fraction) {
    Eigen::Matrix4d pose=to;
    pose.block<3,1>(0,3)=from.block<3,1>(0,3)+fraction*(to.block<3,1>(0,3)-from.block<3,1>(0,3));
    pose.block<3,3>(0,0)=Eigen::Quaterniond(from.block<3,3>(0,0)).normalized()
        .slerp(fraction,Eigen::Quaterniond(to.block<3,3>(0,0)).normalized()).toRotationMatrix();
    return pose;
}

Json make_plan(const franka::RobotState& state, const std::string& model_description,
               const franka::Model& model, const Limits& limits, const Json& reference) {
    const auto start = transform(state.O_T_EE);
    const auto origin = transform(reference.at("O_T_EE").get<Pose>());
    const size_t first_leg=reference.value("first_leg",size_t{0});
    require(first_leg<=1,"Only a completed +X outbound leg may be skipped");
    limits.state(state, origin);
    require(state.robot_mode == franka::RobotMode::kIdle &&
            Eigen::Map<const Vector7>(state.dq.data()).norm() < .01, "Need stationary Idle");
    Vector7 q = holding_reference(state);
    const auto hold = model.pose(franka::Frame::kEndEffector,joints(q),state.F_T_EE,state.EE_T_K);
    require((transform(hold).block<3,1>(0,3)-start.block<3,1>(0,3)).norm()<.0005,
            "Desired holding pose differs by more than 0.5 mm");
    Json points = Json::array(), segments = Json::array();
    points.push_back({{"q", joints(q)}, {"pose", hold}, {"segment", 0}});
    segments.push_back({{"name", "initial hold"}, {"goal", hold}});
    Eigen::Matrix4d from=start;
    for (int axis=0; axis<3; ++axis) for (int sign : {1, -1}) {
        const std::string name = std::string(sign>0 ? "+" : "-")+"XYZ"[axis];
        for (bool returning : {false, true}) {
            const size_t leg=axis*4+(sign>0 ? 0 : 2)+(returning ? 1 : 0);
            if(leg<first_leg) continue;
            const size_t segment = segments.size();
            auto final_pose = origin;
            if (!returning) final_pose(axis, 3) += sign*.05;
            const int count=leg_points(from,final_pose);
            const auto first_index=points.size();
            segments.push_back({{"name", name+(returning ? " return" : "")},
                                {"goal", pose_array(final_pose)},{"first_index",first_index},
                                {"end_index",first_index+count-1}});
            for (int k=1; k<=count; ++k) {
                const auto pose=leg_pose(from,final_pose,double(k)/count);
                q = solve(model, state, pose, q, limits);
                points.push_back({{"q", joints(q)}, {"pose", pose_array(pose)}, {"segment", segment}});
            }
            from=final_pose;
        }
    }
    return {{"schema", "fr3-finite-axis-waypoints-v4"}, {"origin", pose_array(origin)},
            {"start",state.O_T_EE},{"start_q", state.q}, {"start_q_d", state.q_d}, {"points", points},
            {"segments", segments},{"first_leg",first_leg},
            {"joint_velocity_rad_s", selected_speed(points,state,model,limits,state.q_d)},
            {"motion_profile",limits.audit.value("motion_profile",std::string("legacy"))},
            {"model_description", model_description},
            {"method", "Precomputed <=5 mm / <=0.0015 rad waypoints; gradual initial return to original pose; one target then measured settling"}};
}

Json check(const Json& plan, const franka::Model& model, const franka::RobotState& state,
           const Limits& limits) {
    require(plan.at("schema") == "fr3-finite-axis-waypoints-v4", "Unknown plan");
    const double speed=plan.at("joint_velocity_rad_s");
    require(std::isfinite(speed) && speed>0 && speed<=joint_speed(limits),"Invalid speed");
    require(std::abs(speed-selected_speed(plan.at("points"),state,model,limits,
                    plan.at("start_q_d").get<Joint>()))<1e-10,"Changed speed");
    require(plan.at("motion_profile")==limits.audit.value("motion_profile",std::string("legacy")),
            "Changed motion profile");
    const size_t first_leg=plan.at("first_leg");
    require(first_leg<=1,"Invalid skipped leg count");
    require(plan.at("points").size() >= 102 && plan.at("points").size() <= 131 && plan.at("segments").size() == 13-first_leg,
            "Expected six out-and-back directions");
    const auto origin = transform(plan.at("origin").get<Pose>());
    const auto start = transform(plan.at("start").get<Pose>());
    require((start-transform(state.O_T_EE)).norm() < .0005, "Robot moved since planning");
    require((vector<7>(plan.at("start_q_d"))-holding_reference(state)).norm() < .0002,
            "Starting desired joints changed");
    limits.state(state, origin);
    double max_lateral=0, max_angle=0, max_original_angle=0, estimate=5., max_linear_speed=0., max_angular_speed=0.;
    Vector7 previous=vector<7>(plan.at("start_q_d"));
    Eigen::Vector3d from=start.block<3,1>(0,3);
    Eigen::Matrix3d from_rotation=start.block<3,3>(0,0);
    // Independently reconstruct every signed axis leg, including a shortened
    // first +X leg when resuming from a stop. The reviewed origin never moves.
    std::vector<Eigen::Matrix4d> expected_poses;
    std::vector<size_t> expected_segments;
    expected_poses.push_back(transform(model.pose(franka::Frame::kEndEffector,
        plan.at("start_q_d").get<Joint>(),state.F_T_EE,state.EE_T_K)));
    expected_segments.push_back(0);
    Eigen::Matrix4d leg_start=start;
    for(size_t leg=first_leg;leg<12;++leg) {
        auto end=origin;
        if(leg%2==0) end(leg/4,3)+=(leg%4<2 ? 1 : -1)*.05;
        const int count=leg_points(leg_start,end);
        const auto& segment=plan.at("segments").at(leg-first_leg+1);
        require(segment.at("first_index")==expected_poses.size() &&
                segment.at("end_index")==expected_poses.size()+count-1 &&
                (transform(segment.at("goal").get<Pose>())-end).norm()<1e-9,
                "Invalid leg metadata");
        for(int k=1;k<=count;++k) {
            const auto pose=leg_pose(leg_start,end,double(k)/count);
            expected_poses.push_back(pose);expected_segments.push_back(leg-first_leg+1);
        }
        leg_start=end;
    }
    require(plan.at("points").size()==expected_poses.size(),"Missing or additional waypoints");
    size_t index=0;
    for (const auto& item : plan.at("points")) {
        const Vector7 q=vector<7>(item.at("q"));
        require(q.allFinite(), "Nonfinite joints");
        require((q-previous).cwiseAbs().maxCoeff() < .03, "Waypoint joint excursion exceeds 0.03 rad");
        const auto goal=transform(item.at("pose").get<Pose>());
        const Eigen::Vector3d to=goal.block<3,1>(0,3);
        const auto fk=transform(model.pose(franka::Frame::kEndEffector, joints(q), state.F_T_EE, state.EE_T_K));
        require((fk-goal).norm() < 1e-5,
                "Goal FK mismatch at waypoint "+std::to_string(index)+
                ", matrix error="+std::to_string((fk-goal).norm())+
                ", position mm="+std::to_string((fk.block<3,1>(0,3)-goal.block<3,1>(0,3)).norm()*1000));
        require(item.at("segment").get<size_t>() == expected_segments.at(index), "Invalid segment");
        if(!index) require((goal.block<3,1>(0,3)-start.block<3,1>(0,3)).norm()<.0005,
                     "Initial hold displacement exceeds 0.5 mm");
        require((goal-expected_poses.at(index)).norm()<1e-9, "Waypoint differs from six-direction contract");
        const double excursion=(q-previous).cwiseAbs().maxCoeff();
        const Vector7 max_q_velocity=excursion>1e-10 ? Vector7((q-previous)*(speed/excursion)) : Vector7::Zero();
        for (int n=0; n<=100; ++n) {
            const Vector7 sample=previous+(q-previous)*(n/100.);
            require((sample.array()>=limits.qlow.array()).all() &&
                    (sample.array()<=limits.qhigh.array()).all(), "Planned joint limit");
            const auto pose=transform(model.pose(franka::Frame::kEndEffector,joints(sample),state.F_T_EE,state.EE_T_K));
            limits.pose(pose, origin);
            const double lateral=corridor(pose.block<3,1>(0,3),from,to);
            const double angle=rotation_corridor(pose.block<3,3>(0,0),from_rotation,goal.block<3,3>(0,0));
            require(lateral<.0005 && angle<.002, "Predicted waypoint path leaves corridor/orientation");
            max_lateral=std::max(max_lateral,lateral);max_angle=std::max(max_angle,angle);
            max_original_angle=std::max(max_original_angle,
                Eigen::AngleAxisd(origin.block<3,3>(0,0).transpose()*pose.block<3,3>(0,0)).angle());
            const auto raw=model.zeroJacobian(franka::Frame::kEndEffector,joints(sample),state.F_T_EE,state.EE_T_K);
            const Vector6 twist=Eigen::Map<const Matrix67>(raw.data())*max_q_velocity;
            max_linear_speed=std::max(max_linear_speed,twist.head<3>().norm());
            max_angular_speed=std::max(max_angular_speed,twist.tail<3>().norm());
            require(twist.head<3>().norm()<.9*linear_speed(limits) &&
                    twist.tail<3>().norm()<.9*angular_speed(limits),
                    "Planned velocity leaves insufficient margin below Cartesian speed guard");
        }
        estimate+=(q-previous).cwiseAbs().maxCoeff()/speed+(limits.finite_rt_axis ? .1 : .3);
        previous=q;from=to;from_rotation=goal.block<3,3>(0,0);++index;
    }
    return {{"motion_started",false},{"points",index},{"estimated_minimum_seconds",estimate},
            {"predicted_max_lateral_mm",max_lateral*1000},{"predicted_max_angle_rad",max_angle},
            {"predicted_max_orientation_from_original_rad",max_original_angle},
            {"selected_joint_velocity_rad_s",speed},
            {"predicted_max_linear_speed_m_s",max_linear_speed},{"predicted_max_angular_speed_rad_s",max_angular_speed}};
}

Json run(franka::Robot& robot, const franka::Model& model, const Limits& limits,
         const Json& plan, const std::filesystem::path& dir) {
    require(!std::filesystem::exists(dir/"attempted.json"), "Already attempted; no automatic retry");
    const auto origin=transform(plan.at("origin").get<Pose>());
    const auto start=transform(plan.at("start").get<Pose>());
    const double speed=plan.at("joint_velocity_rad_s");
    auto state=robot.readOnce();check(plan,model,state,limits);
    save(dir/"attempted.json",{{"started_monotonic_ns",now_ns()}});
    // Dedicated models keep logger gravity-cache mutation out of monitoring.
    auto logging_model=robot.loadModel(), unloaded_model=robot.loadModel();
    Recorder recorder(dir/"states.jsonl",logging_model,unloaded_model,
                      limits.audit.at("diagnostic_gravity_base_m_s2").get<std::array<double,3>>(),
                      plan.at("segments"));
    std::unique_ptr<franka::ActiveControlBase> active;
    std::unique_ptr<Watchdog> watchdog;
    Json completed=Json::array();
    std::string error;
    size_t index=0, sent=0;
    auto received=now_ns(), last_read=received, last_progress=received, last_log=0LL;
    auto robot_time=state.time.toMSec();
    const auto began=received;
    Eigen::Vector3d from=start.block<3,1>(0,3);
    Eigen::Matrix3d from_rotation=start.block<3,3>(0,0);
    try {
        save(dir/"collision.json",configure_collision(robot,limits));
        active=robot.startAsyncJointPositionControl(
            research_interface::robot::Move::ControllerMode::kJointImpedance,
            std::vector<double>(7,speed));
        watchdog=std::make_unique<Watchdog>([&robot]{robot.stop();});
        last_read=last_progress=now_ns();
        for (const auto& item : plan.at("points")) {
            const auto target=item.at("q").get<Joint>();
            const auto goal=transform(item.at("pose").get<Pose>());
            const size_t segment=item.at("segment");
            const Eigen::Vector3d to=goal.block<3,1>(0,3);
            const double timeout=20.+(Eigen::Map<const Vector7>(target.data())-
                Eigen::Map<const Vector7>(state.q_d.data())).cwiseAbs().maxCoeff()/speed*2.;
            const auto started=now_ns();
            active->writeOnce(franka::JointPositions(target));++sent;
            long long settled_since=0;
            std::deque<std::pair<double,Eigen::Matrix4d>> speed_window;
            while (true) {
                state=active->readOnce().first;received=now_ns();
                const auto gap=received-last_read;last_read=received;
                if(state.time.toMSec()>robot_time) {
                    robot_time=state.time.toMSec();last_progress=received;watchdog->state_ns=received;
                }
                require(!interrupted && !watchdog->tripped,"Interrupted/watchdog stopped");
                require(!recorder.failed,"State writer failed");
                require(gap<=40000000 && received-last_progress<=40000000,
                        "Native state update exceeded 40 ms");
                limits.state(state,origin);
                const auto current=transform(state.O_T_EE);
                const bool starting=startup_window(index,received-started);
                if(index==0) {
                    require((current.block<3,1>(0,3)-start.block<3,1>(0,3)).norm()<.0005,
                            "Startup take-up exceeds 0.5 mm");
                    require(Eigen::AngleAxisd(start.block<3,3>(0,0).transpose()*current.block<3,3>(0,0)).angle()<.002,
                            "Startup take-up exceeds 0.002 rad");
                }
                require(corridor(current.block<3,1>(0,3),from,to)<.0012,"Measured path left 1.2 mm corridor");
                require(rotation_corridor(current.block<3,3>(0,0),from_rotation,goal.block<3,3>(0,0))<.005,
                        "Measured orientation left planned corridor");
                require((Eigen::Map<const Vector7>(state.q_d.data())-Eigen::Map<const Vector7>(state.q.data())).cwiseAbs().maxCoeff()<limits.tracking,
                        "Servo tracking error");
                const auto jac=model.zeroJacobian(franka::Frame::kEndEffector,state);
                const Vector6 twist=Eigen::Map<const Matrix67>(jac.data())*Eigen::Map<const Vector7>(state.dq_d.data());
                require(twist.head<3>().norm()<linear_speed(limits) &&
                        twist.tail<3>().norm()<angular_speed(limits),"Desired Cartesian speed limit");
                if(limits.finite_rt_axis) {
                    require(Eigen::Map<const Vector7>(state.dq.data()).cwiseAbs().maxCoeff()<.15 &&
                            Eigen::Map<const Vector7>(state.dq_d.data()).cwiseAbs().maxCoeff()<.15,
                            "Measured/desired joint speed exceeds 0.15 rad/s");
                    require(Eigen::Map<const Vector7>(state.ddq_d.data()).cwiseAbs().maxCoeff()<=10.01,
                            "Desired acceleration exceeds FR3 10 rad/s^2 limit");
                }
                speed_window.emplace_back(state.time.toMSec()/1000.,current);
                while(speed_window.size()>2 && speed_window.back().first-speed_window[1].first>=.05) speed_window.pop_front();
                const double dt=speed_window.back().first-speed_window.front().first;
                if(dt>=.05) {
                    const auto& old=speed_window.front().second;
                    const double linear=(current.block<3,1>(0,3)-old.block<3,1>(0,3)).norm()/dt;
                    const double angular=Eigen::AngleAxisd(old.block<3,3>(0,0).transpose()*current.block<3,3>(0,0)).angle()/dt;
                    require(linear<(starting ? .01 : linear_speed(limits)) &&
                            angular<(starting ? .02 : (limits.finite_rt_axis ? .05 : MEASURED_ANGULAR_SPEED)),
                            "Measured Cartesian speed limit: linear_m_s="+std::to_string(linear)+
                            ", angular_rad_s="+std::to_string(angular));
                }
                // Heartbeat certifies guard-loop progress; it does not retransmit a motion target.
                watchdog->command_ns=received;
                if(received-last_log>=10000000) {
                    require(recorder.queue.push({state,received,gap,0,(received-began)/1e9,segment,index,target}),
                            "State recording queue full");last_log=received;
                }
                const bool at_target=(Eigen::Map<const Vector7>(target.data())-
                    Eigen::Map<const Vector7>(state.q_d.data())).norm()<.0001 &&
                    (current.block<3,1>(0,3)-to).norm()<.0003 &&
                    Eigen::Map<const Vector7>(state.dq_d.data()).norm()<.0001 &&
                    Eigen::Map<const Vector7>(state.dq.data()).norm()<.005;
                if(state.robot_mode==franka::RobotMode::kIdle)
                    require(received-started<100000000 || at_target,"Unexpected Idle before target");
                if(at_target) {if(!settled_since) settled_since=received;}
                else settled_since=0;
                const bool segment_end=index && index==plan.at("segments").at(segment).at("end_index").get<size_t>();
                const long long settle_ns=!index ? 5000000000LL :
                    (limits.finite_rt_axis && !segment_end ? 100000000LL : 250000000LL);
                if(settled_since && received-settled_since>settle_ns) break;
                require((received-started)/1e9<timeout,"Waypoint timeout; no retry");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if(index==0 || index==plan.at("segments").at(segment).at("end_index").get<size_t>()) {
                const double e=(transform(state.O_T_EE).block<3,1>(0,3)-to).norm()*1000;
                completed.push_back({{"name",plan.at("segments").at(segment).at("name")},
                    {"error_mm",e},{"O_T_EE",state.O_T_EE},{"q",state.q}});
                std::cout<<"DONE "<<plan.at("segments").at(segment).at("name").get<std::string>()
                         <<", endpoint error "<<e<<" mm\n"<<std::flush;
            }
            from=to;from_rotation=goal.block<3,3>(0,0);++index;
        }
    } catch(const std::exception& e) {error=e.what();}
    if(active) {try{robot.stop();}catch(const std::exception& e){error+="; stop: "+std::string(e.what());}}
    watchdog.reset();active.reset();recorder.close();
    if(recorder.failed) error+="; writer: "+recorder.error;
    if(!error.empty()) {
        auto fault=state_json(state,model,received);fault["error"]=error;fault["waypoint_index"]=index;
        save(dir/"fault-state.json",fault);
    }
    save(dir/"completed.json",completed);
    const auto after=robot.readOnce();save(dir/"after.json",state_json(after,model,now_ns()));
    return {{"ok",error.empty() && index==plan.at("points").size() && after.robot_mode==franka::RobotMode::kIdle &&
                  !static_cast<bool>(after.current_errors)},
            {"error",error},{"completed_waypoints",index},{"sent_targets",sent},
            {"recorded_samples",recorder.written.load()},{"completed",completed},
            {"final_error_mm",(transform(after.O_T_EE).block<3,1>(0,3)-origin.block<3,1>(0,3)).norm()*1000}};
}
}  // namespace axis_waypoints

#ifndef AXIS_WAYPOINTS_NO_MAIN
int main(int argc,char** argv) {
    using namespace axis_waypoints;
    std::signal(SIGINT,signal_handler);std::signal(SIGTERM,signal_handler);
    try {
        require(argc==3,"Use --draft|--plan|--check|--execute DIR");
        const std::string mode=argv[1];const std::filesystem::path dir=argv[2];
        require(mode=="--draft" || mode=="--plan" || mode=="--check" || mode=="--execute","Unknown mode");
        const Limits limits(read_json(dir/"limits.json"));
        require(mode!="--execute" || !limits.finite_rt_axis,
                "Fast axis motion requires fr3_axis_buffered; variable-rate execution is disabled");
        if(mode=="--draft") {
            require(!std::filesystem::exists(dir/"plan.json"),"Refusing to replace plan");
            const auto snapshot=read_json(dir/"before.json");
            auto state=planning_snapshot(snapshot);
            // Emergency stop may retain a stale desired hold target. A draft
            // uses measured joints for geometry only and cannot be executed.
            state.q_d=state.q;
            const auto description=snapshot.at("model_description").get<std::string>();
            limits.deployment_model(snapshot.at("server_version"),description);
            const franka::Model model(description);
            auto plan=make_plan(state,description,model,limits,read_json(dir/"origin.json"));
            auto report=check(plan,model,state,limits);
            plan["draft_from_recorded_state"]=true;
            plan["recorded_robot_mode"]=snapshot.at("robot_mode");
            plan["draft_assumption"]="Measured joints as initial hold; regenerate live plan after Idle";
            report["validation_scope"]="Offline geometry only; fresh live Idle check required";
            report["execution_ready"]=false;
            save(dir/"plan.json",plan);save(dir/"plan-check.json",report);
            std::cout<<report.dump(2)<<'\n';return 0;
        }
        if(mode=="--execute") {
            std::ifstream realtime_file("/sys/kernel/realtime");std::string enabled;
            realtime_file>>enabled;require(enabled=="1","Execution requires a PREEMPT_RT kernel");
        }
        const char* host=std::getenv("FR3_ROBOT_HOST");require(host && *host,"Need robot host");
        const auto realtime=mode=="--execute" ? franka::RealtimeConfig::kEnforce
                                              : franka::RealtimeConfig::kIgnore;
        franka::Robot robot(host,realtime);auto model=robot.loadModel();
        limits.deployment_model(robot.serverVersion(),robot.getRobotModel());
        if(mode=="--plan") {
            require(!std::filesystem::exists(dir/"plan.json"),"Refusing to replace plan");
            const auto plan=make_plan(robot.readOnce(),robot.getRobotModel(),model,limits,read_json(dir/"origin.json"));
            const auto report=check(plan,model,robot.readOnce(),limits);
            save(dir/"plan.json",plan);save(dir/"plan-check.json",report);
            std::cout<<report.dump(2)<<'\n';return 0;
        }
        const auto plan=read_json(dir/"plan.json");
        require(!plan.value("draft_from_recorded_state",false),
                "Offline draft cannot execute; generate a fresh --plan after Idle");
        require(plan.at("model_description")==robot.getRobotModel(),"Robot model changed");
        const auto checked=check(plan,model,robot.readOnce(),limits);
        if(mode=="--check"){std::cout<<checked.dump(2)<<'\n';return 0;}
        const auto report=run(robot,model,limits,plan,dir);
        save(dir/"report.json",report);std::cout<<report.dump(2)<<'\n';
        return report.at("ok").get<bool>() ? 0 : 1;
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
#endif
