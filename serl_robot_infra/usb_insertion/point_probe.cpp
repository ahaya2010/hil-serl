// One finite, reviewed B-arm waypoint. No automatic restart, recovery or collision writes.
#define main bridge_main_not_used
#include "native_bridge.cpp"
#undef main
#include <franka/async_control/async_position_control_handler.hpp>

std::array<double,7> joints(const Vector7& q) {
    std::array<double,7> a{};Eigen::Map<Vector7>(a.data())=q;return a;
}
Json read_json(const char* path) {std::ifstream f(path);require(bool(f),"Cannot open JSON");Json j;f>>j;return j;}
struct PoseSpeedCheck {
    std::deque<std::pair<double,Eigen::Matrix4d>> samples;
    void update(double seconds,const Eigen::Matrix4d& pose) {
        samples.emplace_back(seconds,pose);
        while(samples.size()>2 && seconds-samples[1].first>=.05)samples.pop_front();
        const double dt=seconds-samples.front().first;
        if(dt>=.05) {
            require(dt<=.08,"Stale pose speed window");
            const auto& before=samples.front().second;
            const double linear=(pose.block<3,1>(0,3)-before.block<3,1>(0,3)).norm()/dt;
            const double angular=Eigen::AngleAxisd(before.block<3,3>(0,0).transpose()*pose.block<3,3>(0,0)).angle()/dt;
            require(linear<.005 && angular<.005,"Measured pose speed limit");
        }
    }
};
Json plan_point(const Json& s,const Eigen::Vector3d& delta) {
    const double distance=delta.norm();
    require(distance>=.001 && distance<=.030001,"Point distance must be 1–30 mm");
    franka::Model model(s.at("model_description").get<std::string>());
    const auto f=s.at("F_T_EE").get<std::array<double,16>>();
    const auto k=s.at("EE_T_K").get<std::array<double,16>>();
    const Vector7 start=vector<7>(s.at("q_d"));
    const auto fk=[&](const Vector7& q){return transform(model.pose(franka::Frame::kEndEffector,joints(q),f,k));};
    const Eigen::Matrix4d initial=fk(start);
    Eigen::Matrix4d target=initial;target.block<3,1>(0,3)+=delta;
    Vector7 q=start;
    for(int n=0;n<1000;++n) {
        auto pose=fk(q);Vector6 error;
        error.head<3>()=target.block<3,1>(0,3)-pose.block<3,1>(0,3);
        Eigen::AngleAxisd aa(target.block<3,3>(0,0)*pose.block<3,3>(0,0).transpose());
        error.tail<3>()=aa.axis()*aa.angle();
        if(error.norm()<1e-8)break;
        auto raw=model.zeroJacobian(franka::Frame::kEndEffector,joints(q),f,k);
        const Matrix67 jac=Eigen::Map<const Matrix67>(raw.data());
        Vector7 dq=jac.transpose()*(jac*jac.transpose()+1e-7*Eigen::Matrix<double,6,6>::Identity()).ldlt().solve(error);
        q+=dq*std::min(1.,.001/std::max(1e-12,dq.cwiseAbs().maxCoeff()));
    }
    require((fk(q)-target).norm()<1e-6,"IK did not converge");
    require((q-start).cwiseAbs().maxCoeff()<.15,"Point joint excursion too large");
    double max_lateral=0,max_angle=0;
    Json path=Json::array();const Eigen::Vector3d up=delta/distance;
    for(int n=0;n<=200;++n) {
        const Vector7 waypoint=start+(q-start)*(n/200.);
        const auto pose=fk(waypoint);const Eigen::Vector3d diff=pose.block<3,1>(0,3)-initial.block<3,1>(0,3);
        const double along=diff.dot(up),lateral=(diff-along*up).norm();
        const double angle=Eigen::AngleAxisd(initial.block<3,3>(0,0).transpose()*pose.block<3,3>(0,0)).angle();
        require(along>=-.0001 && along<=distance+.0001 && lateral<=.001 && angle<=.005,
                "Predicted path departs from reviewed vertical corridor");
        max_lateral=std::max(max_lateral,lateral);max_angle=std::max(max_angle,angle);
        path.push_back({{"q",joints(waypoint)},{"along_m",along},{"lateral_m",lateral},{"angle_rad",angle}});
    }
    return {{"q_start",joints(start)},{"q_goal",joints(q)},{"delta_base_m",{delta[0],delta[1],delta[2]}},
            {"start_pose",s.at("O_T_EE")},{"model_description",s.at("model_description")},
            {"predicted_max_lateral_m",max_lateral},{"predicted_max_angle_rad",max_angle},
            {"maximum_joint_velocity_rad_s",.0015},{"path",path},{"reviewed",false}};
}
#ifndef FRANKA_POINT_TEST
int main(int argc,char** argv) {
    std::signal(SIGINT,signal_handler);std::signal(SIGTERM,signal_handler);
    try {
        require(argc>=2,"Use --plan SNAPSHOT DX DY DZ or --execute FD LIMITS PLAN");
        if(std::string(argv[1])=="--plan") {
            require(argc==6,"Invalid plan arguments");
            const Eigen::Vector3d delta(std::stod(argv[3]),std::stod(argv[4]),std::stod(argv[5]));
            std::cout<<plan_point(read_json(argv[2]),delta).dump(2)<<'\n';return 0;
        }
        require(std::string(argv[1])=="--execute" && argc==5,"Invalid execute arguments");
        const int fd=std::stoi(argv[2]);require(fd>=3,"Invalid IPC");
        Limits limits(read_json(argv[3]));const Json plan=read_json(argv[4]);
        require(plan.at("reviewed").get<bool>(),"Point plan needs review");
        require(limits.collision_profile=="preserve","Point probe cannot change collision behavior");
        const Vector7 target=vector<7>(plan.at("q_goal")),startq=vector<7>(plan.at("q_start"));
        const Eigen::Vector3d delta=vector<3>(plan.at("delta_base_m"));const double distance=delta.norm();
        require(distance>=.001 && distance<=.030001,"Invalid point distance");
        const Eigen::Vector3d up=delta/distance;
        const auto expected_values=vector<16>(plan.at("start_pose"));
        const Eigen::Matrix4d expected=Eigen::Map<const Eigen::Matrix4d>(expected_values.data());
        const double velocity=positive(plan,"maximum_joint_velocity_rad_s",.0015);
        const char* host=std::getenv("FR3_ROBOT_HOST");require(host && *host,"Missing robot host");
        auto owner=std::make_shared<franka::Robot>(host,franka::RealtimeConfig::kIgnore);auto& robot=*owner;
        auto model=robot.loadModel();auto state=robot.readOnce();
        limits.deployment_model(robot.serverVersion(),robot.getRobotModel());
        require(robot.getRobotModel()==plan.at("model_description"),"Point model changed");
        const Eigen::Matrix4d initial=transform(state.O_T_EE);
        limits.state(state,initial);
        require(state.robot_mode==franka::RobotMode::kIdle,"Point requires Idle");
        require((initial-expected).norm()<.0005 && (holding_reference(state)-startq).norm()<.0002,
                "Robot moved after point planning");
        require(Eigen::Map<const Vector7>(state.dq.data()).norm()<.01,"Robot not stationary");
        require((target.array()>=limits.qlow.array()).all() && (target.array()<=limits.qhigh.array()).all(),"Goal joint limits");
        const Eigen::Vector3d origin=initial.block<3,1>(0,3),goal=origin+delta;
        send_json(fd,{{"type","prepared"}});
        char buffer[8192];const auto n=recv(fd,buffer,sizeof(buffer),0);require(n>0,"Missing initial heartbeat");
        auto c=parse_command(Json::parse(buffer,buffer+n),-1,now_ns());
        require(!c.enabled && c.action.isZero(),"Heartbeat must not contain a motion action");
        long long seq=c.sequence,last_output=0;bool done=false;
        franka::AsyncPositionControlHandler::Configuration cfg;cfg.maximum_joint_velocities=std::vector<double>(7,velocity);cfg.goal_tolerance=.0001;
        auto configured=franka::AsyncPositionControlHandler::configure(owner,cfg);
        require(configured.handler && !configured.error_message,configured.error_message.value_or("Configuration failed"));
        auto handler=configured.handler;
        Watchdog watchdog([&robot]{robot.stop();});watchdog.command_ns=c.sent;
        const auto started=now_ns();
        try {
            auto result=handler->setJointPositionTarget({joints(target)});
            require(result.was_successful && !result.error_message,result.error_message.value_or("Target rejected"));
            const double timeout=std::min(90.,(target-startq).cwiseAbs().maxCoeff()/velocity+12.);
            PoseSpeedCheck speed_check;
            while(!done) {
                state=robot.readOnce();const auto now=now_ns();watchdog.state_ns=now;
                require(!interrupted && !watchdog.tripped,"Point interrupted/watchdog stopped");
                limits.state(state,initial);
                const auto current=transform(state.O_T_EE);const Eigen::Vector3d offset=current.block<3,1>(0,3)-origin;
                const double along=offset.dot(up),lateral=(offset-along*up).norm();
                require(along>=-.0005 && along<=distance+.0005 && lateral<.0012,"Measured path left vertical corridor");
                require(Eigen::AngleAxisd(initial.block<3,3>(0,0).transpose()*current.block<3,3>(0,0)).angle()<.005,
                        "Orientation changed during point move");
                const auto jac=model.zeroJacobian(franka::Frame::kEndEffector,state);
                const Vector6 twist=Eigen::Map<const Matrix67>(jac.data())*Eigen::Map<const Vector7>(state.dq_d.data());
                require(twist.head<3>().norm()<.005 && twist.tail<3>().norm()<.005,"Controller desired speed limit");
                speed_check.update(state.time.toMSec()/1000.,current);
                require((Eigen::Map<const Vector7>(state.q_d.data())-Eigen::Map<const Vector7>(state.q.data())).cwiseAbs().maxCoeff()<.03,
                        "Servo tracking limit");
                const auto feedback=handler->getTargetFeedback(state);
                require(!feedback.error_message && feedback.status!=franka::TargetStatus::kAborted,
                        feedback.error_message.value_or("Point target aborted"));
                if(state.robot_mode==franka::RobotMode::kIdle) {
                    require((now-started)<100000000 || (target-Eigen::Map<const Vector7>(state.q_d.data())).norm()<.0002,
                            "Idle before point target; no automatic restart");
                }
                if((target-Eigen::Map<const Vector7>(state.q_d.data())).norm()<.0001 &&
                   (current.block<3,1>(0,3)-goal).norm()<.0003 && Eigen::Map<const Vector7>(state.dq.data()).norm()<.005)
                    done=true;
                require((now-started)/1e9<timeout,"Point timeout; no automatic retry");
                for(int i=0;i<32;++i) {
                    const auto size=recv(fd,buffer,sizeof(buffer),MSG_DONTWAIT);
                    if(size<0 && (errno==EAGAIN || errno==EWOULDBLOCK))break;
                    require(size>0 && size<static_cast<ssize_t>(sizeof(buffer)),"Heartbeat disconnected");
                    const auto packet=Json::parse(buffer,buffer+size);
                    require(!packet.value("stop",false),"Operator stopped point");
                    auto heartbeat=parse_command(packet,seq,now_ns());seq=heartbeat.sequence;
                    require(!heartbeat.enabled && heartbeat.action.isZero(),"Unexpected point motion action");
                    watchdog.command_ns=heartbeat.sent;
                }
                if(now-last_output>10000000) {send_json(fd,state_json(state,model,now));last_output=now;}
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            robot.stop();watchdog.done=true;
            send_json(fd,{{"type","completed"},{"target_reached",true},{"state",state_json(state,model,now_ns())}});
        } catch(...) {
            try {robot.stop();}catch(...) {}watchdog.done=true;
            try {auto fault=state_json(state,model,now_ns());fault["type"]="fault_state";std::cerr<<fault.dump()<<'\n';}catch(...) {}
            throw;
        }
        handler.reset();return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
#endif
