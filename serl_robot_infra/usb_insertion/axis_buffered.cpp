// Precompute all 1 kHz joint samples. No IK, interpolation or disk I/O in control.
#define AXIS_WAYPOINTS_NO_MAIN
#include "axis_waypoints.cpp"
#include <sys/mman.h>
#include <sched.h>

namespace axis_buffered {
using namespace axis_waypoints;
struct Block {
    std::vector<Joint> samples;
    Eigen::Matrix4d from,goal;
    size_t segment{};
    bool segment_end{};
    double duration{};
    std::vector<Pose> tcp_samples{};
};

constexpr const char* CARTESIAN_QUINTIC="cartesian-quintic-leg-v1";

// Fixed-iteration, high-accuracy IK avoids the quantized steps caused by an
// early-exit tolerance when solving densely spaced Cartesian samples.
Vector7 dense_ik(const franka::Model& model,const franka::RobotState& state,
                 const Eigen::Matrix4d& goal,Vector7 q,const Limits& limits) {
    for(int iteration=0;iteration<4;++iteration) {
        const auto fk=transform(model.pose(franka::Frame::kEndEffector,joints(q),state.F_T_EE,state.EE_T_K));
        Vector6 error;
        error.head<3>()=goal.block<3,1>(0,3)-fk.block<3,1>(0,3);
        const Eigen::AngleAxisd angle(goal.block<3,3>(0,0)*fk.block<3,3>(0,0).transpose());
        error.tail<3>()=angle.axis()*angle.angle();
        const auto raw=model.zeroJacobian(franka::Frame::kEndEffector,joints(q),state.F_T_EE,state.EE_T_K);
        const Matrix67 jac=Eigen::Map<const Matrix67>(raw.data());
        const Vector7 delta=jac.transpose()*(jac*jac.transpose()+
            1e-12*Eigen::Matrix<double,6,6>::Identity()).ldlt().solve(error);
        require(delta.allFinite() && delta.cwiseAbs().maxCoeff()<.002,"Dense IK step limit");
        q+=delta;
    }
    require(q.allFinite() && (q.array()>=limits.qlow.array()).all() &&
            (q.array()<=limits.qhigh.array()).all(),"Dense IK joint limit");
    const auto fk=transform(model.pose(franka::Frame::kEndEffector,joints(q),state.F_T_EE,state.EE_T_K));
    require((fk.block<3,1>(0,3)-goal.block<3,1>(0,3)).norm()<1e-10 &&
            Eigen::AngleAxisd(goal.block<3,3>(0,0)*fk.block<3,3>(0,0).transpose()).angle()<1e-10,
            "Dense Cartesian IK did not converge");
    return q;
}

struct Derivatives {double velocity{},acceleration{},jerk{};};
Derivatives derivatives(const Block& block) {
    Derivatives result;
    Vector7 previous_v=Vector7::Zero(),previous_a=Vector7::Zero();
    // Include transition into the endpoint hold, not just the moving samples.
    for(size_t n=1;n<block.samples.size()+3;++n) {
        const auto& q=block.samples[std::min(n,block.samples.size()-1)];
        const auto& previous=block.samples[std::min(n-1,block.samples.size()-1)];
        const Vector7 v=(Eigen::Map<const Vector7>(q.data())-
                         Eigen::Map<const Vector7>(previous.data()))/.001;
        const Vector7 a=(v-previous_v)/.001,j=(a-previous_a)/.001;
        result.velocity=std::max(result.velocity,v.cwiseAbs().maxCoeff());
        result.acceleration=std::max(result.acceleration,a.cwiseAbs().maxCoeff());
        result.jerk=std::max(result.jerk,j.cwiseAbs().maxCoeff());
        previous_v=v;previous_a=a;
    }
    return result;
}

std::vector<Block> build_cartesian_buffer(const Json& plan,const franka::Model& model,
        const franka::RobotState& state,const Limits& limits,bool hold_only=false) {
    require(plan.at("trajectory")==CARTESIAN_QUINTIC,"Unknown Cartesian trajectory");
    const auto origin=transform(plan.at("origin").get<Pose>());
    Joint previous=plan.at("start_q_d").get<Joint>();
    auto from=transform(model.pose(franka::Frame::kEndEffector,previous,state.F_T_EE,state.EE_T_K));
    std::vector<Block> result;
    result.push_back({{previous},from,from,0,true,0.,{pose_array(from)}});
    if(hold_only) return result;
    size_t total=1;
    for(size_t segment=1;segment<plan.at("segments").size();++segment) {
        auto goal=transform(plan.at("segments").at(segment).at("goal").get<Pose>());
        // Recorded transforms have float roundoff; use a true rotation for IK.
        goal.block<3,3>(0,0)=Eigen::Quaterniond(goal.block<3,3>(0,0)).normalized().toRotationMatrix();
        const double distance=(goal.block<3,1>(0,3)-from.block<3,1>(0,3)).norm();
        const double angle=Eigen::AngleAxisd(from.block<3,3>(0,0).transpose()*goal.block<3,3>(0,0)).angle();
        // Whole-leg quintic: <=40 mm/s, <=50 mm/s² and <=0.04 rad/s.
        double duration=std::max({2.5,1.875*distance/.04,std::sqrt(5.773503*distance/.05),
                                 1.875*angle/.04});
        bool valid=false;
        for(int attempt=0;attempt<5;++attempt) {
            const size_t steps=static_cast<size_t>(std::ceil(duration/.001));
            require(steps<=30000 && total+steps+1<=300000,"Cartesian buffer too large");
            Block block{{previous},from,goal,segment,true,steps*.001,{pose_array(from)}};
            Vector7 q=Eigen::Map<const Vector7>(previous.data());
            block.samples.reserve(steps+1);block.tcp_samples.reserve(steps+1);
            for(size_t n=1;n<=steps;++n) {
                const auto target=leg_pose(from,goal,smooth(double(n)/steps));
                limits.pose(target,origin);
                q=dense_ik(model,state,target,q,limits);
                block.samples.push_back(joints(q));block.tcp_samples.push_back(pose_array(target));
            }
            const auto d=derivatives(block);
            const double scale=std::max({1.,d.velocity/.095,std::sqrt(d.acceleration/.8),
                                         std::cbrt(d.jerk/40.)});
            if(scale<=1.) {
                total+=block.samples.size();previous=block.samples.back();from=goal;
                result.push_back(std::move(block));valid=true;break;
            }
            duration=block.duration*scale*1.03;
        }
        require(valid,"Cannot satisfy Cartesian buffer derivative limits");
    }
    return result;
}

std::vector<Block> build_buffer(const Json& plan,bool hold_only=false) {
    std::vector<Block> result;
    Joint previous=plan.at("start_q_d").get<Joint>();
    auto from=transform(plan.at("start").get<Pose>());
    const double velocity=plan.at("joint_velocity_rad_s");
    require(velocity>0 && velocity<=.10,"Invalid buffered joint speed");
    size_t i=0,total=0;
    for(const auto& point:plan.at("points")) {
        if(hold_only && i) break;
        const Joint target=point.at("q").get<Joint>();
        const Vector7 delta=Eigen::Map<const Vector7>(target.data())-
                            Eigen::Map<const Vector7>(previous.data());
        const double excursion=delta.cwiseAbs().maxCoeff();
        const double duration=i ? std::max({.12,1.875*excursion/velocity,
            std::sqrt(5.773503*excursion/1.),std::cbrt(60.*excursion/50.)}) : 0.;
        const size_t steps=static_cast<size_t>(std::ceil(duration/.001));
        Block block{{},from,transform(point.at("pose").get<Pose>()),point.at("segment"),
            i==0 || i==plan.at("segments").at(point.at("segment").get<size_t>()).at("end_index").get<size_t>(),
            steps*.001};
        block.samples.reserve(steps+1);
        for(size_t n=0;n<=steps;++n) {
            const double fraction=steps ? smooth(double(n)/steps) : 1.;
            require(fraction>=-1e-12 && fraction<=1.+1e-12,"Non-monotonic interpolation");
            block.samples.push_back(joints(Eigen::Map<const Vector7>(previous.data())+delta*fraction));
        }
        require((Eigen::Map<const Vector7>(block.samples.back().data())-
                 Eigen::Map<const Vector7>(target.data())).norm()<1e-12,"Buffer endpoint mismatch");
        total+=block.samples.size();require(total<=300000,"Buffer too large");
        result.push_back(std::move(block));previous=target;from=result.back().goal;++i;
    }
    return result;
}

Json save_buffer(const std::vector<Block>& buffer,const std::filesystem::path& dir) {
    std::ofstream output(dir/"stream-plan.jsonl");output.exceptions(std::ios::failbit|std::ios::badbit);
    size_t count=0;double duration=0,max_dq=0,max_ddq=0,max_jerk=0;
    for(size_t i=0;i<buffer.size();++i) {
        const auto& block=buffer[i];
        const auto d=derivatives(block);
        max_dq=std::max(max_dq,d.velocity);max_ddq=std::max(max_ddq,d.acceleration);
        max_jerk=std::max(max_jerk,d.jerk);
        for(size_t n=0;n<block.samples.size();++n) {
            const auto& q=block.samples[n];
            Json sample={{"waypoint",i},{"segment",block.segment},{"t_in_block_s",n*.001},{"q",q}};
            if(!block.tcp_samples.empty()) sample["O_T_EE_target"]=block.tcp_samples.at(n);
            output<<sample.dump()<<'\n';
            ++count;
        }
        duration+=block.duration+(i ? (block.segment_end ? .25 : .1) : 5.);
    }
    require(max_dq<=.10001 && max_ddq<=1.01 && max_jerk<=50.1,"Buffered derivative limit");
    Json report={{"control","synchronous 1 kHz joint positions"},{"precomputed_samples",count},
        {"minimum_duration_s",duration},{"max_joint_velocity_rad_s",max_dq},
        {"max_joint_acceleration_rad_s2",max_ddq},{"max_joint_jerk_rad_s3",max_jerk},
        {"all_samples_generated_before_control",true},{"online_ik",false}};
    if(!buffer.front().tcp_samples.empty()) {
        report["trajectory"]=CARTESIAN_QUINTIC;
        report["polynomial"]="p(u)=p0+(p1-p0)*(10*u^3-15*u^4+6*u^5)";
        report["blocks"]=buffer.size();report["intermediate_waypoint_stops"]=false;
        report["legs"]=Json::array();
        for(const auto& b:buffer) report["legs"].push_back({{"segment",b.segment},{"duration_s",b.duration}});
    }
    save(dir/"stream-check.json",report);return report;
}

Json run_buffered(franka::Robot& robot,const franka::Model& model,const Limits& limits,
                  const Json& plan,const std::filesystem::path& dir,bool hold_only) {
    require(!std::filesystem::exists(dir/"attempted.json"),"Already attempted");
    auto state=robot.readOnce();check(plan,model,state,limits);
    const auto buffer=build_cartesian_buffer(plan,model,state,limits,hold_only);
    const auto buffer_report=save_buffer(buffer,dir);
    save(dir/"attempted.json",{{"started_monotonic_ns",now_ns()},{"hold_only",hold_only},
                             {"control","synchronous_buffered_1khz"}});
    auto logger_model=robot.loadModel(),unloaded=robot.loadModel();
    Recorder recorder(dir/"states.jsonl",logger_model,unloaded,
        limits.audit.at("diagnostic_gravity_base_m_s2").get<std::array<double,3>>(),plan.at("segments"));
    const auto origin=transform(plan.at("origin").get<Pose>());
    const auto start=transform(plan.at("start").get<Pose>());
    std::array<franka::RobotState,13> endpoint_states{};
    std::array<bool,13> endpoint_done{};
    struct SpeedSample {uint64_t time{};Eigen::Matrix4d pose=Eigen::Matrix4d::Identity();};
    std::array<SpeedSample,64> window{};
    size_t window_count=0,index=0,frame=0,sent=0;
    uint64_t began_robot=0,block_began=0,settled=0;
    long long received=now_ns(),previous_received=0,last_log=0;
    Joint previous_command=plan.at("start_q_d").get<Joint>();
    std::string error;
    const int old_policy=sched_getscheduler(0);sched_param old_parameter{};
    require(sched_getparam(0,&old_parameter)==0,"Cannot read scheduler policy");
    std::unique_ptr<Watchdog> watchdog;
    try {
        save(dir/"collision.json",configure_collision(robot,limits));
        watchdog=std::make_unique<Watchdog>([&robot]{robot.stop();});
        require(mlockall(MCL_CURRENT)==0,"Cannot lock prepared buffers");
        sched_param parameter{};parameter.sched_priority=80;
        require(sched_setscheduler(0,SCHED_FIFO,&parameter)==0,"Cannot enable FIFO 80");
        robot.control([&](const franka::RobotState& current_state,franka::Duration period) {
            state=current_state;received=now_ns();
            const auto clock=state.time.toMSec(),advance=period.toMSec();
            if(!began_robot) {began_robot=block_began=clock;}
            const auto gap=previous_received ? received-previous_received : 0;previous_received=received;
            require(!interrupted && !watchdog->tripped && !recorder.failed,"Interrupted/watchdog/logger stopped");
            require(advance<=2 && gap<=4000000,"Synchronous feedback exceeded 2 ms robot / 4 ms host gap");
            limits.state(state,origin);
            const auto& block=buffer[index];
            const auto pose=transform(state.O_T_EE);
            require(corridor(pose.block<3,1>(0,3),block.from.block<3,1>(0,3),block.goal.block<3,1>(0,3))<.0012,
                    "Measured position left 1.2 mm corridor");
            require(rotation_corridor(pose.block<3,3>(0,0),block.from.block<3,3>(0,0),block.goal.block<3,3>(0,0))<.005,
                    "Measured rotation left 0.005 rad corridor");
            require((Eigen::Map<const Vector7>(state.q.data())-
                     Eigen::Map<const Vector7>(state.q_d.data())).cwiseAbs().maxCoeff()<.01,"Servo tracking error");
            require((Eigen::Map<const Vector7>(state.q_d.data())-
                     Eigen::Map<const Vector7>(previous_command.data())).cwiseAbs().maxCoeff()<.002,
                    "Controller reference diverged from buffered command");
            require(Eigen::Map<const Vector7>(state.dq.data()).cwiseAbs().maxCoeff()<.15 &&
                    Eigen::Map<const Vector7>(state.dq_d.data()).cwiseAbs().maxCoeff()<.15,"Joint speed limit");
            require(Eigen::Map<const Vector7>(state.ddq_d.data()).cwiseAbs().maxCoeff()<10.01,"Joint acceleration limit");
            if(index==0) {
                require((pose.block<3,1>(0,3)-start.block<3,1>(0,3)).norm()<.0005,"Startup displacement");
                require(Eigen::AngleAxisd(start.block<3,3>(0,0).transpose()*pose.block<3,3>(0,0)).angle()<.002,
                        "Startup orientation");
            }
            window[window_count%window.size()]={clock,pose};++window_count;
            bool stationary_window=false;
            for(size_t age=1;age<std::min(window_count,window.size());++age) {
                const auto& old=window[(window_count-1-age)%window.size()];
                if(clock-old.time<50) continue;
                const double dt=(clock-old.time)*.001;
                const bool starting=index==0 && clock-block_began<=500;
                const double linear=(pose.block<3,1>(0,3)-old.pose.block<3,1>(0,3)).norm()/dt;
                const double angular=Eigen::AngleAxisd(old.pose.block<3,3>(0,0).transpose()*pose.block<3,3>(0,0)).angle()/dt;
                require(linear<(starting ? .01 : .05),
                        "Measured Cartesian speed limit");
                require(angular<(starting ? .02 : .05),"Measured angular speed limit");
                stationary_window=linear<.001 && angular<.01;
                break;
            }
            frame=std::min(frame+static_cast<size_t>(advance),block.samples.size()-1);
            const Joint command=block.samples[frame];
            watchdog->state_ns=watchdog->command_ns=received;
            if(received-last_log>=10000000) {
                require(recorder.queue.push({state,received,gap,0,(clock-began_robot)*.001,
                    block.segment,sent,command}),"State queue full");
                last_log=received;
            }
            const bool at_target=frame==block.samples.size()-1 &&
                (Eigen::Map<const Vector7>(command.data())-Eigen::Map<const Vector7>(state.q_d.data())).norm()<.0002 &&
                (pose.block<3,1>(0,3)-block.goal.block<3,1>(0,3)).norm()<.0003 &&
                Eigen::Map<const Vector7>(state.dq_d.data()).norm()<.0001 &&
                stationary_window;
            if(at_target) {if(!settled) settled=clock;} else settled=0;
            const uint64_t dwell=index ? (block.segment_end ? 250 : 100) : 5000;
            if(settled && clock-settled>=dwell) {
                if(block.segment_end) {endpoint_states[block.segment]=state;endpoint_done[block.segment]=true;}
                ++index;frame=0;settled=0;block_began=clock;
            }
            require(clock-block_began<static_cast<uint64_t>((20.+2*block.duration)*1000),"Buffered waypoint timeout");
            previous_command=command;++sent;
            if(index==buffer.size()) return franka::MotionFinished(franka::JointPositions(command));
            return franka::JointPositions(command);
        },franka::ControllerMode::kJointImpedance,true,100.);
    } catch(const std::exception& e) {error=e.what();}
    sched_setscheduler(0,old_policy,&old_parameter);munlockall();
    watchdog.reset();recorder.close();
    if(recorder.failed) error+="; writer: "+recorder.error;
    if(!error.empty()) {
        try {robot.stop();}catch(const std::exception& e) {error+="; stop: "+std::string(e.what());}
        auto fault=state_json(state,model,received);fault["error"]=error;fault["waypoint_index"]=index;
        save(dir/"fault-state.json",fault);
    }
    Json completed=Json::array();
    for(size_t segment=0;segment<endpoint_done.size();++segment) if(endpoint_done[segment]) {
        const auto& s=endpoint_states[segment];
        const auto goal=transform(plan.at("segments").at(segment).at("goal").get<Pose>());
        const double distance=(transform(s.O_T_EE).block<3,1>(0,3)-goal.block<3,1>(0,3)).norm()*1000;
        completed.push_back({{"name",plan.at("segments").at(segment).at("name")},{"error_mm",distance},
                            {"O_T_EE",s.O_T_EE},{"q",s.q}});
    }
    const auto after=robot.readOnce();save(dir/"after.json",state_json(after,model,now_ns()));
    save(dir/"completed.json",completed);
    const double final_error=(transform(after.O_T_EE).block<3,1>(0,3)-origin.block<3,1>(0,3)).norm()*1000;
    const bool stopped=after.robot_mode==franka::RobotMode::kIdle && !static_cast<bool>(after.current_errors);
    return {{"ok",error.empty() && index==buffer.size() && stopped && (hold_only || final_error<.3)},
        {"error",error},{"hold_only",hold_only},{"completed",completed},{"completed_waypoints",index},
        {"sent_targets",sent},{"recorded_samples",recorder.written.load()},{"final_error_mm",final_error},
        {"buffer",buffer_report},{"control","synchronous_buffered_1khz"}};
}
}  // namespace axis_buffered

#ifndef AXIS_BUFFERED_NO_MAIN
int main(int argc,char** argv) {
    using namespace axis_buffered;
    std::signal(SIGINT,signal_handler);std::signal(SIGTERM,signal_handler);
    try {
        require(argc==3,"Use --plan|--check|--execute|--execute-hold DIR");
        const std::string mode=argv[1];const std::filesystem::path dir=argv[2];
        require(mode=="--plan" || mode=="--check" || mode=="--execute" || mode=="--execute-hold","Unknown mode");
        const bool execute=mode=="--execute" || mode=="--execute-hold";
        if(execute) {
            std::ifstream input("/sys/kernel/realtime");std::string rt;input>>rt;
            require(rt=="1","PREEMPT_RT required");
        }
        const Limits limits(read_json(dir/"limits.json"));
        require(limits.finite_rt_axis,"Buffered executor requires reviewed RT axis profile");
        const char* host=std::getenv("FR3_ROBOT_HOST");require(host && *host,"Need robot host");
        franka::Robot robot(host,franka::RealtimeConfig::kEnforce);auto model=robot.loadModel();
        limits.deployment_model(robot.serverVersion(),robot.getRobotModel());
        if(mode=="--plan") {
            require(!std::filesystem::exists(dir/"plan.json"),"Refusing to overwrite plan");
            auto plan=make_plan(robot.readOnce(),robot.getRobotModel(),model,limits,read_json(dir/"origin.json"));
            plan["control"]="synchronous_buffered_1khz";
            plan["trajectory"]=CARTESIAN_QUINTIC;
            plan["method"]="Whole Cartesian leg quintic; precomputed 1 kHz IK; only leg endpoints settle";
            const auto report=check(plan,model,robot.readOnce(),limits);
            save(dir/"plan.json",plan);save(dir/"plan-check.json",report);
            std::cout<<save_buffer(build_cartesian_buffer(plan,model,robot.readOnce(),limits),dir).dump(2)<<'\n';return 0;
        }
        const auto plan=read_json(dir/"plan.json");
        require(plan.at("control")=="synchronous_buffered_1khz" && !plan.value("draft_from_recorded_state",false),
                "Wrong control interface or draft plan");
        require(plan.at("trajectory")==CARTESIAN_QUINTIC,"Cartesian quintic preparation required");
        require(plan.at("model_description")==robot.getRobotModel(),"Robot model changed");
        check(plan,model,robot.readOnce(),limits);
        if(!execute) {std::cout<<"Buffered plan verified; no motion\n";return 0;}
        const auto report=run_buffered(robot,model,limits,plan,dir,mode=="--execute-hold");
        save(dir/"report.json",report);std::cout<<report.dump(2)<<'\n';
        return report.at("ok").get<bool>() ? 0 : 1;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
#endif
