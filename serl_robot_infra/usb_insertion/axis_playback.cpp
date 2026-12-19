// Precomputed finite path playback. No Python scheduling, IK or disk I/O in the motion loop.
#define main bridge_main_not_called
#include "native_bridge.cpp"
#undef main
#include <filesystem>

namespace axis_playback {
constexpr double DT=.02;
using Joint=std::array<double,7>;
using Pose=std::array<double,16>;
Pose pose_array(const Eigen::Matrix4d& p) {
    Pose out{};Eigen::Map<Eigen::Matrix4d>(out.data())=p;return out;
}
Joint joints(const Vector7& q) {Joint out{};Eigen::Map<Vector7>(out.data())=q;return out;}
double smooth(double x) {return x*x*x*(10.+x*(-15.+6.*x));}
Json read_json(const std::filesystem::path& path) {
    std::ifstream input(path);require(bool(input),"Cannot open "+path.string());Json j;input>>j;return j;
}
void save(const std::filesystem::path& path,const Json& j) {
    std::ofstream output(path);output.exceptions(std::ios::badbit|std::ios::failbit);output<<j.dump(2)<<'\n';
}
struct Point {double t; Joint q; Pose pose; size_t segment;};
struct Snapshot {
    franka::RobotState state;
    long long received{},loop_gap{},command_lateness{};
    double planned_time{};
    size_t segment{},command_index{};
    Joint target{};
};
// One producer/one consumer. No locks or filesystem calls in push().
struct SnapshotQueue {
    std::vector<Snapshot> slots;
    std::atomic<size_t> head{0},tail{0};
    explicit SnapshotQueue(size_t size=8192):slots(size) {require(size>1,"Queue too small");}
    bool push(const Snapshot& item) {
        const auto h=head.load(std::memory_order_relaxed),next=(h+1)%slots.size();
        if(next==tail.load(std::memory_order_acquire)) return false;
        slots[h]=item;head.store(next,std::memory_order_release);return true;
    }
    bool pop(Snapshot& item) {
        const auto t=tail.load(std::memory_order_relaxed);
        if(t==head.load(std::memory_order_acquire)) return false;
        item=slots[t];tail.store((t+1)%slots.size(),std::memory_order_release);return true;
    }
};
struct Recorder {
    SnapshotQueue queue;
    std::atomic<bool> done{false},failed{false};
    std::atomic<size_t> written{0};
    std::string error;
    std::thread thread;
    Recorder(const std::filesystem::path& path,const franka::Model& model,const franka::Model& unloaded_model,
             std::array<double,3> gravity,const Json& segments) {
        require(!std::filesystem::exists(path),"Refusing to overwrite state log");
        thread=std::thread([this,path,&model,&unloaded_model,gravity,segments] {
            try {
                std::ofstream output(path);output.exceptions(std::ios::badbit|std::ios::failbit);
                Snapshot sample;
                while(true) {
                    if(!queue.pop(sample)) {
                        if(done.load()) break;
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));continue;
                    }
                    auto j=state_json(sample.state,model,sample.received);
                    j["phase"]=segments.at(sample.segment).at("name");
                    j["segment"]=sample.segment;j["command_index"]=sample.command_index;
                    j["q_target"]=sample.target;j["planned_time_s"]=sample.planned_time;
                    j["native_loop_gap_ms"]=sample.loop_gap/1e6;
                    j["command_lateness_ms"]=sample.command_lateness/1e6;
                    j["logger_received_monotonic_ns"]=now_ns();
                    j["model_gravity_Nm"]=model.gravity(sample.state,gravity);
                    // 0.20.5 gravity(m_total=0) retains cached inertia. A pristine
                    // independent model avoids confusing it with the loaded model.
                    j["model_gravity_no_payload_Nm"]=unloaded_model.gravity(sample.state.q,0.,{0.,0.,0.},gravity);
                    j["model_coriolis_Nm"]=model.coriolis(sample.state);
                    output<<j.dump()<<'\n';output.flush();++written;
                }
            } catch(const std::exception& e) {error=e.what();failed=true;}
        });
    }
    void close() {done=true;if(thread.joinable()) thread.join();}
    ~Recorder(){close();}
};

Vector7 solve(const franka::Model& model,const franka::RobotState& state,
              const Eigen::Matrix4d& goal,Vector7 q,const Limits& limits) {
    for(int it=0;it<50;++it) {
        const auto values=joints(q);
        const auto pose=transform(model.pose(franka::Frame::kEndEffector,values,state.F_T_EE,state.EE_T_K));
        Vector6 error;error.head<3>()=goal.block<3,1>(0,3)-pose.block<3,1>(0,3);
        const Eigen::AngleAxisd rotation(goal.block<3,3>(0,0)*pose.block<3,3>(0,0).transpose());
        error.tail<3>()=rotation.angle()*rotation.axis();
        if(error.head<3>().norm()<1e-8 && error.tail<3>().norm()<1e-8) return q;
        const auto j=model.zeroJacobian(franka::Frame::kEndEffector,values,state.F_T_EE,state.EE_T_K);
        const Matrix67 jac=Eigen::Map<const Matrix67>(j.data());
        const Vector7 delta=jac.transpose()*(jac*jac.transpose()+1e-5*Eigen::Matrix<double,6,6>::Identity()).ldlt().solve(error);
        require(delta.allFinite() && delta.cwiseAbs().maxCoeff()<.02,"IK step exceeds 0.02 rad");
        q+=delta;
        require((q.array()>=limits.qlow.array()).all() && (q.array()<=limits.qhigh.array()).all(),"Planned joint limit");
    }
    throw std::runtime_error("Plan IK did not converge");
}

Json plan(franka::Robot& robot,const franka::Model& model,const Limits& limits,
          const Json& origin_json,bool hold_only) {
    const auto state=robot.readOnce();
    const auto origin=transform(origin_json.at("O_T_EE").get<Pose>());
    const auto current=transform(state.O_T_EE);
    limits.state(state,origin);
    require(state.robot_mode==franka::RobotMode::kIdle && Eigen::Map<const Vector7>(state.dq.data()).cwiseAbs().maxCoeff()<.01,"Need stationary Idle");
    std::vector<std::pair<std::string,Eigen::Matrix4d>> goals;
    if(hold_only) goals.push_back({"zero_input_hold",current});
    else {
        goals.push_back({"return_to_original_start",origin});
        for(int axis=0;axis<3;++axis) for(int sign : {1,-1}) {
            if(axis==0 && sign==1) continue; // Already completed in source run.
            auto goal=origin;goal(axis,3)+=sign*.05;
            const std::string name=std::string(sign==1?"+":"-")+"XYZ"[axis];
            goals.push_back({name,goal});goals.push_back({name+" return",origin});
        }
    }
    Json segments=Json::array(),points=Json::array();
    Vector7 q=Eigen::Map<const Vector7>(state.q.data());
    Eigen::Matrix4d from=current;double elapsed=0;
    points.push_back({{"t",0.},{"q",joints(q)},{"pose",pose_array(current)},{"segment",0}});
    for(size_t si=0;si<goals.size();++si) {
        const auto& [name,goal]=goals[si];
        const double distance=(goal.block<3,1>(0,3)-from.block<3,1>(0,3)).norm();
        const double angle=Eigen::AngleAxisd(from.block<3,3>(0,0).transpose()*goal.block<3,3>(0,0)).angle();
        const double duration=hold_only ? 10. : std::max({4.,1.875*distance/.003,1.875*angle/.005});
        const int count=static_cast<int>(std::ceil(duration/DT));
        const double begin=elapsed;
        for(int k=1;k<=count;++k) {
            const double s=smooth(static_cast<double>(k)/count);
            Eigen::Matrix4d pose=from;
            pose.block<3,1>(0,3)=from.block<3,1>(0,3)+s*(goal.block<3,1>(0,3)-from.block<3,1>(0,3));
            pose.block<3,3>(0,0)=Eigen::Quaterniond(from.block<3,3>(0,0)).slerp(s,Eigen::Quaterniond(goal.block<3,3>(0,0))).toRotationMatrix();
            if(!hold_only) q=solve(model,state,pose,q,limits);
            limits.pose(pose,origin);elapsed+=DT;
            points.push_back({{"t",elapsed},{"q",joints(q)},{"pose",pose_array(pose)},{"segment",si}});
        }
        for(int k=0;k<50;++k) {
            elapsed+=DT;points.push_back({{"t",elapsed},{"q",joints(q)},{"pose",pose_array(goal)},{"segment",si}});
        }
        segments.push_back({{"name",name},{"begin_s",begin},{"end_s",elapsed},
                            {"end_index",points.size()-1},{"goal",pose_array(goal)}});
        from=goal;
    }
    return {{"schema","fr3-precomputed-axis-v1"},{"dt_s",DT},{"hold_only",hold_only},
            {"origin",pose_array(origin)},{"start",pose_array(current)},{"start_q",state.q},
            {"duration_s",elapsed},{"segments",segments},{"points",points},
            {"interpolation","quintic Cartesian path, precomputed IK; no online IK or position-error integration"}};
}

std::vector<Point> validate(const Json& plan,const Limits& limits,const franka::Model& model,
                            const franka::RobotState& state) {
    require(plan.at("schema")=="fr3-precomputed-axis-v1" && plan.at("dt_s")==DT,"Unknown plan");
    const auto origin=transform(plan.at("origin").get<Pose>());
    const auto start=transform(plan.at("start").get<Pose>());
    require((transform(state.O_T_EE)-start).norm()<.001,"Robot moved since plan");
    require((vector<7>(plan.at("start_q"))-Eigen::Map<const Vector7>(state.q.data())).cwiseAbs().maxCoeff()<.001,"Starting joints changed");
    const auto& items=plan.at("points");
    require(items.size()>=2 && items.size()<30000,"Invalid finite plan length");
    require(plan.at("segments").size()==(plan.at("hold_only").get<bool>()?1:11),"Invalid remaining direction count");
    std::vector<Point> points;points.reserve(items.size());
    Vector7 previous_velocity=Vector7::Zero();
    for(size_t i=0;i<items.size();++i) {
        const auto& j=items[i];Point p{j.at("t"),j.at("q").get<Joint>(),j.at("pose").get<Pose>(),j.at("segment")};
        require(std::isfinite(p.t) && std::abs(p.t-i*DT)<1e-7,"Invalid command timing");
        require(p.segment<plan.at("segments").size(),"Invalid segment index");
        const auto pose=transform(model.pose(franka::Frame::kEndEffector,p.q,state.F_T_EE,state.EE_T_K));
        require((pose-transform(p.pose)).norm()<1e-5,"Command FK does not match precomputed pose");
        const Vector7 q=Eigen::Map<const Vector7>(p.q.data());
        require(q.allFinite() && (q.array()>=limits.qlow.array()).all() && (q.array()<=limits.qhigh.array()).all(),"Invalid planned joint position");
        limits.pose(pose,origin);
        if(i) {
            const Vector7 previous=Eigen::Map<const Vector7>(points.back().q.data());
            const Vector7 velocity=(q-previous)/DT;
            require(velocity.cwiseAbs().maxCoeff()<=limits.joint_speed,"Plan joint speed limit");
            require((q-previous).cwiseAbs().maxCoeff()<=limits.joint_step,"Plan joint step limit");
            require(((velocity-previous_velocity)/DT).cwiseAbs().maxCoeff()<=.1,"Plan joint acceleration limit");
            previous_velocity=velocity;
            const auto old=transform(points.back().pose);
            require((pose.block<3,1>(0,3)-old.block<3,1>(0,3)).norm()/DT<=.00301,"Plan Cartesian speed limit");
        }
        points.push_back(p);
    }
    require(previous_velocity.cwiseAbs().maxCoeff()<1e-8,"Plan does not stop");
    if(!plan.at("hold_only").get<bool>())
        require((transform(points.back().pose)-origin).norm()<1e-7,"Plan does not return to original start");
    return points;
}

Json execute(franka::Robot& robot,const franka::Model& model,const Limits& limits,
             const Json& plan,const std::vector<Point>& points,const std::filesystem::path& dir) {
    const auto origin=transform(plan.at("origin").get<Pose>());
    const auto gravity=limits.audit.at("diagnostic_gravity_base_m_s2").get<std::array<double,3>>();
    auto state=robot.readOnce();limits.state(state,origin);
    require(state.robot_mode==franka::RobotMode::kIdle,"Need Idle before playback");
    require(!std::filesystem::exists(dir/"attempted.json"),"Plan already attempted; no automatic retry");
    save(dir/"attempted.json",{{"started_monotonic_ns",now_ns()},{"point_count",points.size()}});
    auto unloaded_model=robot.loadModel();
    Recorder recorder(dir/"states.jsonl",model,unloaded_model,gravity,plan.at("segments"));
    std::unique_ptr<franka::ActiveControlBase> active;
    std::unique_ptr<Watchdog> watchdog;
    size_t index=0,completed=0;
    long long received=now_ns(),last_read=received,last_log=0,last_command=received,late=0;
    long long last_robot_progress=received;auto robot_time=state.time.toMSec();
    Joint target=points.front().q;
    Json completions=Json::array();std::string error;
    try {
        const auto collision=configure_collision(robot,limits);save(dir/"collision.json",collision);
        active=robot.startAsyncJointPositionControl(research_interface::robot::Move::ControllerMode::kJointImpedance,
                                                    std::vector<double>(7,limits.joint_speed));
        watchdog=std::make_unique<Watchdog>([&robot]{robot.stop();});
        const auto begin=now_ns();last_command=last_read=last_robot_progress=begin;
        while(index<points.size()) {
            state=active->readOnce().first;received=now_ns();
            const auto loop_gap=received-last_read;last_read=received;
            if(state.time.toMSec()>robot_time) {
                robot_time=state.time.toMSec();last_robot_progress=received;watchdog->state_ns=received;
            }
            require(!interrupted,"Operator interrupted playback");
            require(!watchdog->tripped,"Native watchdog stopped playback");
            require(!recorder.failed,"State writer failed");
            require(loop_gap<=40000000 && received-last_robot_progress<=40000000,
                    "Native state update exceeded 40 ms; gap_ms="+std::to_string(loop_gap/1e6)+
                    ", robot_age_ms="+std::to_string((received-last_robot_progress)/1e6));
            limits.state(state,origin);
            require((Eigen::Map<const Vector7>(target.data())-Eigen::Map<const Vector7>(state.q.data())).cwiseAbs().maxCoeff()<=limits.tracking,"Playback tracking error");
            const auto expected=transform(points[index ? index-1 : 0].pose);
            const auto actual=transform(state.O_T_EE);
            require((expected.block<3,1>(0,3)-actual.block<3,1>(0,3)).norm()<.002,"Cartesian tracking error exceeds 2 mm");
            require(Eigen::AngleAxisd(expected.block<3,3>(0,0).transpose()*actual.block<3,3>(0,0)).angle()<.01,"Orientation tracking error exceeds 0.01 rad");
            const auto due=begin+static_cast<long long>(points[index].t*1e9);
            if(received>=due) {
                late=received-due;
                require(late<=40000000,"Command scheduling exceeded 40 ms");
                require(index==0 || received-last_command>=10000000,"Command catch-up burst rejected");
                if(index>0 && points[index].segment!=points[index-1].segment) {
                    const auto& previous=plan.at("segments").at(points[index-1].segment);
                    const auto goal=transform(previous.at("goal").get<Pose>());
                    const double position_error=(transform(state.O_T_EE).block<3,1>(0,3)-goal.block<3,1>(0,3)).norm();
                    require(position_error<.0005 && Eigen::Map<const Vector7>(state.dq.data()).cwiseAbs().maxCoeff()<.01,"Endpoint failed to settle");
                    ++completed;completions.push_back({{"name",previous.at("name")},{"error_mm",position_error*1000},{"O_T_EE",state.O_T_EE}});
                    std::cout<<"DONE "<<previous.at("name").get<std::string>()<<", endpoint error "<<position_error*1000<<" mm\n"<<std::flush;
                }
                target=points[index].q;
                require((Eigen::Map<const Vector7>(target.data())-Eigen::Map<const Vector7>(state.q.data())).cwiseAbs().maxCoeff()<=limits.tracking,"Next playback target tracking error");
                active->writeOnce(franka::JointPositions(target));
                last_command=now_ns();watchdog->command_ns=last_command;++index;
            }
            if(received-last_log>=10000000) {
                const auto ci=index ? index-1 : 0;
                require(recorder.queue.push({state,received,loop_gap,late,points[ci].t,points[ci].segment,ci,target}),"State recording queue full");
                last_log=received;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const auto goal=transform(points.back().pose);
        const double final_error=(transform(state.O_T_EE).block<3,1>(0,3)-goal.block<3,1>(0,3)).norm();
        require(final_error<.0005,"Final endpoint error exceeds 0.5 mm");
        ++completed;completions.push_back({{"name",plan.at("segments").back().at("name")},{"error_mm",final_error*1000},{"O_T_EE",state.O_T_EE}});
    } catch(const std::exception& e) {error=e.what();}
    if(active) {try {robot.stop();} catch(const std::exception& e) {error+="; stop failed: "+std::string(e.what());}}
    watchdog.reset();active.reset();recorder.close();
    if(recorder.failed) error+="; writer: "+recorder.error;
    if(!error.empty()) {
        auto fault=state_json(state,model,received);fault["error"]=error;fault["command_index"]=index;
        save(dir/"fault-state.json",fault);
    }
    auto after=robot.readOnce();save(dir/"after.json",state_json(after,model,now_ns()));
    save(dir/"completed.json",completions);
    return {{"ok",error.empty() && after.robot_mode==franka::RobotMode::kIdle && !static_cast<bool>(after.current_errors)},
            {"error",error},{"completed_legs",completed},{"planned_legs",plan.at("segments").size()},
            {"samples",recorder.written.load()},{"sent_commands",index},{"planned_commands",points.size()},
            {"final_mode",static_cast<int>(after.robot_mode)},{"final_errors",static_cast<bool>(after.current_errors)}};
}
} // namespace axis_playback

#ifndef AXIS_PLAYBACK_NO_MAIN
int main(int argc,char** argv) {
    using namespace axis_playback;
    std::signal(SIGINT,signal_handler);std::signal(SIGTERM,signal_handler);
    try {
        require(argc==3,"Use --plan|--plan-hold|--check|--execute DIR");
        const std::string mode=argv[1];const std::filesystem::path dir=argv[2];
        require(mode=="--plan" || mode=="--plan-hold" || mode=="--check" || mode=="--execute" || mode=="--diagnose","Unknown mode");
        const Limits limits(read_json(dir/"limits.json"));
        const char* host=std::getenv("FR3_ROBOT_HOST");require(host && *host,"Need robot host");
        franka::Robot robot(host,franka::RealtimeConfig::kIgnore);auto model=robot.loadModel();
        if(mode=="--diagnose") {
            auto unloaded=robot.loadModel();const auto state=robot.readOnce();
            auto j=state_json(state,model,now_ns());
            const auto g=limits.audit.at("diagnostic_gravity_base_m_s2").get<std::array<double,3>>();
            j["gravity_base_m_s2"]=g;j["model_gravity_Nm"]=model.gravity(state,g);
            j["model_gravity_no_payload_Nm"]=unloaded.gravity(state.q,0.,{0.,0.,0.},g);
            j["motion_started"]=false;j["m_total_kg"]=state.m_total;
            save(dir/"torque-diagnostics.json",j);std::cout<<j.dump(2)<<'\n';return 0;
        }
        Json path;
        if(mode=="--plan" || mode=="--plan-hold") {
            require(!std::filesystem::exists(dir/"plan.json"),"Refusing to overwrite plan");
            path=plan(robot,model,limits,read_json(dir/"origin.json"),mode=="--plan-hold");
            validate(path,limits,model,robot.readOnce());save(dir/"plan.json",path);
            std::cout<<Json({{"ok",true},{"motion_started",false},{"commands",path.at("points").size()},
                            {"duration_s",path.at("duration_s")},{"segments",path.at("segments")}}).dump(2)<<'\n';return 0;
        }
        path=read_json(dir/"plan.json");const auto points=validate(path,limits,model,robot.readOnce());
        if(mode=="--check") {std::cout<<"Precomputed plan verified; no motion\n";return 0;}
        const auto result=execute(robot,model,limits,path,points,dir);save(dir/"report.json",result);
        std::cout<<result.dump(2)<<'\n';return result.at("ok").get<bool>()?0:1;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
#endif
