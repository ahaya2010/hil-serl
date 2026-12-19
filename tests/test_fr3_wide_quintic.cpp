// Offline analytic tests and optional recorded-model replay; never opens hardware.
#define WIDE_TELEOP_NO_MAIN
#include "../serl_robot_infra/usb_insertion/wide_teleop.cpp"
#include <cassert>
#include <future>

template <class F> void rejects(F&& f) {
    bool rejected=false;try {f();}catch(...) {rejected=true;}assert(rejected);
}
Json read(const char* path) {
    std::ifstream file(path);require(bool(file),"Missing offline test file");Json j;file>>j;return j;
}
void scheduling_and_shutdown_test() {
    using namespace wide_teleop;
    // Reproduce constructor promotion, then verify that child planning work
    // inherits OTHER while only the explicitly configured servo uses FIFO/99.
    set_scheduling(pthread_self(),SCHED_FIFO,99);
    assert(scheduling_info("constructor").at("priority")==99);
    set_scheduling(pthread_self(),SCHED_OTHER,0);
    std::thread control([] {
        assert(scheduling_info("inherited").at("policy")==SCHED_OTHER);
        const auto allowed=scheduling_info("inherited").at("allowed_cpus").get<std::vector<int>>();
        pin_control_thread(allowed.front());
        assert(scheduling_info("pinned").at("allowed_cpus")==Json::array({allowed.front()}));
        set_scheduling(pthread_self(),SCHED_FIFO,99);
        assert(scheduling_info("control").at("priority")==99);
    });
    control.join();
    assert(scheduling_info("supervisor").at("policy")==SCHED_OTHER);
    auto channels=std::make_unique<Channels>();
    const Reference origin{Vector7::Zero(),Vector7::Zero(),Vector7::Zero()};
    Plan plan{Quintic::transition(origin,Vector7::Constant(.1),.6).prefix(.1),0,1,1,false};
    plan.brake=Quintic::transition(plan.curve.at(.1),Vector7::Zero(),.6);
    plan.has_brake=true;
    assert(plan.at(50).v.norm()>0.);
    SmoothStop stop;
    stop.request(*channels,1000000000);
    assert(channels->stop && stop.requested);
    // Duplicate stop cannot extend the terminal braking deadline.
    stop.request(*channels,2000000000);
    assert(stop.began_ns==1000000000);
    std::atomic<long long> heartbeat{0};
    stop.supervise(heartbeat,3000000000);
    assert(heartbeat==3000000000);
    rejects([&]{stop.supervise(heartbeat,5000000000);});
    auto last=plan.at(50);
    for(uint64_t t=51;t<=800;++t) {
        const auto next=plan.at(t);
        assert(((next.a-last.a)/.001).cwiseAbs().maxCoeff()<10.);
        last=next;
    }
    assert(last.v.norm()<1e-9 && last.a.norm()<1e-8);
    std::cout<<"Thread policy inheritance and moving shutdown/brake/hold: passed; no hardware\n";
}
void realtime_failure_test() {
    using namespace wide_teleop;
    using teleop::Failure;
    auto channels=std::make_unique<Channels>();
    std::promise<void> callback_threw,cancel_may_finish;
    auto release=cancel_may_finish.get_future();
    // Reproduce libfranka's order: callback throws, cancelMotion blocks, THEN
    // robot.control rethrows. The supervisor must see the first failure now.
    std::thread control([&] {
        try {
            try {
                teleop::capture_callback_failure(channels->callback_failure,now_ns,[] {
                    throw std::runtime_error("Injected callback failure");
                    return 1;
                });
            }catch(...) {
                callback_threw.set_value();
                release.wait();
                throw;
            }
        }catch(...) {channels->control_failure.publish(std::current_exception(),now_ns());}
        channels->done=true;
    });
    callback_threw.get_future().wait();
    assert(!channels->done && !channels->control_failure.get().error);
    const auto callback=channels->callback_failure.get();
    assert(teleop::failure_text(callback.error)=="Injected callback failure");
    rejects([&]{check_realtime_failure(*channels);});
    // A secondary stale timeout cannot erase the published callback failure.
    const Failure stale{std::make_exception_ptr(std::runtime_error("Realtime feedback is stale")),
                        callback.detected_ns+40000000};
    const auto first=teleop::failure_summary(stale,callback,{});
    assert(first.find("Injected callback failure")==0);
    assert(first.find("Realtime feedback is stale")!=std::string::npos);
    cancel_may_finish.set_value();control.join();
    assert(channels->done && channels->control_failure.get().error);

    // A library-originated fault can arrive only after its cleanup. Keep both
    // the earlier timeout and the eventual library diagnostic in the summary.
    const Failure library{std::make_exception_ptr(franka::ControlException(
        "libfranka: communication_constraints_violation")),stale.detected_ns+1};
    const auto combined=teleop::failure_summary(stale,{},library);
    assert(combined.find("Realtime feedback is stale")==0);
    assert(combined.find("communication_constraints_violation")!=std::string::npos);
    assert(teleop::failure_summary({},callback,channels->control_failure.get())==
           teleop::failure_text(callback.error));
    // Historical 5 ms feedback / 6.56 ms host gaps and longer gaps remain
    // visible in diagnostics without a project-level period exception.
    teleop::CycleStatistics jitter;
    teleop::CycleTiming delayed{};
    for(const auto period:{0ULL,1ULL,2ULL,5ULL,11ULL}) {
        delayed.host_ns=now_ns();
        delayed.robot_period_ms=period;delayed.host_interval_ns=6559588;
        CycleMeasurement measurement{delayed,jitter};
    }
    assert(jitter.max_host_interval_ns==6559588);
    assert(jitter.max_robot_period_ms==11);
    assert(cycle_json(delayed).at("robot_period_ms")==11);

    teleop::PublishedFailure healthy;
    assert(teleop::capture_callback_failure(healthy,now_ns,[]{return 7;})==7);
    assert(!healthy.get().error);
    teleop::CycleTrace<3> trace;
    for(int i=0;i<5;++i) {
        teleop::CycleTiming cycle;cycle.active_sequence=i;cycle.robot_period_ms=i;
        trace.append(cycle);
    }
    assert(trace.size()==3 && trace.at(0).active_sequence==2 && trace.at(2).active_sequence==4);
    assert(cycle_json(trace.at(2)).at("robot_period_ms")==4);
    std::cout<<"Realtime callback fault before blocking cancel / late control errors / trace: passed\n";
}
struct FakeGripper {
    std::atomic<double> width{.08};
    std::atomic<bool> grasped{false},cancel{false};
    std::atomic<int> stops{0};
    int duration_ms=60,read_delay_ms=0;
    franka::GripperState readOnce() const {
        std::this_thread::sleep_for(std::chrono::milliseconds(read_delay_ms));
        franka::GripperState s{};
        s.width=width;s.max_width=.08;s.is_grasped=grasped;
        return s;
    }
    bool move(double value,double) {width=value;grasped=false;return true;}
    bool grasp(double,double,double,double,double) {
        for(int i=0;i<duration_ms/5 && !cancel;++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if(cancel) return false;
        width=.03;grasped=true;return true;
    }
    bool stop() {cancel=true;++stops;return true;}
};
// A blocked readOnce must not delay acceptance or stop a command. The old
// single loop cannot pass this: it waits for release before polling IPC.
void gripper_slow_feedback_test() {
    struct SlowFeedback:FakeGripper {
        std::promise<void> waiting;
        std::shared_future<void> release;
        int reads=0;
        franka::GripperState readOnce() {
            if(++reads==2) {waiting.set_value();release.wait();}
            return FakeGripper::readOnce();
        }
    } gripper;
    std::promise<void> release;
    gripper.release=release.get_future().share();
    gripper.duration_ms=300;
    const Json config={{"gripper",{{"open_width_m",.08},{"close_width_m",0.},
        {"force_N",20.},{"speed_m_s",.02},{"epsilon_inner_m",.005},{"epsilon_outer_m",.08}}}};
    int sockets[2];assert(socketpair(AF_UNIX,SOCK_SEQPACKET,0,sockets)==0);
    timeval wait{1,0};setsockopt(sockets[0],SOL_SOCKET,SO_RCVTIMEO,&wait,sizeof(wait));
    bool failed=false;
    std::thread server([&] {try {gripper_loop(sockets[1],config,gripper);}catch(...) {failed=true;}});
    assert(gripper.waiting.get_future().wait_for(std::chrono::seconds(1))==std::future_status::ready);
    auto receive_ack=[&](int sequence,const std::string& command) {
        send_json(sockets[0],{{"command",command},{"sequence",sequence},{"sent_monotonic_ns",now_ns()}});
        while(true) {
            char buffer[8192];const auto n=recv(sockets[0],buffer,sizeof(buffer),0);assert(n>0);
            auto value=Json::parse(buffer,buffer+n);
            if(value.at("type")=="gripper_ack" && value.at("sequence")==sequence) {
                assert(value.at("accepted"));return value;
            }
        }
    };
    auto close_ack=receive_ack(0,"close");assert(close_ack.at("target_width_m")==0.);
    receive_ack(1,"stop");
    release.set_value();
    bool stopped=false;
    while(!stopped) {
        char buffer[8192];const auto n=recv(sockets[0],buffer,sizeof(buffer),0);assert(n>0);
        auto value=Json::parse(buffer,buffer+n);
        stopped=value.at("type")=="gripper_result" && value.at("command")=="stop";
    }
    send_json(sockets[0],{{"command","shutdown"},{"sent_monotonic_ns",now_ns()}});
    server.join();assert(!failed && gripper.stops>0);
    close(sockets[0]);close(sockets[1]);
    std::cout<<"Gripper blocked feedback / independent command and stop ACK: passed\n";
}
void gripper_protocol_test() {
    const Json config={{"gripper",{{"open_width_m",.08},{"close_width_m",0.},
        {"force_N",20.},{"speed_m_s",.02},{"epsilon_inner_m",.005},{"epsilon_outer_m",.08}}}};
    for(bool timeout:{false,true}) {
        int sockets[2];assert(socketpair(AF_UNIX,SOCK_SEQPACKET,0,sockets)==0);
        timeval wait{2,0};setsockopt(sockets[0],SOL_SOCKET,SO_RCVTIMEO,&wait,sizeof(wait));
        FakeGripper gripper;if(timeout) gripper.duration_ms=1000;
        bool failed=false;
        std::thread server([&] {
            try {gripper_loop(sockets[1],config,gripper);}catch(...) {failed=true;}
        });
        send_json(sockets[0],{{"command","close"},{"sequence",0},{"sent_monotonic_ns",now_ns()}});
        int busy_states=0;bool acknowledged=false,completed=false;
        if(!timeout) {
            while(!completed) {
                char buffer[8192];const auto n=recv(sockets[0],buffer,sizeof(buffer),0);
                assert(n>0);
                const auto data=Json::parse(buffer,buffer+n);
                if(data.at("type")=="gripper_ack") acknowledged=data.at("accepted");
                if(data.at("type")=="gripper_state" && data.at("busy")) ++busy_states;
                if(data.at("type")=="gripper_result") {
                    assert(data.at("success"));completed=true;
                }
            }
            assert(acknowledged && busy_states>=2 && gripper.grasped);
            send_json(sockets[0],{{"command","shutdown"},{"sent_monotonic_ns",now_ns()}});
        }
        server.join();
        if(timeout) {assert(failed && gripper.stops>0);}
        else {assert(!failed && gripper.stops==0);} // Normal exit preserves the grasp.
        close(sockets[0]);close(sockets[1]);
    }
}
void mixed_motion_regression(const franka::Model& model,franka::RobotState state,
                             const Json& config,const wide_teleop::JointVelocityEnvelope& envelope) {
    using namespace wide_teleop;
    // Last recorded reference before the 2026-10-20 mixed translation/rotation
    // failure. Joint 6 is still accelerating towards its velocity bound.
    Reference ref;
    ref.q<<1.9830509941504095,-1.007317985630214,-1.5758540243732198,
        -2.499714591484468,-.6721055645152825,2.887870707004199,-.884551250630894;
    ref.v<<-.064038262887661,.1311717775717819,-.0029460642523557227,
        -.15780129322291817,-.11904486611902933,.2546972940578749,.042277517555400095;
    ref.a<<-.03568879483178856,.1258278202637835,-.02364236333854704,
        -.12117068982332539,-.09604915836766972,.23120512837676896,.032803544046197314;
    Limits limits(config);
    const auto initial=kinematics(model,state,ref.q,limits).tcp;
    limits.initialize_workspace(initial);
    const Plan previous{Quintic::transition(ref,ref.v,.6),0,-1,0,false};
    Command input{0,1,true,Vector6::Zero()};
    input.action<<-.7542857142857143,0.,-.12285714285714286,.08,-.6771428571428572,-.14;
    // Continue, reverse, and release from the same accelerating reference.
    for(double direction:{1.,-1.,0.}) {
        auto command=input;command.action*=direction;
        const auto next=prepare(command,previous,0,model,state,limits,initial,envelope).value();
        assert((next.at(0).q-ref.q).norm()<1e-9);
        assert((next.at(0).v-ref.v).norm()<1e-9);
        assert((next.at(0).a-ref.a).norm()<1e-8);
        assert(feasible(next.curve,model,state,limits,initial,envelope));
        if(next.has_brake) assert(feasible(next.brake,model,state,limits,initial,envelope));
        if(direction==1.) assert(next.limited); // Failed full-speed fit must try slower candidates.
        if(direction==0.) assert(next.curve.at(next.curve.duration).v.norm()<1e-9);
    }
    std::cout<<"Recorded mixed-motion continuation/reverse/release: passed\n";
}
void recorded_replay(const franka::Model& model,franka::RobotState state,
                     const Json& config,const Json& recording,
                     const wide_teleop::JointVelocityEnvelope& envelope) {
    using namespace wide_teleop;
    const Vector7 zero=Vector7::Zero();
    const Reference start{vector<7>(recording.at("initial_q")),zero,zero};
    Limits limits(config);
    const auto initial=kinematics(model,state,start.q,limits).tcp;
    limits.initialize_workspace(initial);
    Plan previous{Quintic::transition(start,zero,.6),0,-1,0,false};
    bool previous_zero=true;
    int plans=0,fallbacks=0;double max_ms=0.;
    uint64_t previous_ms=recording.at("commands").at(0).at("start_ms").get<uint64_t>()-25;
    Reference last=start;
    for(const auto& row:recording.at("commands")) {
        Command command{row.at("sequence"),1,true,vector<6>(row.at("action"))};
        const bool is_zero=command.action.isZero(0.);
        const uint64_t stamp=row.at("start_ms");
        for(uint64_t t=previous_ms+1;t<=stamp;++t) {
            const auto ref=previous.at(t);
            assert(ref.v.cwiseAbs().maxCoeff()<=limits.joint_speed+1e-8);
            assert(ref.a.cwiseAbs().maxCoeff()<=.8+1e-8);
            assert(((ref.a-last.a)/.001).cwiseAbs().maxCoeff()<=10.+.02);
            if(t%5==0) limits.pose(kinematics(model,state,ref.q,limits).tcp,initial);
            last=ref;
        }
        previous_ms=stamp;
        if(!is_zero || !previous_zero) {
            const auto began=now_ns();
            PlanningBudget budget;budget.deadline_ns=began+12000000;
            const auto candidate=prepare(command,previous,stamp,model,state,limits,initial,envelope,&budget);
            max_ms=std::max(max_ms,(now_ns()-began)/1e6);
            if(!candidate) {++fallbacks;previous_zero=is_zero;continue;} // Follow stored brake.
            const auto next=*candidate;
            const auto a=previous.at(stamp),b=next.at(stamp);
            assert((a.q-b.q).norm()<1e-9 && (a.v-b.v).norm()<1e-9 && (a.a-b.a).norm()<1e-8);
            previous=next;++plans;
        }
        previous_zero=is_zero;
    }
    assert(previous.at(previous.start_ms+std::ceil(previous.duration()*1000.)+1).v.norm()<1e-9);
    std::cout<<Json({{"recorded_replay_plans",plans},{"recorded_replay_fallbacks",fallbacks},
        {"max_planning_ms",max_ms},
        {"hardware_opened",false}}).dump()<<'\n';
}
void fallback_stress(const franka::Model& model,franka::RobotState state,Json config,
                     const wide_teleop::JointVelocityEnvelope& envelope) {
    using namespace wide_teleop;
    // Small box deliberately meets constraints; never connect to hardware.
    config["workspace_offset_low"]={-.03,-.03,-.03};
    config["workspace_offset_high"]={.03,.03,.03};
    Limits limits(config);
    const Reference origin{Eigen::Map<const Vector7>(state.q.data()),Vector7::Zero(),Vector7::Zero()};
    const auto initial=kinematics(model,state,origin.q,limits).tcp;
    limits.initialize_workspace(initial);
    Plan plan{Quintic::transition(origin,Vector7::Zero(),.6),0,-1,0,false};
    auto channels=std::make_unique<Channels>();
    Reference last=origin;
    uint64_t previous_ms=0;
    int installed=0,budget_fallbacks=0,constraint_fallbacks=0,stopped_during_fallback=0;
    double max_ms=0,max_jerk=0;
    for(int step=0;step<3600;++step) {
        const uint64_t stamp=25+step*50;
        // Verify the actual old plan until each prospective splice, including
        // the automatic prefix->brake and brake->hold transitions at 1 kHz.
        for(uint64_t t=previous_ms+1;t<=stamp;++t) {
            const auto ref=plan.at(t);
            assert((ref.q.array()>=limits.qlow.array()).all());
            assert((ref.q.array()<=limits.qhigh.array()).all());
            assert(ref.v.cwiseAbs().maxCoeff()<=limits.joint_speed+1e-8);
            assert(ref.a.cwiseAbs().maxCoeff()<=.8+1e-8);
            max_jerk=std::max(max_jerk,((ref.a-last.a)/.001).cwiseAbs().maxCoeff());
            if(t%5==0) {
                const auto k=kinematics(model,state,ref.q,limits);
                limits.pose(k.tcp,initial);
                const Vector6 v=k.jac*ref.v;
                assert(v.head<3>().norm()<=limits.linear+1e-7);
                assert(v.tail<3>().norm()<=limits.angular+1e-7);
            }
            last=ref;
        }
        previous_ms=stamp;
        Command command{step,1,true,Vector6::Zero()};
        command.action[(step/600)%6]=(step%600)<300 ? 1. : -1.;
        const bool injected=step%900>=200 && step%900<240;
        PlanningBudget budget;
        const auto began=now_ns();
        budget.deadline_ns=began+12000000;
        if(injected) budget.max_checks=12; // Abort during partial validation.
        const auto next=prepare(command,plan,stamp,model,state,limits,initial,envelope,&budget);
        const auto completed=now_ns();
        max_ms=std::max(max_ms,(completed-began)/1e6);
        const auto before=plan;
        const bool applied=install_plan(next,began,completed,*channels,plan);
        if(applied) {
            ++installed;
            Plan queued;assert(channels->plans.pop(queued));
            const auto a=before.at(stamp),b=queued.at(stamp);
            assert((a.q-b.q).norm()<1e-9 && (a.v-b.v).norm()<1e-9 && (a.a-b.a).norm()<1e-8);
            assert(queued.has_brake && queued.at(stamp+3000).v.norm()<1e-9);
            // Complete but stale candidates must never be queued.
            const auto saved=plan;
            assert(!install_plan(next,began,began+20000000,*channels,plan));
            assert(plan.sequence==saved.sequence && !channels->plans.pop(queued));
        } else {
            if(budget.exhausted) ++budget_fallbacks;else ++constraint_fallbacks;
            assert(plan.sequence==before.sequence && plan.start_ms==before.start_ms);
            if(injected && last.v.norm()<1e-9 && last.a.norm()<1e-8) ++stopped_during_fallback;
            Feedback feedback{};feedback.state=state;feedback.reference=last;feedback.sequence=plan.sequence;
            const auto ack=acknowledgement(command,feedback,plan,model,limits,false,"budget_brake");
            assert(ack["accepted_sequence"]==step && ack["command_applied"]==false);
            assert(ack["trajectory_sequence"]==plan.sequence);
        }
        if(injected) assert(!applied);
    }
    assert(installed>1000 && budget_fallbacks>=160 && stopped_during_fallback>20);
    assert(max_jerk<=10.+.02);
    const auto stopped=plan.at(previous_ms+3000);
    assert(stopped.v.norm()<1e-9 && stopped.a.norm()<1e-8);
    // Reverse/resume from the held target after a completed fallback.
    Command resume{4000,1,true,Vector6::Zero()};resume.action[0]=-1.;
    const auto next=prepare(resume,plan,previous_ms+3100,model,state,limits,initial,envelope);
    assert(next && (next->at(previous_ms+3100).q-stopped.q).norm()<1e-9);
    std::cout<<Json({{"stress_virtual_seconds",180},{"installed_plans",installed},
        {"budget_fallbacks",budget_fallbacks},{"constraint_fallbacks",constraint_fallbacks},
        {"stopped_during_injected_fallback",stopped_during_fallback},
        {"max_planning_ms",max_ms},{"max_joint_jerk_rad_s3",max_jerk},
        {"hardware_opened",false}}).dump()<<'\n';
}
int main(int argc,char** argv) {
    // Protocol integration endpoint for the real Python GripperBridge. Uses
    // only FakeGripper; deliberately reproduces the Hand's 100 ms feedback.
    if(argc==4 && std::string(argv[1])=="--gripper") {
        FakeGripper gripper;gripper.read_delay_ms=100;gripper.duration_ms=250;
        return gripper_loop(std::stoi(argv[2]),read(argv[3]),gripper);
    }
    using namespace wide_teleop;
    teleop::CycleStatistics statistics;
    for(int n=0;n<60001;++n) {
        teleop::CycleTiming cycle{};
        cycle.robot_period_ms=n==30000 ? 2 : 1;
        cycle.host_interval_ns=n==30000 ? 2000000 : 1000000;
        cycle.callback_duration_ns=12000;
        cycle.command_success_rate=n==30000 ? .99 : 1.;
        cycle.cpu=6;
        statistics.observe(cycle);
    }
    assert(statistics.count==60001 && statistics.robot_periods_over_1ms==1);
    assert(statistics.max_robot_period_ms==2 && statistics.max_host_interval_ns==2000000);
    assert(statistics.max_callback_duration_ns==12000 && statistics.min_command_success_rate==.99);
    assert(statistics.cpu_migrations==0 && statistics.first_cpu==6 && statistics.last_cpu==6);
    const Vector7 zero=Vector7::Zero(),low=Vector7::Constant(-10.),high=Vector7::Constant(10.);
    const Reference origin{zero,zero,zero};
    const Vector7 goal=Vector7::Constant(.12);
    auto p=Quintic::transition(origin,goal,.6);
    assert(p.at(0).q.norm()==0. && p.at(0).v.norm()==0. && p.at(0).a.norm()==0.);
    assert(p.at(.6).v.isApprox(goal) && p.at(.6).a.norm()<1e-12);
    assert(p.bounded(low,high,.12,.4,2.01));
    const auto prefix=p.prefix(.1);
    for(int n=0;n<=100;++n) {
        const auto original=p.at(n*.001),shortened=prefix.at(n*.001);
        assert((original.q-shortened.q).norm()<1e-12);
        assert((original.v-shortened.v).norm()<1e-12);
        assert((original.a-shortened.a).norm()<1e-10);
    }
    rejects([&]{p.prefix(0.);});
    rejects([&]{p.prefix(.7);});
    assert(!p.bounded(low,high,.119,.4,2.01));
    assert(!p.bounded(low,Vector7::Constant(.01),1.,10.,100.));
    Eigen::Matrix<double,7,3> control=Eigen::Matrix<double,7,3>::Zero();
    control.col(1).setConstant(2.);
    assert(!Quintic::within<3>(control,1.,0)); // Coarse hull rejects; actual peak is 1.
    assert(Quintic::within<3>(control,1.));
    assert(!Quintic::within<3>(control,.999)); // Do not miss an interior extremum.
    control(0,0)=std::numeric_limits<double>::quiet_NaN();
    assert(!Quintic::within<3>(control,10.));
    // Replan while moving: position, velocity and acceleration all match.
    const auto moving=p.at(.173);
    const auto reverse=Quintic::transition(moving,-goal,.8);
    assert(reverse.at(0).q.isApprox(moving.q));
    assert(reverse.at(0).v.isApprox(moving.v));
    assert(reverse.at(0).a.isApprox(moving.a));
    const auto brake=Quintic::transition(moving,zero,.6);
    assert(brake.at(.6).v.norm()<1e-12 && brake.at(.6).a.norm()<1e-12);
    assert((brake.at(.6).q-moving.q).norm()>0.); // Smooth stopping has travel.
    for(double t=.001;t<.599;t+=.001) {
        const auto sample=p.at(t),before=p.at(t-1e-5),after=p.at(t+1e-5);
        assert(((after.q-before.q)/2e-5-sample.v).norm()<1e-8);
        assert(((after.v-before.v)/2e-5-sample.a).norm()<1e-8);
    }
    Reference nan=origin;nan.q[0]=std::numeric_limits<double>::quiet_NaN();
    rejects([&]{Quintic::transition(nan,zero,.6);});
    rejects([&]{Quintic::transition(origin,zero,0.);});
    teleop::Queue<int,4> queue;
    assert(queue.push(1) && queue.push(2) && queue.push(3) && !queue.push(4));
    int item;assert(queue.pop(item) && item==1);assert(queue.push(4));
    for(int expected:{2,3,4}) assert(queue.pop(item) && item==expected);
    assert(!queue.pop(item));
    gripper_protocol_test();
    gripper_slow_feedback_test();
    realtime_failure_test();
    scheduling_and_shutdown_test();
    if(argc==4 || argc==5) {
        const auto old=read(argv[1]),snapshot=read(argv[2]),config=read(argv[3]);
        franka::RobotState state{};
        state.q=snapshot.at("q").get<JointArray>();state.q_d=state.q;
        state.F_T_EE=snapshot.at("F_T_EE").get<std::array<double,16>>();
        state.EE_T_K=snapshot.at("EE_T_K").get<std::array<double,16>>();
        franka::Model model(old.at("model_description").get<std::string>());
        const JointVelocityEnvelope envelope(old.at("model_description").get<std::string>());
        mixed_motion_regression(model,state,config,envelope);
        fallback_stress(model,state,config,envelope);
        if(argc==5) recorded_replay(model,state,config,read(argv[4]),envelope);
        Limits limits(config);
        for(const auto& field:std::initializer_list<std::pair<const char*,double>>{
                {"linear_speed_m_s",.101},{"angular_speed_rad_s",.501},
                {"force_limit_N",50.01},{"torque_limit_Nm",40.01},
                {"tracking_error_rad",.011},{"joint_jerk_rad_s3",20.1},{"smoothing_seconds",.09}}) {
            auto invalid=config;invalid[field.first]=field.second;
            rejects([&]{Limits rejected(invalid);});
        }
        auto invalid=config;invalid["workspace_offset_low"][0]=-1.01;
        rejects([&]{Limits rejected(invalid);});
        invalid=config;invalid["collision_profile"]="libfranka_0_20_5_examples";
        rejects([&]{Limits rejected(invalid);});
        const auto start=kinematics(model,state,Eigen::Map<const Vector7>(state.q.data()),limits).tcp;
        limits.initialize_workspace(start);
        // Force/torque protection remains active during all camera/stop paths.
        auto protected_state=state;
        protected_state.O_T_EE=model.pose(franka::Frame::kEndEffector,state.q,state.F_T_EE,state.EE_T_K);
        const Reference hold{Eigen::Map<const Vector7>(state.q.data()),zero,zero};
        fast_check(protected_state,hold,limits,start);
        protected_state.K_F_ext_hat_K[3]=3.005;
        rejects([&]{fast_check(protected_state,hold,limits,start);});
        protected_state.K_F_ext_hat_K={10.01,0.,0.,0.,0.,0.};
        rejects([&]{fast_check(protected_state,hold,limits,start);});
        auto corner=start;corner.block<3,1>(0,3)+=Eigen::Vector3d(.59,.59,.59);
        limits.pose(corner,start); // Box corner is not cut off by an old radius.
        corner(2,3)+=.02;rejects([&]{limits.pose(corner,start);});
        double max_planning_ms=0,max_velocity=0,max_acceleration=0,max_jerk=0,max_linear=0;
        int plans=0;
        for(int axis=0;axis<6;++axis) {
            Reference initial{Eigen::Map<const Vector7>(state.q.data()),zero,zero};
            Plan plan{Quintic::transition(initial,zero,.6),0,-1,0,false};
            Reference last=initial;
            uint64_t previous_ms=0;
            // Ramp, cruise, reverse, release; all six directions independently.
            for(int step=0;step<100;++step) {
                Command input{step,1,true,Vector6::Zero()};
                input.action[axis]=step<35 ? 1. : (step<65 ? -1. : 0.);
                const uint64_t scheduled=25+50*step;
                const auto before=plan.at(scheduled);
                const auto began=now_ns();
                if(step<=65) {
                    const auto next=prepare(input,plan,scheduled,model,state,limits,start,envelope).value();
                    max_planning_ms=std::max(max_planning_ms,(now_ns()-began)/1e6);
                    assert((next.at(scheduled).q-before.q).norm()<1e-9);
                    assert((next.at(scheduled).v-before.v).norm()<1e-9);
                    assert((next.at(scheduled).a-before.a).norm()<1e-8);
                    // Check the OLD polynomial up to the exact splice time.
                    for(uint64_t t=previous_ms+1;t<=scheduled;++t) {
                        const auto ref=plan.at(t);
                        const auto k=kinematics(model,state,ref.q,limits);
                        limits.pose(k.tcp,start);
                        max_linear=std::max(max_linear,(k.jac*ref.v).head<3>().norm());
                        max_velocity=std::max(max_velocity,ref.v.cwiseAbs().maxCoeff());
                        max_acceleration=std::max(max_acceleration,ref.a.cwiseAbs().maxCoeff());
                        max_jerk=std::max(max_jerk,((ref.a-last.a)/.001).cwiseAbs().maxCoeff());
                        last=ref;
                    }
                    plan=next;previous_ms=scheduled;++plans;
                }
            }
            assert(plan.curve.at(plan.curve.duration).v.norm()<1e-9);
            assert(plan.curve.at(plan.curve.duration).a.norm()<1e-9);
        }
        assert(max_velocity<=limits.joint_speed+1e-8);
        assert(max_acceleration<=limits.audit.at("joint_acceleration_rad_s2").get<double>()+1e-8);
        assert(max_jerk<=limits.audit.at("joint_jerk_rad_s3").get<double>()+.02);
        assert(max_linear<=limits.linear+1e-5);
        std::cout<<Json({{"offline_plans",plans},{"max_planning_ms",max_planning_ms},
            {"max_joint_speed_rad_s",max_velocity},{"max_joint_acceleration_rad_s2",max_acceleration},
            {"max_joint_jerk_rad_s3",max_jerk},{"max_linear_m_s",max_linear},
            {"hardware_opened",false}}).dump(2)<<'\n';
    }
    std::cout<<"Quintic endpoints/C2 splices/derivative bounds/braking/mailbox: passed; no hardware\n";
}
