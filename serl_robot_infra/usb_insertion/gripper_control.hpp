#pragma once
#include <franka/gripper.h>

// Used only by the non-real-time gripper process. No Robot object is created.
template <class Gripper> int gripper_loop(int fd,const Json& config,Gripper& gripper) {
    const auto& c=config.at("gripper");
    const double opening=positive(c,"open_width_m",.08);
    const double speed=positive(c,"speed_m_s",.05);
    const double force=positive(c,"force_N",40.);
    const double closing=c.at("close_width_m").get<double>();
    require(std::isfinite(closing) && closing>=0 && closing<opening,"Invalid closing width");
    const double inner=positive(c,"epsilon_inner_m",.08),outer=positive(c,"epsilon_outer_m",.08);
    auto state=gripper.readOnce();
    require(state.max_width>0 && opening<=state.max_width+.001,"Gripper not homed or opening exceeds measured max");
    std::atomic<bool> busy{false},stopping{false},reader_stop{false};
    std::thread operation,stop_operation;
    teleop::Queue<Json,8> results,stop_results;
    struct Feedback {franka::GripperState state;long long received;};
    teleop::Queue<Feedback,32> feedback;
    teleop::PublishedFailure reader_failure;
    feedback.push({state,now_ns()});
    // readOnce waits for a device update (about 100 ms on this Hand).
    // It must never delay local IPC acknowledgements or heartbeats.
    // Only this reader calls readOnce; libfranka permits concurrent commands.
    std::thread reader([&] {
        try {
            while(!reader_stop) {
                auto next=gripper.readOnce();
                if(reader_stop) break;
                require(feedback.push({next,now_ns()}),"Gripper feedback queue full");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }catch(...) {reader_failure.publish(std::current_exception(),now_ns());}
    });
    long long last_sequence=-1,heartbeat=now_ns(),started=0,stop_started=0;
    bool shutting_down=false;
    auto finish=[&] {
        reader_stop=true;
        if(stop_operation.joinable()) stop_operation.join();
        if(busy) {try {gripper.stop();}catch(...) {}}
        if(operation.joinable()) operation.join();
        if(reader.joinable()) reader.join();
    };
    try {
        while(!interrupted && !shutting_down) {
            require(now_ns()-heartbeat<500000000,"Gripper client heartbeat expired");
            require(!busy || now_ns()-started<10000000000LL,"Gripper operation exceeded 10 seconds");
            require(!stopping || now_ns()-stop_started<10000000000LL,"Gripper stop exceeded 10 seconds");
            if(const auto failure=reader_failure.get();failure.error) std::rethrow_exception(failure.error);
            Json result;
            while(results.pop(result)) send_json(fd,result);
            while(stop_results.pop(result)) send_json(fd,result);
            Feedback latest;
            while(feedback.pop(latest)) {
                state=latest.state;
                send_json(fd,{{"type","gripper_state"},{"received_ns",latest.received},
                    {"device_time_ms",state.time.toMSec()},{"width_m",state.width},
                    {"max_width_m",state.max_width},{"is_grasped",state.is_grasped},
                    {"temperature",state.temperature},{"busy",busy.load() || stopping.load()}});
            }
            char buffer[8192];
            for(int i=0;i<32;++i) {
                const auto size=recv(fd,buffer,sizeof(buffer),MSG_DONTWAIT);
                if(size<0 && (errno==EAGAIN || errno==EWOULDBLOCK)) break;
                require(size>0 && size<static_cast<ssize_t>(sizeof(buffer)),"Gripper IPC disconnected");
                const auto request=Json::parse(buffer,buffer+size);
                const auto stamp=request.at("sent_monotonic_ns").get<long long>();
                const std::string command=request.at("command");
                if(command=="heartbeat") {
                    // Connection setup can take longer than one heartbeat.
                    // Discard old heartbeats without replaying any operation.
                    if(stamp>0 && stamp<=now_ns() && now_ns()-stamp<=200000000) heartbeat=now_ns();
                    continue;
                }
                require(stamp>0 && stamp<=now_ns() && now_ns()-stamp<=200000000,"Stale gripper request");
                heartbeat=now_ns();
                if(command=="shutdown") {shutting_down=true;break;}
                const auto sequence=request.at("sequence").get<long long>();
                require(sequence>last_sequence,"Replayed gripper command");
                last_sequence=sequence;
                require(command=="open" || command=="close" || command=="stop","Unknown gripper command");
                if(command=="stop") {
                    const bool accepted=!stopping;
                    send_json(fd,{{"type","gripper_ack"},{"sequence",sequence},{"command",command},
                                 {"accepted_ns",now_ns()},{"accepted",accepted}});
                    if(!accepted) continue;
                    if(stop_operation.joinable()) stop_operation.join();
                    stopping=true;stop_started=now_ns();
                    stop_operation=std::thread([&,sequence,command] {
                        Json value={{"type","gripper_result"},{"sequence",sequence},{"command",command}};
                        try {value["success"]=gripper.stop();}
                        catch(const std::exception& e) {value["success"]=false;value["error"]=e.what();}
                        value["completed_ns"]=now_ns();
                        if(!stop_results.push(value)) interrupted=1;
                        stopping=false;
                    });
                    continue;
                }
                if(busy || stopping) {
                    send_json(fd,{{"type","gripper_ack"},{"sequence",sequence},{"command",command},
                                 {"accepted_ns",now_ns()},{"accepted",false},{"reason","gripper_busy"}});
                    continue;
                }
                if(operation.joinable()) operation.join();
                busy=true;started=now_ns();
                send_json(fd,{{"type","gripper_ack"},{"sequence",sequence},{"command",command},
                             {"accepted_ns",now_ns()},{"accepted",true},
                             {"width_before_m",state.width},{"target_width_m",command=="open" ? opening : closing},
                             {"request_age_ms",(now_ns()-stamp)/1e6}});
                operation=std::thread([&,sequence,command] {
                    Json result={{"type","gripper_result"},{"sequence",sequence},{"command",command}};
                    try {
                        result["success"]=command=="open" ? gripper.move(opening,speed) :
                            gripper.grasp(closing,speed,force,inner,outer);
                    }catch(const std::exception& e) {result["success"]=false;result["error"]=e.what();}
                    result["completed_ns"]=now_ns();
                    if(!results.push(result)) interrupted=1;
                    busy=false;
                });
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }catch(...) {finish();throw;}
    finish();
    return 0;
}

int run_gripper(int fd,const Json& config) {
    const char* host=std::getenv("FR3_ROBOT_HOST");require(host && *host,"Set FR3_ROBOT_HOST");
    franka::Gripper gripper(host);
    return gripper_loop(fd,config,gripper);
}
