#pragma once

#include <cstdio>
#include <fcntl.h>
#include <cstddef>
#include "quintic.hpp"

namespace teleop {
// Stable little-endian, packed-by-construction layout described in the header.
// No allocation, model calls, file IO or waiting in submit() / the servo.
struct MotionRecord {
    int64_t host_ns{},robot_ms{},sequence{};
    std::array<double,7> q_target{},dq_target{},ddq_target{},q{},dq{},q_d{},dq_d{},ddq_d{},
                         tau_J{},tau_J_d{},tau_ext_hat_filtered{};
    std::array<double,16> O_T_EE{},O_T_EE_d{};
    std::array<double,6> K_F_ext_hat_K{},O_F_ext_hat_K{};
    double control_command_success_rate{};
};
static_assert(sizeof(MotionRecord)==1000 && offsetof(MotionRecord,q_target)==24);

class MotionTrace {
    Queue<MotionRecord,8192> queue;
    std::atomic<bool> done{false},failed{false};
    uint64_t dropped=0,written=0; // each owned by one thread; read after join
    std::thread writer;
    FILE* file=nullptr;
    std::string path,error;
public:
    MotionTrace(const std::string& output,const Json& metadata):path(output) {
        if(path.empty()) return;
        const uint16_t endian=1;
        require(*reinterpret_cast<const unsigned char*>(&endian)==1,"Motion trace requires little endian");
        const int fd=open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0644);
        require(fd>=0,"Cannot exclusively create motion trace");
        file=fdopen(fd,"wb");
        if(!file) {close(fd);throw std::runtime_error("Cannot open motion trace stream");}
        try {
            Json fields=Json::array();
            for(const char* name:{"host_ns","robot_ms","sequence"}) fields.push_back({name,"<i8",1});
            for(const char* name:{"q_target","dq_target","ddq_target","q","dq","q_d","dq_d","ddq_d",
                                 "tau_J","tau_J_d","tau_ext_hat_filtered"}) fields.push_back({name,"<f8",7});
            for(const char* name:{"O_T_EE","O_T_EE_d"}) fields.push_back({name,"<f8",16});
            for(const char* name:{"K_F_ext_hat_K","O_F_ext_hat_K"}) fields.push_back({name,"<f8",6});
            fields.push_back({"control_command_success_rate","<f8",1});
            auto header=metadata;
            header["schema"]="fr3-motion-trace-v1";header["fields"]=fields;
            header["record_bytes"]=sizeof(MotionRecord);header["nominal_hz"]=1000;
            header["q_target_semantics"]="callback_return_before_libfranka_filter_and_rate_limit";
            header["q_d_semantics"]="robot_feedback_internal_desired_at_callback_not_same_cycle_wire_command";
            const auto encoded=header.dump();const uint64_t length=encoded.size();
            require(fwrite("FR3TRC1\n",1,8,file)==8 && fwrite(&length,8,1,file)==1 &&
                    fwrite(encoded.data(),1,length,file)==length && fflush(file)==0,"Cannot write trace header");
            writer=std::thread([this] {
                try {
                    MotionRecord row;
                    auto last_flush=Clock::now();
                    while(true) {
                        // Observe done BEFORE draining so the final producer
                        // publication is always drained before exit.
                        const bool finished=done.load(std::memory_order_acquire);
                        while(queue.pop(row)) {
                            require(fwrite(&row,sizeof(row),1,file)==1,"Motion trace write failed");
                            ++written;
                        }
                        if(finished) break;
                        if(Clock::now()-last_flush>std::chrono::seconds(1)) {
                            require(fflush(file)==0,"Motion trace flush failed");last_flush=Clock::now();
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    }
                    require(fflush(file)==0,"Motion trace final flush failed");
                }catch(const std::exception& e) {error=e.what();failed=true;}
            });
        }catch(...) {fclose(file);file=nullptr;throw;}
    }
    void submit(const franka::RobotState& s,const Reference& ref,long long host,long long sequence) {
        if(!file) return;
        MotionRecord row;
        row.host_ns=host;row.robot_ms=s.time.toMSec();row.sequence=sequence;
        Eigen::Map<Joint>(row.q_target.data())=ref.q;
        Eigen::Map<Joint>(row.dq_target.data())=ref.v;
        Eigen::Map<Joint>(row.ddq_target.data())=ref.a;
        row.q=s.q;row.dq=s.dq;row.q_d=s.q_d;row.dq_d=s.dq_d;row.ddq_d=s.ddq_d;
        row.tau_J=s.tau_J;row.tau_J_d=s.tau_J_d;row.tau_ext_hat_filtered=s.tau_ext_hat_filtered;
        row.O_T_EE=s.O_T_EE;row.O_T_EE_d=s.O_T_EE_d;
        row.K_F_ext_hat_K=s.K_F_ext_hat_K;row.O_F_ext_hat_K=s.O_F_ext_hat_K;
        row.control_command_success_rate=s.control_command_success_rate;
        // Diagnostics must never block or stop robot control. Any data loss
        // is explicit in timestamps and the final summary.
        if(failed.load(std::memory_order_relaxed) || !queue.push(row)) ++dropped;
    }
    void finish() noexcept {
        done.store(true,std::memory_order_release);
        if(writer.joinable()) writer.join();
        if(file) {
            if(fclose(file)!=0) {failed=true;error="Motion trace close failed";}
            file=nullptr;
        }
    }
    Json audit() const {
        return {{"type","motion_trace_summary"},{"enabled",!path.empty()},{"path",path},{"records",written},
            {"dropped",dropped},{"complete",!failed && dropped==0},{"error",error}};
    }
    ~MotionTrace() {finish();}
};
} // namespace teleop
