// Offline velocity response and bounded asynchronous trace regression.
#define WIDE_TELEOP_NO_MAIN
#include "../serl_robot_infra/usb_insertion/wide_teleop.cpp"
#include <cassert>

int main(int argc,char** argv) {
    assert(argc==2);
    using namespace wide_teleop;
    const std::string output=argv[1];
    const Vector7 zero=Vector7::Zero();
    Reference origin{zero,zero,zero};
    Quintic old=Quintic::transition(origin,zero,.6),current=old;
    std::ofstream curve(output+"/step-response.jsonl");assert(curve);
    uint64_t began=0;
    double old_peak=0,new_peak=0,new_min=0,old_90=-1,new_90=-1;
    Reference last=origin;
    for(uint64_t ms=0;ms<=5000;++ms) {
        auto a=old.at((ms-began)*.001),b=current.at((ms-began)*.001);
        if(ms<3000 && ms%50==0) {
            const auto velocity=Vector7::Constant(.1);
            old=Quintic::transition(a,velocity,.6).prefix(.1);
            current=Quintic::velocity_response(b,velocity,.6,.1);
            began=ms;
            assert((current.at(0).q-b.q).norm()<1e-12);
            assert((current.at(0).v-b.v).norm()<1e-12);
            assert((current.at(0).a-b.a).norm()<1e-10);
        } else if(ms==3000) {
            old=Quintic::transition(a,zero,.6);
            current=Quintic::transition(b,zero,.6);began=ms;
        }
        if(ms<3000) {
            old_peak=std::max(old_peak,a.v[0]);new_peak=std::max(new_peak,b.v[0]);
            new_min=std::min(new_min,b.v[0]);
            if(old_90<0 && a.v[0]>=.09) old_90=ms*.001;
            if(new_90<0 && b.v[0]>=.09) new_90=ms*.001;
        }
        if(ms) assert(((b.a-last.a)/.001).cwiseAbs().maxCoeff()<10.);
        last=b;
        curve<<Json({{"t",ms*.001},{"old_v",a.v[0]},{"new_v",b.v[0]},
            {"old_a",a.a[0]},{"new_a",b.a[0]}}).dump()<<'\n';
    }
    assert(old_peak>.1001 && new_peak<=.100001 && new_min>=-1e-8);
    assert(new_90>0 && new_90<1.1 && last.v.norm()<1e-8);

    // End-to-end file header, chronological payload and final queue drain.
    auto trace=std::make_unique<teleop::MotionTrace>(output+"/trace-fixture.bin",
        Json{{"simulation",true},{"purpose","offline writer test, not real motion"}});
    franka::RobotState state{};
    double submit_max_us=0.;
    for(uint64_t ms=0;ms<2500;++ms) {
        state.time=franka::Duration(ms);state.q[0]=ms*.00001;
        const auto start=now_ns();trace->submit(state,last,start,ms/50);
        submit_max_us=std::max(submit_max_us,(now_ns()-start)/1e3);
    }
    trace->finish();
    const auto audit=trace->audit();assert(audit.at("records")==2500 && audit.at("dropped")==0);
    assert(audit.at("complete")==true);
    std::cout<<Json({{"hardware_opened",false},{"old_step_peak_velocity",old_peak},
        {"new_step_peak_velocity",new_peak},{"old_time_to_90_percent_s",old_90},
        {"new_time_to_90_percent_s",new_90},{"trace",audit},
        {"max_trace_submit_us_non_realtime_microbenchmark",submit_max_us}}).dump(2)<<'\n';
}
