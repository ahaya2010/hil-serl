// Read-only FCI timing diagnostic. Never enables a controller or sends a target.
#include <franka/robot.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sched.h>
#include <thread>
#include <time.h>
#include <vector>

using Json=nlohmann::json;
long long clock_ns(clockid_t clock=CLOCK_MONOTONIC) {
    timespec t{};clock_gettime(clock,&t);return t.tv_sec*1000000000LL+t.tv_nsec;
}
int main(int argc,char** argv) {
    if((argc!=2 && argc!=3) || !std::getenv("FR3_ROBOT_HOST")) return 2;
    int duration=60;
    if(argc==3) {
        try {duration=std::stoi(argv[2]);}catch(const std::exception&) {return 2;}
        if(duration<5 || duration>60) return 2;
    }
    Json report={{"motion_enabled",false},{"duration_requested_s",duration}};
    std::atomic<bool> done{false};
    std::vector<double> scheduler;
    Json scheduler_events=Json::array();
    std::thread probe([&] {
        auto previous=clock_ns();
        while(!done) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const auto now=clock_ns();
            const double gap=(now-previous)/1e6;
            scheduler.push_back(gap);
            if(gap>5 && scheduler_events.size()<1000)
                scheduler_events.push_back({{"monotonic_ns",now},{"gap_ms",gap},{"cpu",sched_getcpu()}});
            previous=now;
        }
    });
    std::vector<double> read_times,gaps;
    Json events=Json::array();
    std::string error;
    try {
        franka::Robot robot(std::getenv("FR3_ROBOT_HOST"),franka::RealtimeConfig::kIgnore);
        auto state=robot.readOnce();
        report["initial_mode"]=static_cast<int>(state.robot_mode);
        const auto began=clock_ns();
        auto previous=began;
        auto robot_time=state.time.toMSec();
        size_t mode_changes=0;
        while(clock_ns()-began<duration*1000000000LL) {
            const auto before=clock_ns(),cpu_before=clock_ns(CLOCK_THREAD_CPUTIME_ID);
            const int core_before=sched_getcpu();
            state=robot.readOnce();
            const auto after=clock_ns(),cpu_after=clock_ns(CLOCK_THREAD_CPUTIME_ID);
            const double read_ms=(after-before)/1e6,gap_ms=(after-previous)/1e6;
            read_times.push_back(read_ms);gaps.push_back(gap_ms);
            if(gap_ms>5 && events.size()<1000)
                events.push_back({{"monotonic_ns",after},{"read_wall_ms",read_ms},
                    {"read_cpu_ms",(cpu_after-cpu_before)/1e6},{"loop_gap_ms",gap_ms},
                    {"robot_time_gap_ms",state.time.toMSec()-robot_time},
                    {"cpu_before",core_before},{"cpu_after",sched_getcpu()}});
            if(state.robot_mode!=franka::RobotMode::kIdle) ++mode_changes;
            previous=after;robot_time=state.time.toMSec();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        report["non_idle_samples"]=mode_changes;
        report["final_mode"]=static_cast<int>(state.robot_mode);
        report["final_has_errors"]=static_cast<bool>(state.current_errors);
        report["elapsed_s"]=(clock_ns()-began)/1e9;
    } catch(const std::exception& e) {error=e.what();}
    done=true;probe.join();
    auto stats=[](std::vector<double> values) -> Json {
        if(values.empty()) return nullptr;
        std::sort(values.begin(),values.end());
        return {{"samples",values.size()},{"max_ms",values.back()},
                {"p99_ms",values[static_cast<size_t>((values.size()-1)*.99)]},
                {"over_40_ms",std::count_if(values.begin(),values.end(),[](double v){return v>40;})}};
    };
    report["error"]=error;report["read"]=stats(read_times);report["loop"]=stats(gaps);
    report["scheduler_probe"]=stats(scheduler);report["events"]=events;
    report["scheduler_events"]=scheduler_events;
    std::ofstream output(argv[1]);output<<report.dump(2)<<'\n';
    report.erase("events");report.erase("scheduler_events");
    std::cout<<report.dump(2)<<'\n';
    return error.empty()?0:1;
}
