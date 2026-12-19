#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace teleop {
struct Failure {
    std::exception_ptr error;
    long long detected_ns{};
};

// One publisher, immutable after publication. The supervisor can inspect an
// exception before libfranka finishes its potentially blocking cancelMotion.
class PublishedFailure {
    Failure value_;
    std::atomic<bool> ready_{false};
public:
    void publish(std::exception_ptr error,long long detected_ns) noexcept {
        if(ready_.load(std::memory_order_relaxed)) return;
        value_={std::move(error),detected_ns};
        ready_.store(true,std::memory_order_release);
    }
    Failure get() const noexcept {
        return ready_.load(std::memory_order_acquire) ? value_ : Failure{};
    }
};

template <class F,class Clock>
auto capture_callback_failure(PublishedFailure& failure,Clock&& clock,F&& callback)
    -> decltype(callback()) {
    try {return callback();}
    catch(...) {
        failure.publish(std::current_exception(),clock());
        throw;
    }
}

inline std::string failure_text(const std::exception_ptr& error) {
    if(!error) return {};
    try {std::rethrow_exception(error);}
    catch(const std::exception& e) {return e.what();}
    catch(...) {return "Unknown native control error";}
}

// Preserve all distinct causes. In particular a late control exception must
// not disappear merely because the supervisor first noticed stale feedback.
inline std::string failure_summary(const Failure& supervisor,const Failure& callback,
                                   const Failure& control) {
    Failure first=supervisor;
    for(const auto& candidate:{callback,control})
        if(candidate.error && (!first.error || candidate.detected_ns<first.detected_ns))
            first=candidate;
    std::string result=failure_text(first.error);
    for(const auto& named:std::array<std::pair<const char*,Failure>,3>{{
            {"supervisor",supervisor},{"callback",callback},{"control exit",control}}}) {
        const auto detail=failure_text(named.second.error);
        if(!detail.empty() && result.find(detail)==std::string::npos)
            result+="; "+std::string(named.first)+": "+detail;
    }
    return result;
}

struct CycleTiming {
    long long host_ns{},host_interval_ns{},callback_duration_ns{},active_sequence=-1;
    unsigned long long robot_ms{},robot_period_ms{};
    double command_success_rate{};
    int cpu=-1;
};

// One RT writer, read after join. Constant work/storage regardless of duration.
struct CycleStatistics {
    size_t count=0,robot_periods_over_1ms=0,cpu_migrations=0;
    unsigned long long max_robot_period_ms=0;
    long long max_host_interval_ns=0,max_callback_duration_ns=0;
    double min_command_success_rate=1.;
    int first_cpu=-1,last_cpu=-1;
    void observe(const CycleTiming& cycle) noexcept {
        if(count==0) first_cpu=cycle.cpu;
        else if(last_cpu!=cycle.cpu) ++cpu_migrations;
        last_cpu=cycle.cpu;
        ++count;
        if(cycle.robot_period_ms>1) ++robot_periods_over_1ms;
        if(cycle.robot_period_ms>max_robot_period_ms) max_robot_period_ms=cycle.robot_period_ms;
        if(cycle.host_interval_ns>max_host_interval_ns) max_host_interval_ns=cycle.host_interval_ns;
        if(cycle.callback_duration_ns>max_callback_duration_ns)
            max_callback_duration_ns=cycle.callback_duration_ns;
        if(cycle.command_success_rate<min_command_success_rate)
            min_command_success_rate=cycle.command_success_rate;
    }
};

// The real-time thread is the only writer. Read only AFTER joining that thread.
// Fixed storage, no allocation, JSON, disk, socket or locking in a callback.
template <size_t N> struct CycleTrace {
    std::array<CycleTiming,N> samples{};
    size_t count=0;
    CycleTiming& append(const CycleTiming& sample) noexcept {
        auto& slot=samples[count%N];slot=sample;++count;return slot;
    }
    size_t size() const noexcept {return count<N ? count : N;}
    const CycleTiming& at(size_t i) const noexcept {
        return samples[((count>N ? count-N : 0)+i)%N];
    }
};
}  // namespace teleop
