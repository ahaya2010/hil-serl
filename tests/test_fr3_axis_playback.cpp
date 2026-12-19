// No Robot object is instantiated by these tests.
#define AXIS_PLAYBACK_NO_MAIN
#include "../serl_robot_infra/usb_insertion/axis_playback.cpp"
#include <cassert>
int main() {
    using namespace axis_playback;
    assert(smooth(0)==0 && smooth(1)==1);
    double last=0.;
    for(int i=1;i<=1000;++i) {
        const double x=i/1000.,v=smooth(x);
        assert(v>=last && v<=1.);assert((v-last)/.001<=1.87501);last=v;
    }
    SnapshotQueue small(3);Snapshot a{},b{};
    a.command_index=7;assert(small.push(a));a.command_index=8;assert(small.push(a));
    assert(!small.push(a));assert(small.pop(b) && b.command_index==7);
    assert(small.pop(b) && b.command_index==8);assert(!small.pop(b));
    // A stalled consumer does not delay publishing state/control-side work.
    SnapshotQueue queue(1024);std::atomic<bool> done{false};size_t consumed=0;
    std::thread consumer([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        Snapshot s;
        while(!done || queue.head.load()!=queue.tail.load()) {
            if(queue.pop(s)) {assert(s.command_index==consumed);++consumed;}
            else std::this_thread::yield();
        }
    });
    const auto begin=now_ns();
    for(size_t i=0;i<500;++i) {a.command_index=i;assert(queue.push(a));}
    assert(now_ns()-begin<40000000);done=true;consumer.join();assert(consumed==500);
    std::cout<<"Quintic endpoints/speed and nonblocking FIFO with 100 ms stalled consumer passed; no hardware\n";
}
