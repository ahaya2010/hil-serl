// Offline model checks only. Never constructs a Robot.
#define AXIS_BUFFERED_NO_MAIN
#include "../serl_robot_infra/usb_insertion/axis_buffered.cpp"
#include <cassert>

int main(int argc,char** argv) {
    using namespace axis_buffered;
    require(argc==3,"Provide a completed run and an output directory");
    const std::filesystem::path source=argv[1],output=argv[2];
    const auto old=read_json(source/"plan.json");
    auto state=planning_snapshot(read_json(source/"after.json"));
    const Limits limits(read_json(source/"limits.json"));
    franka::Model model(old.at("model_description").get<std::string>());
    auto plan=make_plan(state,old.at("model_description"),model,limits,
                       {{"O_T_EE",old.at("origin")},{"first_leg",0}});
    plan["trajectory"]=CARTESIAN_QUINTIC;plan["draft_from_recorded_state"]=true;
    check(plan,model,state,limits);
    const auto buffer=build_cartesian_buffer(plan,model,state,limits);
    assert(buffer.size()==13);
    assert(build_cartesian_buffer(plan,model,state,limits,true).size()==1);
    double max_error=0,max_cart_speed=0,max_cart_acceleration=0;
    for(size_t i=1;i<buffer.size();++i) {
        const auto& b=buffer[i];
        assert(b.segment==i && b.segment_end);
        assert(b.samples.front()==buffer[i-1].samples.back());
        assert(b.samples.size()==b.tcp_samples.size());
        assert(b.samples.size()==static_cast<size_t>(std::llround(b.duration*1000))+1);
        const auto delta=(b.goal.block<3,1>(0,3)-b.from.block<3,1>(0,3)).eval();
        Eigen::Vector3d previous_v=Eigen::Vector3d::Zero();
        for(size_t n=0;n<b.samples.size();++n) {
            const auto target=transform(b.tcp_samples[n]);
            const auto expected=leg_pose(b.from,b.goal,smooth(double(n)/(b.samples.size()-1)));
            assert((target-expected).norm()<1e-7);
            const auto actual=transform(model.pose(franka::Frame::kEndEffector,b.samples[n],
                                                   state.F_T_EE,state.EE_T_K));
            max_error=std::max(max_error,(actual.block<3,1>(0,3)-target.block<3,1>(0,3)).norm());
            assert(corridor(actual.block<3,1>(0,3),b.from.block<3,1>(0,3),b.goal.block<3,1>(0,3))<1e-9);
            if(n) {
                const auto prev=transform(b.tcp_samples[n-1]);
                const Eigen::Vector3d v=(target.block<3,1>(0,3)-prev.block<3,1>(0,3))/.001;
                max_cart_speed=std::max(max_cart_speed,v.norm());
                max_cart_acceleration=std::max(max_cart_acceleration,((v-previous_v)/.001).norm());
                if(n>b.samples.size()/20 && n<19*b.samples.size()/20)
                    assert(v.dot(delta)>1e-8); // No intermediate stops.
                previous_v=v;
            }
        }
        const auto d=derivatives(b);
        assert(d.velocity<=.095 && d.acceleration<=.8 && d.jerk<=40.);
    }
    assert(max_error<1e-9 && max_cart_speed<=.040001 && max_cart_acceleration<=.050001);
    std::filesystem::create_directories(output);
    save(output/"plan.json",plan);
    auto report=save_buffer(buffer,output);
    report["max_fk_position_error_m"]=max_error;
    report["max_cartesian_velocity_m_s"]=max_cart_speed;
    report["max_cartesian_acceleration_m_s2"]=max_cart_acceleration;
    save(output/"offline-test.json",report);
    std::cout<<report.dump(2)<<"\nWhole-leg quintic, continuous samples, FK and derivative bounds passed; no hardware\n";
}
