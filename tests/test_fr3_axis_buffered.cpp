// Buffer shape and derivative tests. Never constructs a Robot.
#define AXIS_BUFFERED_NO_MAIN
#include "../serl_robot_infra/usb_insertion/axis_buffered.cpp"
#include <cassert>
int main(int argc,char** argv) {
    using namespace axis_buffered;
    const Joint from={0.,0.,0.,-1.,0.,1.,0.};
    const Joint to={.01,-.002,.004,-1.006,0.,1.003,-.008};
    const Pose pose=pose_array(Eigen::Matrix4d::Identity());
    Json plan={{"start_q_d",from},{"start",pose},{"joint_velocity_rad_s",.045},
        {"points",Json::array({{{"q",from},{"pose",pose},{"segment",0}},
                               {{"q",to},{"pose",pose},{"segment",1}}})},
        {"segments",Json::array({{{"name","hold"},{"goal",pose}},
            {{"name","test"},{"goal",pose},{"end_index",1}}})}};
    const auto buffer=build_buffer(plan);
    assert(buffer.size()==2 && buffer[0].samples.size()==1);
    assert(buffer[1].samples.front()==from && buffer[1].samples.back()==to);
    for(const auto& q:buffer[1].samples) {
        const double fraction=q[0]/to[0];
        assert(fraction>=0 && fraction<=1);
        for(size_t i=0;i<7;++i) {
            assert(q[i]>=std::min(from[i],to[i])-1e-12 && q[i]<=std::max(from[i],to[i])+1e-12);
            assert(std::abs(q[i]-(from[i]+fraction*(to[i]-from[i])))<1e-12);
        }
    }
    assert(build_buffer(plan,true).size()==1);
    const auto directory=std::filesystem::temp_directory_path()/("fr3-buffer-test-"+std::to_string(now_ns()));
    std::filesystem::create_directory(directory);
    auto report=save_buffer(buffer,directory);
    assert(report.at("max_joint_velocity_rad_s").get<double>()<=.04501);
    if(argc==2) {
        const auto real=read_json(std::filesystem::path(argv[1])/"plan.json");
        report=save_buffer(build_buffer(real),directory);
        assert(report.at("max_joint_velocity_rad_s").get<double>()<=real.at("joint_velocity_rad_s").get<double>()+1e-8);
    }
    std::cout<<report.dump(2)<<"\nSynchronized interpolation remains inside every joint interval; no hardware\n";
    std::filesystem::remove_all(directory);
}
