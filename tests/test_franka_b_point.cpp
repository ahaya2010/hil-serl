#define FRANKA_POINT_TEST
#include "../serl_robot_infra/usb_insertion/point_probe.cpp"
#include <cassert>
template<class F> void rejects_point(F f) {bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}assert(rejected);}
int main(int argc,char** argv) {
    for(double speed : {.004,.006}) {
        PoseSpeedCheck check;
        if(speed<.005) {
            for(int n=0;n<=20;++n) {Eigen::Matrix4d p=Eigen::Matrix4d::Identity();p(2,3)=speed*n*.01;check.update(n*.01,p);}
        } else rejects_point([&]{for(int n=0;n<=20;++n){Eigen::Matrix4d p=Eigen::Matrix4d::Identity();p(2,3)=speed*n*.01;check.update(n*.01,p);}});
    }
    PoseSpeedCheck angular;
    rejects_point([&]{for(int n=0;n<=20;++n){Eigen::Matrix4d p=Eigen::Matrix4d::Identity();p.block<3,3>(0,0)=Eigen::AngleAxisd(.006*n*.01,Eigen::Vector3d::UnitX()).toRotationMatrix();angular.update(n*.01,p);}});
    PoseSpeedCheck stale;stale.update(0,Eigen::Matrix4d::Identity());rejects_point([&]{stale.update(.1,Eigen::Matrix4d::Identity());});
    rejects_point([&]{plan_point(Json{},Eigen::Vector3d(0,0,.031));});
    rejects_point([&]{plan_point(Json{},Eigen::Vector3d(0,0,.0001));});
    assert(argc==2);const Json state=read_json(argv[1]);
    const Eigen::Vector3d up(.17366499303759564,.7673299973851914,.6172885429894952);
    for(double distance : {.002,.03}) {
        const auto plan=plan_point(state,up*distance);
        assert(!plan.at("reviewed").get<bool>());
        assert(plan.at("path").size()==201);
        assert(plan.at("predicted_max_lateral_m").get<double>()<.001);
        assert(plan.at("predicted_max_angle_rad").get<double>()<.005);
    }
    std::cout<<"Offline IK corridor, point distance and measured pose-speed checks passed; no hardware opened\n";
}
