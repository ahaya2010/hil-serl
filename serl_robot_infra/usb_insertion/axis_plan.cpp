// Read-only kinematic check; no control handler or parameter writes.
#define main bridge_main_not_called
#include "native_bridge.cpp"
#undef main
int main(int argc,char** argv) {
    try {
        require(argc==2,"Provide limits JSON");
        std::ifstream file(argv[1]); Json config; file>>config; Limits limits(config);
        const char* host=std::getenv("FR3_ROBOT_HOST"); require(host && *host,"Need robot host");
        franka::Robot robot(host,franka::RealtimeConfig::kIgnore);
        auto model=robot.loadModel(); const auto state=robot.readOnce();
        const auto start=transform(state.O_T_EE);
        limits.state(state,start); require(state.robot_mode==franka::RobotMode::kIdle,"Need Idle");
        Vector7 q=Eigen::Map<const Vector7>(state.q.data());
        Json waypoints=Json::array();
        for(int axis=0;axis<3;++axis) for(int sign : {1,-1}) for(int leg=0;leg<2;++leg) {
            for(int step=1;step<=50;++step) {
                auto goal=start; goal(axis,3)+=sign*.001*(leg==0 ? step : 50-step);
                bool reached=false;
                for(int iteration=0;iteration<40;++iteration) {
                    std::array<double,7> values{};Eigen::Map<Vector7>(values.data())=q;
                    const auto pose=transform(model.pose(franka::Frame::kEndEffector,values,state.F_T_EE,state.EE_T_K));
                    Vector6 error;error.head<3>()=goal.block<3,1>(0,3)-pose.block<3,1>(0,3);
                    const Eigen::AngleAxisd rotation(goal.block<3,3>(0,0)*pose.block<3,3>(0,0).transpose());
                    error.tail<3>()=rotation.axis()*rotation.angle();
                    if(error.head<3>().norm()<1e-5 && error.tail<3>().norm()<1e-4) {reached=true;break;}
                    const auto j=model.zeroJacobian(franka::Frame::kEndEffector,values,state.F_T_EE,state.EE_T_K);
                    const Matrix67 jac=Eigen::Map<const Matrix67>(j.data());
                    Vector7 delta=jac.transpose()*(jac*jac.transpose()+.0001*Eigen::Matrix<double,6,6>::Identity()).ldlt().solve(error);
                    require(delta.allFinite() && delta.cwiseAbs().maxCoeff()<.02,"IK step too large");
                    q+=delta;
                    require((q.array()>=limits.qlow.array()).all() && (q.array()<=limits.qhigh.array()).all(),"IK joint limit");
                }
                require(reached,"IK did not converge");
            }
            waypoints.push_back({{"axis",axis},{"sign",sign},{"return",leg==1}});
        }
        std::cout<<Json({{"ok",true},{"motion_started",false},{"waypoints",waypoints},
                         {"note","Kinematic feasibility only; clearance supplied by operator"}}).dump(2)<<'\n';
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
