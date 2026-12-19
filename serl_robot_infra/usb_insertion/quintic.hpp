#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <Eigen/Dense>

namespace teleop {
using Joint = Eigen::Matrix<double,7,1>;
struct Reference {
    Joint q=Joint::Zero(), v=Joint::Zero(), a=Joint::Zero();
};

// Quintic Bezier/Hermite position curve. Its derivative control polygons give
// conservative continuous-time bounds, including extrema between samples.
struct Quintic {
    Eigen::Matrix<double,7,6> b=Eigen::Matrix<double,7,6>::Zero();
    double duration=.4;
    static Quintic transition(const Reference& from,const Joint& velocity,double seconds) {
        if(!from.q.allFinite() || !from.v.allFinite() || !from.a.allFinite() ||
           !velocity.allFinite() || !std::isfinite(seconds) || seconds<=0.)
            throw std::runtime_error("Invalid quintic endpoint");
        Quintic p;p.duration=seconds;
        const Joint goal=from.q+(from.v+velocity)*seconds*.5+from.a*seconds*seconds/12.;
        p.b.col(0)=from.q;
        p.b.col(1)=from.q+from.v*seconds/5.;
        p.b.col(2)=from.q+from.v*seconds*2./5.+from.a*seconds*seconds/20.;
        p.b.col(3)=goal-velocity*seconds*2./5.;
        p.b.col(4)=goal-velocity*seconds/5.;
        p.b.col(5)=goal;
        return p;
    }
    // Match the exact integrated critically damped velocity response at both
    // ends of a short quintic segment. Replanning a constant command no longer
    // repeatedly restarts a finite-horizon velocity ramp. Position, velocity
    // and acceleration still splice exactly; the existing bounds validate the
    // resulting polynomial, including its separately fitted stopping tail.
    static Quintic velocity_response(const Reference& from,const Joint& velocity,
                                     double response_seconds,double seconds) {
        if(!from.q.allFinite() || !from.v.allFinite() || !from.a.allFinite() ||
           !velocity.allFinite() || !std::isfinite(response_seconds) || response_seconds<=0. ||
           !std::isfinite(seconds) || seconds<=0.)
            throw std::runtime_error("Invalid quintic response");
        const double omega=std::sqrt(6.)/response_seconds;
        const double decay=std::exp(-omega*seconds);
        const Joint error=from.v-velocity, slope=from.a+omega*error;
        const Joint end_v=velocity+(error+slope*seconds)*decay;
        const Joint end_a=(from.a-omega*slope*seconds)*decay;
        const Joint end_q=from.q+velocity*seconds+error*(1.-decay)/omega+
            slope*(1.-(1.+omega*seconds)*decay)/(omega*omega);
        Quintic p;p.duration=seconds;
        p.b.col(0)=from.q;
        p.b.col(1)=from.q+from.v*seconds/5.;
        p.b.col(2)=from.q+from.v*seconds*2./5.+from.a*seconds*seconds/20.;
        p.b.col(3)=end_q-end_v*seconds*2./5.+end_a*seconds*seconds/20.;
        p.b.col(4)=end_q-end_v*seconds/5.;
        p.b.col(5)=end_q;
        return p;
    }
    template <int N> static Joint casteljau(Eigen::Matrix<double,7,N> points,double u) {
        for(int count=N-1;count>0;--count)
            for(int i=0;i<count;++i) points.col(i)=(1.-u)*points.col(i)+u*points.col(i+1);
        return points.col(0);
    }
    Quintic prefix(double seconds) const {
        if(!std::isfinite(seconds) || seconds<=0. || seconds>duration)
            throw std::runtime_error("Invalid quintic prefix");
        // Exact subdivision, not a new endpoint fit: preserve q/dq/ddq on
        // the whole executed interval of the original smoothing polynomial.
        Quintic result;result.duration=seconds;
        auto work=b;
        const double u=seconds/duration;
        result.b.col(0)=work.col(0);
        for(int n=5;n>0;--n) {
            for(int i=0;i<n;++i) work.col(i)=(1.-u)*work.col(i)+u*work.col(i+1);
            result.b.col(6-n)=work.col(0);
        }
        return result;
    }
    Eigen::Matrix<double,7,5> velocities() const {
        return 5./duration*(b.rightCols<5>()-b.leftCols<5>());
    }
    Eigen::Matrix<double,7,4> accelerations() const {
        const auto v=velocities();
        return 4./duration*(v.rightCols<4>()-v.leftCols<4>());
    }
    Eigen::Matrix<double,7,3> jerks() const {
        const auto a=accelerations();
        return 3./duration*(a.rightCols<3>()-a.leftCols<3>());
    }
    template <int N> static bool within(const Eigen::Matrix<double,7,N>& points,
                                       double bound,int depth=6) {
        if(!points.allFinite()) return false;
        if(points.cwiseAbs().maxCoeff()<=bound+1e-10) return true;
        if(points.col(0).cwiseAbs().maxCoeff()>bound+1e-10 ||
           points.col(N-1).cwiseAbs().maxCoeff()>bound+1e-10 || depth==0) return false;
        // A large control point is not necessarily an extremum of the curve.
        // De Casteljau subdivision tightens the convex hull without weakening
        // the continuous-time bound. Unproven intervals still fail closed.
        Eigen::Matrix<double,7,N> work=points,left,right;
        left.col(0)=work.col(0);right.col(N-1)=work.col(N-1);
        for(int n=N-1;n>0;--n) {
            for(int i=0;i<n;++i) work.col(i)=.5*(work.col(i)+work.col(i+1));
            left.col(N-n)=work.col(0);right.col(n-1)=work.col(n-1);
        }
        return within<N>(left,bound,depth-1) && within<N>(right,bound,depth-1);
    }
    bool derivatives_bounded(double v,double a,double j) const {
        return within<5>(velocities(),v) && within<4>(accelerations(),a) &&
            within<3>(jerks(),j);
    }
    Reference at(double t) const {
        const double u=std::clamp(t/duration,0.,1.);
        return {casteljau<6>(b,u),casteljau<5>(velocities(),u),casteljau<4>(accelerations(),u)};
    }
    bool bounded(const Joint& low,const Joint& high,double v,double a,double j) const {
        return b.allFinite() && (b.colwise()-low).minCoeff()>=0. &&
            (b.colwise()-high).maxCoeff()<=0. &&
            derivatives_bounded(v,a,j);
    }
};

// Fixed-capacity, single-producer/single-consumer mailbox. No mutex/allocation
// in the real-time callback, and a slow consumer fails instead of growing RAM.
template <class T,size_t N> struct Queue {
    std::array<T,N> slots{};
    std::atomic<size_t> head{0},tail{0};
    bool push(const T& value) {
        const auto h=head.load(std::memory_order_relaxed),next=(h+1)%N;
        if(next==tail.load(std::memory_order_acquire)) return false;
        slots[h]=value;head.store(next,std::memory_order_release);return true;
    }
    bool pop(T& value) {
        const auto t=tail.load(std::memory_order_relaxed);
        if(t==head.load(std::memory_order_acquire)) return false;
        value=slots[t];tail.store((t+1)%N,std::memory_order_release);return true;
    }
};
}  // namespace teleop
