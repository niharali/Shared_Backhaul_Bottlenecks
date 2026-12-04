// Discrete-event vehicular edge replication benchmark. C++17; no external libraries.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using std::array;
using std::string;
using std::vector;
constexpr int HOSTS = 8;
constexpr int TRUNKS = 4;
constexpr double INF = std::numeric_limits<double>::infinity();
constexpr double ALPHA = 0.035;
const array<double, HOSTS> CPU_RATE = {5.2, 5.8, 4.8, 5.5, 5.0, 5.7, 4.9, 5.4};
const array<string, 13> POLICY = {"primary_only", "random_backup", "latency_cdf_ucb",
    "shortest_queue", "path_diverse", "slack_threshold", "independent_risk",
    "bandit_rescue", "delayed_hedge", "quantile_hedge", "joint_risk",
    "joint_fixed_price", "joint_no_calibration"};
const array<string,3> CLASS = {"tight","standard","relaxed"};

uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
double uniform(uint64_t x) { return ((mix(x) >> 11) + 0.5) / 9007199254740992.; }
double normal(uint64_t key) {
    return std::sqrt(-2.0 * std::log(uniform(key))) * std::cos(6.283185307179586 * uniform(key ^ 0xa451f302ULL));
}
double phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.)); }
double bounded(double x,double lo,double hi) { return std::max(lo,std::min(hi,x)); }
double quantile(vector<double> v,double p) {
    if(v.empty()) return 0.;
    std::sort(v.begin(),v.end());
    const double k=p*(v.size()-1); const size_t i=static_cast<size_t>(k);
    return v[i]+(k-i)*(v[std::min(i+1,v.size()-1)]-v[i]);
}

struct Profile {
    vector<array<double,HOSTS>> counts;
    double mean=0.; int seconds=300;
    explicit Profile(const string& path) {
        std::ifstream f(path); if(!f) throw std::runtime_error("Cannot open profile: "+path);
        string line; std::getline(f,line);
        if(line.find("time_s,zone,departures")!=0) throw std::runtime_error("Unexpected mobility columns");
        int prev=-1; vector<int> times;
        while(std::getline(f,line)) {
            std::replace(line.begin(),line.end(),',',' '); std::istringstream row(line);
            int t,z; double n; if(!(row>>t>>z>>n)||z<0||z>=HOSTS||n<0) throw std::runtime_error("Invalid mobility record");
            if(t!=prev) {counts.push_back({}); times.push_back(t); prev=t;}
            counts.back()[z]=n;
        }
        if(counts.size()<2) throw std::runtime_error("Insufficient profile");
        seconds=times[1]-times[0];
        for(size_t i=0;i<times.size();i++) if(times[i]!=static_cast<int>(i)*seconds) throw std::runtime_error("Nonuniform profile times");
        for(auto& row:counts) mean+=std::accumulate(row.begin(),row.end(),0.);
        mean/=counts.size(); if(mean<=0) throw std::runtime_error("Empty mobility profile");
    }
};

struct Task {
    double release,size,work,deadline; int primary,cls;
    array<double,HOSTS> network_noise,cpu_noise;
    double policy_draw,arm_draw;
};
struct Workload {
    vector<Task> tasks;
    array<vector<double>,TRUNKS> trunk_env;
    array<vector<double>,HOSTS> cpu_env;
    int seed;
    Workload(const Profile& profile,bool heavy,int s,int count): seed(s) {
        std::mt19937_64 generator(s); std::uniform_real_distribution<double> u(0.,1.);
        std::normal_distribution<double> n(0.,1.);
        double phase=u(generator)*86400.; double t=0.;
        for(int i=0;i<count;i++){
            size_t bin=static_cast<size_t>((phase+t/1000.)/profile.seconds)%profile.counts.size();
            const auto& row=profile.counts[bin]; const double total=std::accumulate(row.begin(),row.end(),0.);
            // Demand modulation is bounded to avoid turning a low-activity bin into a long gap.
            double rate_factor=bounded(0.5+0.5*total/profile.mean,0.55,1.65);
            // Periodic traffic bursts are represented by alternating 60 ms windows.
            double burst=(static_cast<int>(t/60.)%5==0)?1.55:0.91;
            t+=-std::log(std::max(u(generator),1.e-15))*(heavy?2.15:4.25)/(rate_factor*burst);
            array<double,HOSTS> weights{}; for(int h=0;h<HOSTS;h++) weights[h]=row[h]+0.01*profile.mean/HOSTS;
            std::discrete_distribution<int> origin(weights.begin(),weights.end());
            Task j{};j.release=t;j.primary=origin(generator);
            double r=u(generator);j.cls=(r<0.35?0:(r<0.8?1:2));
            j.size=bounded(std::exp(-0.08+0.42*n(generator)),0.38,2.4);
            j.work=bounded(std::exp(-0.06+0.35*n(generator)),0.45,2.2);
            j.deadline=array<double,3>{14.,24.,40.}[j.cls]*(0.9+0.2*u(generator));
            for(int h=0;h<HOSTS;h++){j.network_noise[h]=n(generator);j.cpu_noise[h]=n(generator);}
            j.policy_draw=u(generator);j.arm_draw=u(generator); tasks.push_back(j);
        }
        // Causal environment: a service sees the physical state at its actual start.
        const int blocks=static_cast<int>(t/25)+2048;
        auto build=[&](auto& env,uint64_t tag){
            for(size_t g=0;g<env.size();g++){
                env[g].resize(blocks); double last=normal(tag ^ seed ^ (g*8941));
                for(int k=0;k<blocks;k++){
                    uint64_t key=tag ^ (uint64_t(seed)<<32) ^ (g*1010111ULL+k);
                    last=0.68*last+std::sqrt(1-0.68*0.68)*normal(key);
                    env[g][k]=last;
                }
            }
        };
        build(trunk_env,0xb432f1);build(cpu_env,0x4cc3eb);
    }
};

enum Kind {DONE, LINK_DONE, ARRIVE_CPU, RELEASE, HEDGE};
struct Event { double time; int kind,task,arm; uint64_t order; };
struct Earlier {
    bool operator()(const Event& a,const Event& b) const {
        if(a.time!=b.time)return a.time>b.time;
        if(a.kind!=b.kind)return a.kind>b.kind;
        return a.order>b.order;
    }
};
struct SampleHistory {
    array<double,96> samples{}; int total=0;
    void add(double x) {samples[total++%samples.size()]=x;}
    double cdf(double deadline) const {
        int n=std::min<int>(total,samples.size()),yes=0;
        for(int i=0;i<n;i++)yes+=samples[i]<=deadline;
        return (1.+yes)/(n+2.);
    }
};
struct Residual {
    double mean=0.,second=25.;
    double sd()const{return std::sqrt(std::max(4.,second-mean*mean));}
    void add(double x){x=bounded(x,-120.,120.);mean+=(x-mean)*ALPHA;second+=(x*x-second)*ALPHA;}
};
struct Dependence {
    double num,den=2.;
    explicit Dependence(double prior):num(2.*prior){}
    double rho()const{return bounded(num/den,0.,0.95);}
    void add(double p,double q,bool yp,bool yq) {
        // Covariance above independence, measured against the admissible upper bound.
        num=0.995*num+(yp-p)*(yq-q);
        den=0.995*den+std::max(0.,std::min(p,q)-p*q);
    }
};
struct Arm {
    int host=-1; double start=0.,link_service=0.,cpu_service=0.,mean_base=0.,end=INF;
};
struct State {
    array<Arm,2> arm{}; array<double,2> miss_pred{}; double pair_risk_at_dispatch=0.,rho_at_dispatch=0.; bool copied=false;
};
struct Prediction {double base,mean,sd,miss;};

struct Engine {
    const Workload& w; int policy; double budget,coupling,price=0.18;
    vector<State> state;
    array<double,TRUNKS> link_tail{},link_rate{};
    array<double,HOSTS> cpu_tail{},cpu_rate{};
    array<int,TRUNKS> nq_link{};array<int,HOSTS> nq_cpu{};
    array<Residual,HOSTS> errors{}; array<SampleHistory,HOSTS> histories{};
    array<Dependence,2> dependency={Dependence(0.04),Dependence(0.5)};
    array<array<int,2>,3> attempts{},wins{};
    std::priority_queue<Event,vector<Event>,Earlier> events;
    uint64_t order=0;double input=0.,copies=0.,peak_ratio=0.;
    int updates=0; double calibration_brier=0.,dep_num=0.;
    Engine(const Workload& work,int p,double b,bool strong):w(work),policy(p),budget(b),coupling(strong?0.85:0.15),state(work.tasks.size()) {
        link_rate.fill(3.2);cpu_rate=CPU_RATE;
    }
    void push(double t,Kind k,int id,int arm=0){events.push({t,k,id,arm,order++});}
    double propagation(int primary,int host)const{return host==primary?0.8:(primary/2==host/2?1.1:2.8);}
    int diverse(const Task& t)const {return (t.primary+2)%HOSTS;}
    Prediction predict(const Task& j,int h,double age)const {
        int l=h/2;
        // Queue lengths and completed-service throughput are the decision-visible telemetry.
        double link=(0.78*nq_link[l]+j.size)*link_rate[l];
        double cpu=(0.72*nq_cpu[h]+j.work)*cpu_rate[h];
        double base=link+cpu+2*propagation(j.primary,h);
        const auto& e=errors[h];double mean=std::max(0.8,base+e.mean);
        double sd=std::max(2.,e.sd());
        return {base,mean,sd,bounded(phi((age+mean-j.deadline)/sd),0.002,0.998)};
    }
    double rescue(double p,double q,double rho)const {
        return p-((1.-rho)*p*q+rho*std::min(p,q));
    }
    void start(int id,int arm,int host,double now,const Prediction& pred) {
        const Task& j=w.tasks[id];Arm& a=state[id].arm[arm];
        a.host=host;a.start=now;a.mean_base=pred.base;
        int l=host/2; double start=std::max(now,link_tail[l]);
        const auto& env=w.trunk_env[l];
        size_t k=std::min(static_cast<size_t>(start/25.),env.size()-1);
        double zz=std::sqrt(coupling)*env[k]+std::sqrt(1.-coupling)*j.network_noise[host];
        a.link_service=3.2*j.size*std::exp(0.62*zz-0.5*0.62*0.62);
        link_tail[l]=start+a.link_service;nq_link[l]++;
        push(link_tail[l],LINK_DONE,id,arm);
    }
    void finish_link(int id,int arm,double now) {
        const Task& j=w.tasks[id];Arm& a=state[id].arm[arm];
        int l=a.host/2;nq_link[l]--;
        link_rate[l]+=ALPHA*(a.link_service/j.size-link_rate[l]);
        push(now+propagation(j.primary,a.host),ARRIVE_CPU,id,arm);
    }
    void arrive_cpu(int id,int arm,double now) {
        const Task& j=w.tasks[id];Arm& a=state[id].arm[arm];int h=a.host;
        const double begin=std::max(now,cpu_tail[h]);
        const auto& env=w.cpu_env[h];
        size_t k=std::min(static_cast<size_t>(begin/25.),env.size()-1);
        double zz=0.55*env[k]+std::sqrt(1.-0.55*0.55)*j.cpu_noise[h];
        a.cpu_service=CPU_RATE[h]*j.work*std::exp(0.6*zz-0.5*0.6*0.6);
        cpu_tail[h]=begin+a.cpu_service;nq_cpu[h]++;
        push(cpu_tail[h],DONE,id,arm);
    }
    void finish(int id,int arm,double now) {
        const Task& j=w.tasks[id];State& st=state[id];Arm& a=st.arm[arm];int h=a.host;
        nq_cpu[h]--; cpu_rate[h]+=ALPHA*(a.cpu_service/j.work-cpu_rate[h]);
        a.end=now+propagation(j.primary,h);
        // Telemetry observes compute completion; propagation is fixed and known.
        double own_latency=a.end-a.start;
        errors[h].add(own_latency-a.mean_base);histories[h].add(own_latency);
        if(st.copied && std::isfinite(st.arm[0].end)&&std::isfinite(st.arm[1].end)){
            int same=(j.primary/2==st.arm[1].host/2);
            bool a_late=st.arm[0].end-j.release>j.deadline, b_late=st.arm[1].end-j.release>j.deadline;
            double p=st.miss_pred[0],q=st.miss_pred[1];
            double rho=st.rho_at_dispatch;
            double risk=st.pair_risk_at_dispatch;
            calibration_brier+=(risk-(a_late&&b_late))*(risk-(a_late&&b_late));updates++;
            dependency[same].add(p,q,a_late,b_late);dep_num+=rho;
            attempts[j.cls][same]++;wins[j.cls][same]+=a_late&&!b_late;
        }
    }
    void consider(int id,double now) {
        const Task& j=w.tasks[id];State& st=state[id];double age=now-j.release;
        if(policy==0 || st.copied || st.arm[0].end<=now || (policy==8 && age==0.))return;
        if(copies+j.size>budget*input+1.e-9)return;
        array<int,2> cand={j.primary^1,diverse(j)};
        array<Prediction,2> e={predict(j,cand[0],age),predict(j,cand[1],age)};
        double p=st.miss_pred[0];int choice=0;bool send=true;
        switch(policy){
        case 1: choice=(j.arm_draw<0.5);send=j.policy_draw<2.*budget;break;
        case 2: {
            double score[2];
            for(int k=0;k<2;k++){
                const auto& hh=histories[cand[k]];
                score[k]=hh.cdf(j.deadline-age)+std::sqrt(1.5*std::log(2.+id)/(1.+hh.total));
            }
            choice=score[1]>score[0];break;
        }
        case 3: choice=e[1].mean<e[0].mean;break;
        case 4: choice=1;break;
        case 5: choice=e[1].mean<e[0].mean;send=st.arm[0].mean_base>0.70*j.deadline;break;
        case 7:{
            double score[2];for(int k=0;k<2;k++){
                int n=attempts[j.cls][1-k],yes=wins[j.cls][1-k];
                score[k]=(yes+1.)/(n+2.)+std::sqrt(0.5*std::log(2.+id)/(n+1.));
            }
            choice=score[1]>score[0];send=score[choice]/j.size>price;break;
        }
        case 8: choice=e[1].mean<e[0].mean;break;
        case 9: {
            choice=(e[1].mean+1.282*e[1].sd)<(e[0].mean+1.282*e[0].sd);
            send=p>0.10 && e[choice].mean+age<j.deadline;break;
        }
        default:{
            double value[2];
            for(int k=0;k<2;k++){
                double rho=(policy==6?0.:policy==12?(k==0?0.5:0.04):dependency[1-k].rho());
                value[k]=rescue(p,e[k].miss,rho)/j.size;
            }
            choice=value[1]>value[0];send=value[choice]>price;break;
        }}
        if(send){
            st.copied=true;copies+=j.size;peak_ratio=std::max(peak_ratio,copies/input);
            st.miss_pred[1]=e[choice].miss;
            st.rho_at_dispatch=policy==6?0.:policy==12?(choice==0?0.5:0.04):dependency[1-choice].rho();
            st.pair_risk_at_dispatch=p-rescue(p,e[choice].miss,st.rho_at_dispatch);
            start(id,1,cand[choice],now,e[choice]);
        }
    }
    void run() {
        for(size_t i=0;i<w.tasks.size();i++)push(w.tasks[i].release,RELEASE,i);
        while(!events.empty()){
            const Event ev=events.top();events.pop();
            int id=ev.task,arm=ev.arm;double now=ev.time;const Task& j=w.tasks[id];
            if(ev.kind==RELEASE){
                input+=j.size;
                auto pred=predict(j,j.primary,0.);state[id].miss_pred[0]=pred.miss;
                start(id,0,j.primary,now,pred);
                consider(id,now);
                if(policy==8)push(now+0.45*j.deadline,HEDGE,id);
                if(policy==6||policy==7||policy==10||policy==12)
                    price=bounded(price+0.006*j.size*(double(state[id].copied)-budget),0.005,0.85);
            }else if(ev.kind==HEDGE)consider(id,now);
            else if(ev.kind==LINK_DONE)finish_link(id,arm,now);
            else if(ev.kind==ARRIVE_CPU)arrive_cpu(id,arm,now);
            else finish(id,arm,now);
        }
    }
    void write(std::ostream& all,std::ostream& classes,const string& prefix) {
        array<vector<double>,3> lat_by_class;array<int,3> misses{};
        int missed=0,ncopy=0,same=0,bothlate=0,rescued=0,harm_proxy=0;
        vector<double> lat;double sum=0.,dup_work=0.,peak=0.,excess=0.;lat.reserve(state.size());
        for(size_t i=0;i<state.size();i++){
            const Task& j=w.tasks[i];const State& st=state[i];const auto&a=st.arm[0];const auto&b=st.arm[1];
            const double l=std::min(a.end,b.end)-j.release;
            if(!std::isfinite(l)||l<0)throw std::runtime_error("Incomplete task or negative time");
            lat.push_back(l);sum+=l;lat_by_class[j.cls].push_back(l);
            missed+=(l>j.deadline);misses[j.cls]+=(l>j.deadline);excess+=std::max(0.,l-j.deadline);
            if(st.copied){ncopy++;same+=a.host/2==b.host/2;bothlate+=(l>j.deadline);
                rescued+=(a.end-j.release>j.deadline && b.end-j.release<=j.deadline);
                harm_proxy+=(b.end>=a.end);dup_work+=b.cpu_service;}
            peak=std::max(peak,std::max(a.end,std::isfinite(b.end)?b.end:0.));
        }
        if(peak_ratio>budget+1.e-8||copies>budget*input+1.e-8)throw std::runtime_error("Replication budget violated");
        double N=lat.size(),C=std::max(ncopy,1),U=std::max(updates,1);
        string role=(policy<10?"baseline":policy==10?"proposed":"ablation");
        all<<prefix<<','<<POLICY[policy]<<','<<role<<','<<int(N)<<','<<missed/N<<','<<1-missed/N
           <<','<<quantile(lat,0.5)<<','<<quantile(lat,0.95)<<','<<quantile(lat,0.99)
           <<','<<copies/input<<','<<ncopy/N<<','<<rescued/N<<','<<sum/N<<','<<(N-missed)*1000./(peak-w.tasks.front().release)
           <<','<<dup_work<<','<<same/C<<','<<(ncopy-same)/C<<','<<bothlate/C<<','<<rescued<<','<<ncopy<<','<<missed
           <<','<<harm_proxy/C<<','<<excess/N<<','<<peak_ratio<<','<<input<<','<<copies<<','<<calibration_brier/U<<','<<updates
           <<','<<dep_num/U<<'\n';
        for(int c=0;c<3;c++){const auto& v=lat_by_class[c];classes<<prefix<<','<<POLICY[policy]<<','<<role<<','<<CLASS[c]
             <<','<<v.size()<<','<<(v.empty()?0.:double(misses[c])/v.size())<<','<<quantile(v,0.95)<<'\n';}
    }
};
int main(int argc,char** argv) {
    try {
        if(argc!=8)throw std::runtime_error("Expected profile, city, seed, tasks, seed-output, class-output, mode(full/smoke)");
        Profile profile(argv[1]);string city=argv[2];int seed=std::stoi(argv[3]),count=std::stoi(argv[4]);
        if(count<10)throw std::runtime_error("At least 10 tasks required");
        std::ofstream all(argv[5]),classes(argv[6]);string mode=argv[7];
        if(!all||!classes)throw std::runtime_error("Cannot write outputs");
        const string start="scenario,mobility,load,coupling,budget,seed,policy,role,";
        all<<start<<"tasks,miss_rate,on_time_rate,p50_ms,p95_ms,p99_ms,extra_byte_ratio,replica_rate,on_time_rescue_rate,mean_latency_ms,goodput,duplicate_work_ms,same_path_share,diverse_path_share,late_both_rate,rescues,copies,misses,slower_backup_share,mean_tardiness_ms,max_prefix_byte_ratio,base_input_units,duplicate_input_units,joint_brier_on_copies,paired_feedback_count,mean_dependence_on_copies\n";
        classes<<start<<"class_id,tasks,miss_rate,p95_ms\n";
        all<<std::setprecision(12);classes<<std::setprecision(12);
        for(bool heavy:{false,true}){
            Workload w(profile,heavy,seed,count);
            for(bool strong:{false,true})for(int pct:{10,20,30}){
                if(mode=="smoke"&&(!strong||pct!=20||!heavy))continue;
                string load=heavy?"heavy":"light",coupling=strong?"strong":"weak";
                string scenario=city+"_"+load+"_"+coupling+"_b"+std::to_string(pct);
                std::ostringstream p;p<<scenario<<','<<city<<','<<load<<','<<coupling<<','<<pct/100.<<','<<seed;
                for(int policy=0;policy<int(POLICY.size());policy++) {
                    Engine eng(w,policy,pct/100.,strong);eng.run();eng.write(all,classes,p.str());
                }
            }
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
