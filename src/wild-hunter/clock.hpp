#pragma once
#include "memory.hpp"
#include <chrono>
#include <functional>
#include <thread>
#include <sstream>
namespace cm {
using Clock=std::chrono::steady_clock;
struct Config {
    bool relay=true,response=true,initiative=true,correction=true,kpk=true,singular=true;
    int overhead=15,threads=1;
};
struct Limits {
    Clock::time_point start=Clock::now();
    int64_t wtime=-1,btime=-1,winc=0,binc=0,movetime=-1;
    int mtg=0,depth=0,mate=0;
    U64 nodes=0;
    bool infinite=false;
    std::vector<Move> moves;
};
struct Result {
    Move move{};
    int value=0,depth=0,seldepth=0;
    U64 nodes=0,evals=0,qnodes=0;
    std::vector<Move> line;
};
struct Budget {
    Limits limits;
    std::atomic<bool>& cancel;
    std::atomic<U64> sharedNodes{0};
    // Packed depth + move published only on a completed iteration.
    // The snapshots expire with this go. A stale snapshot is harmless.
    struct alignas(64) Vote {std::atomic<U32> pv{0};};
    Vote vote[24]{};
    double soft=1e15,hard=1e15;
    int interval=1023;
    bool dynamic=false;
    Budget(const Limits& g,const Board& b,int reserve,std::atomic<bool>& stop):limits(g),cancel(stop) {
        int64_t left=b.stm?g.btime:g.wtime;
        int64_t inc=b.stm?g.binc:g.winc;
        if(!g.infinite&&g.movetime>=0){
            hard=std::max(.05,double(g.movetime)-std::min<double>(reserve,.1*g.movetime));
            soft=hard;
        }else if(!g.infinite&&left>=0){
            dynamic=true;
            double avail=std::max(.05,double(left)-std::min<double>(reserve,.6*left));
            double moves=g.mtg>0?std::min(50,g.mtg):std::max(19,31-b.full/4);
            soft=std::min(.55*avail,avail/moves+.75*inc);
            hard=std::min(.72*avail,std::max(1.0,soft*5.2));
        }
        interval=hard<5?15:hard<30?63:hard<150?255:1023;
    }
    double elapsed() const {return std::chrono::duration<double,std::milli>(Clock::now()-limits.start).count();}
    bool done(int depth,int stable,int wobble,double fraction,double adjust) const {
        if(cancel.load(std::memory_order_relaxed))return true;
        if(limits.depth&&depth>=limits.depth)return true;
        double scale=1;
        if(dynamic){
            double focus=std::clamp(1.48-.9*fraction,.62,1.42);
            double risk=1.+std::min(1.1,wobble/100.)-.065*std::min(6,stable);
            scale=std::clamp(focus*risk,.44,2.4);
            // After three repeats, conserve time on a concentrated, steady line.
            if(stable>=3&&wobble<24&&fraction>.75)
                scale*=std::max(.43,1.-3.5*(fraction-.75));
            if(!limits.mtg)scale=std::clamp(scale*adjust,.18,2.4);
        }
        return elapsed()>=std::min(soft*scale,hard);
    }
};
inline std::string uci_score(int score){
    if(std::abs(score)>=MATE_BOUND){
        int moves=(MATE-std::abs(score)+1)/2;
        return "mate "+std::to_string(score<0?-moves:moves);
    }
    return "cp "+std::to_string(score);
}
}
