#pragma once
#include "clock.hpp"
namespace cm {
// State lives for one root. Sample effort only between completed depths.
struct CrownTime {
    int score=0;
    Move reply{};
    U64 nodes=0;

    static double scale(int stable,double leader,double rival,double growth,
                        int drop,bool newReply,int value) {
        // A fresh leader is often disputed once more. Distinguish drops from
        // rising scores. A large gain alone need not trigger another search.
        double danger=std::clamp(drop/40.,-.4,1.);
        double target;
        if(!stable) {
            target=1.70+.25*danger;
        } else if(stable<3) {
            target=(stable==1?1.07:.91)+.32*(.5-leader)+.15*danger+.08*newReply;
        } else {
            // Even after repeated wins, look for a substantial competing
            // branch, a change of reply or a sudden increase in search work.
            double pressure=std::min(1.,4*rival);
            double surge=std::clamp((growth-1.5)/1.5,0.,1.);
            target=.20+.49*(1.-leader)+.19*pressure+.11*surge
                        +.05*std::max(0,6-stable)+.12*newReply+.26*std::max(0.,danger);
        }
        // Spend less on already decisive scores unless the advantage is
        // shrinking. A position being refuted still gets the full budget.
        if(std::abs(value)>=450 && drop<20)target*=.84;
        return std::clamp(target,.18,2.);
    }

    static double deadline(double soft,double hard,double factor) {
        // In time trouble the next depth can cost the whole remaining margin.
        // Leave the original hard cutoff, overhead and polling intact.
        return std::min(soft*factor,.55*hard);
    }

    bool done(const Budget& budget,int threads,int depth,int stable,int wobble,
              double leader,double adjust,const Moves& legal,const Result& best,
              const U64* effort,U64 visited) {
        const auto& g=budget.limits;
        // Leave explicit limits, tournament periods and helper voting alone.
        if(!budget.dynamic||threads!=1||g.mtg||g.nodes||g.mate||g.depth||
           !g.moves.empty()||legal.n<=1)
            return budget.done(depth,stable,wobble,leader,adjust);
        if(budget.cancel.load(std::memory_order_relaxed))return true;
        const Move response=best.line.size()>1?best.line[1]:Move{};
        const bool changed=reply && response && response!=reply;
        const double growth=double(visited)/std::max<U64>(nodes,1);
        const int drop=score-best.value;
        nodes=visited;score=best.value;reply=response;
        if(depth<4)return budget.done(depth,stable,wobble,leader,adjust);
        U64 runner=0;
        if(stable>=3)
            for(Move m:legal)
                // Summit combines promotions to the same destination.
                if((m.raw&4095)!=(best.move.raw&4095))
                    runner=std::max(runner,effort[m.raw&4095]);
        double rival=double(runner)/std::max<U64>(visited,1);
        // A reserve of dozens of increments can safely be converted
        // into one extra pass when an apparently settled PV is disputed.
        // Near the floor, avoid gambling half the bank on one stable move.
        double factor=scale(stable,leader,rival,growth,drop,changed,best.value);
        const double inc=std::max(1.,.5*(g.winc+g.binc));
        if(g.winc>0&&g.binc>0){
            const double room=budget.soft/inc;
            if(room>1.8){
                double surplus=std::min(1.,room-1.8);
                factor*=1.+surplus*(.09+.18*bool(stable<3||rival>.15||changed));
            }else if(room<1.17&&stable>=2&&drop<25)factor*=.78;
            if(stable>=5&&wobble<10&&leader>.84&&!changed)factor*=.70;
        }
        return budget.elapsed()>=deadline(budget.soft,budget.hard,factor);
    }
};
}
