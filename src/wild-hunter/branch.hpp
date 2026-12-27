#pragma once
#include "cover.hpp"
#include <algorithm>
#include <cmath>

namespace cm {
// A move code identifies a forecast only under its exact first parent.
// Never re-use a reply just because the move would also be legal elsewhere.
struct Branch {
    Move first{};
    alignas(64) float plan[1024];
    int orientation=0;
    float logit(int ply,int role,Move m) const{
        const int from=m.from()^orientation, to=m.to()^orientation;
        const auto* v=plan+512*(ply&1);
        return v[from]+v[64+to]+v[128+(role-1)*64+to];
    }
    template<class Order>
    void adjust(int ply,int depth,const Board& b,const cover::Pressure& h,Order& moves,int i,int alpha,int ev)const{
        if(b.half>=82||depth<2||std::abs(alpha)>9000)return;
        // Score only genuine quiet alternatives that survived the normal
        // hash, tactical, killer and forcing passes. Normalize locally,
        // without applying softmax to incomplete legal lists.
        float best=-1.e6f,sum=0.f;
        int choice=-1,amount=0;
        for(int j=i;j<moves.n;++j){
            Move m=moves.a[j];
            if(m.kind()!=NORMAL||b.at[m.to()])continue;
            int k=type(b.at[m.from()]);
            if(bit(m.to())&(h.danger[k]|h.unsafeSquare[k==PAWN]))continue;
            float score=logit(ply,k,m);
            if(score>best){best=score;choice=j;}
            sum+=score;++amount;
        }
        if(choice<0||amount<3)return;
        float delta=best-sum/amount;
        if(delta<1.10f)return;
        // In a cut node a convincing forecast can save many repeated scouts.
        // Taper stale evidence. The position and exchange tests still apply.
        int pulse=(ply==1?2750:ply==2?1500:950);
        if(ev<alpha-90)pulse=pulse*3/4;
        int gain=int(std::min(3.0f,delta-.85f)*pulse);
        moves.put(choice,moves.a[choice],moves.score(choice)+gain);
    }
};
}
