#pragma once
#include "board.hpp"
#include "geometry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace cm::prism {
constexpr int N=16, F=32+geometry_width+32;
struct Token {
    I16 key[4]; // from, to, piece type, promotion, all relative to the mover
    I16 v[F];
};
static_assert(sizeof(Token)==168);
struct Snapshot {
    int id, count, legal, five, best, cp, depth, nodes;
    Token x[N];
};
static_assert(sizeof(Snapshot)==2720);
struct Entry {
    Move m;
    int score[5],rank[5],work[5];
    int history,route;
    int interior,attempts,highs,slack,reduction,eval;
    U16 reply4,reply5;
    bool hasEval,verified,full;
    bool check;
    int total() const {return work[0]+work[1]+work[2]+work[3]+work[4];}
};
struct Trace {
    Entry e[256];
    int n=0,value[5]{};
    Move leader[5]{};
    // Written only by the root and only during depth five. No null-window
    // scout occurs on the first move of an attempt (rank == 1).
    int reduction=0;
    bool verified=false,full=false;
    void scout(int reduce,int score,int alpha) {
        reduction=reduce;
        verified=reduce>0 && score>alpha;
        full=false;
    }
    Entry& get(Move m) {
        for(int i=0;i<n;++i)if(e[i].m==m)return e[i];
        if(n==256)throw std::runtime_error("Root list exceeded capacity");
        auto& a=e[n++];a=Entry{};a.m=m;
        std::fill_n(a.score,5,-32500);
        return a;
    }
    void put(int depth,Move m,int score,int rank,U64 work,int history,int order,bool check,
             int alpha,int beta,int childEval,bool hasEval,Move reply){
        if(depth<1||depth>5)return;
        Entry& a=get(m);
        const int d=depth-1;
        a.score[d]=score;a.rank[d]=rank;
        a.work[d]+=int(std::min<U64>(work,10000000));
        a.history=history;a.route=order;a.check=check;
        // The last attempt overwrites per-depth state. A failed aspiration
        // can still contribute effort, repeat count and lower bounds.
        const bool interior=score>alpha&&score<beta;
        const int mask=1<<d;
        a.interior=(a.interior&~mask)|(interior?mask:0);
        if(d==3)a.reply4=reply.raw;
        if(d==4){
            ++a.attempts;
            a.highs+=score>=beta;
            a.slack=score-alpha;
            a.reduction=rank==1?0:reduction;
            a.verified=rank>1&&verified;
            a.full=rank>1&&full;
            a.hasEval=hasEval;
            a.eval=hasEval?-childEval:0; // root perspective
            a.reply5=reply.raw;
        }
    }
    void complete(int depth,Move m,int cp){
        if(depth<1||depth>5)return;
        leader[depth-1]=m;value[depth-1]=cp;
    }
    static int gap(int score,int top){return std::clamp(score-top,-400,50);}
    int merit(const Entry& a) const {
        if(a.m==leader[4])return 1000000;
        int x=4*gap(a.score[4],value[4])+2*gap(a.score[3],value[3])+gap(a.score[2],value[2]);
        x+=12*int(std::bit_width(unsigned(a.total())))+36*(a.m==leader[3])+18*a.check;
        return x;
    }
    void encode(const Board& b, Snapshot& snap, Move* action) const {
        snap.legal=n;snap.count=std::min(n,N);snap.five=leader[4].raw;
        int sorted[N],weight[N],size=0;
        for(int i=0;i<n;i++){
            int score=merit(e[i]);if(size==N&&score<=weight[N-1])continue;
            int k=std::min(size,N-1);if(size<N)++size;
            while(k>0&&weight[k-1]<score){weight[k]=weight[k-1];sorted[k]=sorted[k-1];--k;}
            sorted[k]=i;weight[k]=score;
        }
        for(int j=0;j<size;++j){
            const auto& a=e[sorted[j]];
            const auto m=action[j]=a.m;
            auto& t=snap.x[j];
            const int c=b.stm;
            t.key[0]=I16(m.from()^(c*56));t.key[1]=I16(m.to()^(c*56));
            t.key[2]=I16(type(b.at[m.from()]));t.key[3]=I16(m.promotion()?m.kind()-1:0);
            auto feature=[&](int i,float v){t.v[i]=I16(std::lrint(512.f*std::clamp(v,-4.f,4.f)));};
            int wins=0;
            for(int d=0;d<5;++d){
                feature(d,gap(a.score[d],value[d])*.01f);
                wins+=a.m==leader[d];
            }
            feature(5,j==0);feature(6,wins*.25f);
            feature(7,std::log1p(float(a.total()))*.25f);
            feature(8,std::log1p(float(a.work[4]))*.25f);
            feature(9,1.f/std::sqrt(float(std::max(1,a.rank[4]))));
            feature(10,a.history/4096.f);feature(11,std::clamp(a.route,-24000,24000)/12000.f);
            feature(12,float(a.check));feature(13,b.gain(m)*.002f);
            feature(14,b.see(m)*.003f);feature(15,value[4]/256.f);
            geometry(b,m,t.v+32);
            // Probe and bound information is relative to the window at
            // this move, before its score could raise alpha.
            feature(16,bool(a.interior&16));
            feature(17,std::popcount(unsigned(a.interior&15))*.25f);
            feature(18,a.highs);
            feature(19,std::max(0,a.attempts-1));
            feature(20,a.slack*.01f);
            feature(21,a.reduction*.5f);
            feature(22,a.verified);
            feature(23,a.full);
            feature(24,a.hasEval?(a.eval-value[4])*.01f:0.f);
            feature(25,a.hasEval);
            feature(26,a.reply4&&a.reply5?(a.reply4==a.reply5?1.f:-1.f):0.f);
            feature(27,a.reply5!=0);
            auto climb=[&](int k){
                return a.rank[k-1]&&a.rank[k]?(a.rank[k-1]-a.rank[k])*.125f:0.f;
            };
            feature(28,climb(3));
            feature(29,climb(4));
            int streak=0;
            for(int k=4;k>=0&&leader[k]==a.m;--k)++streak;
            feature(30,streak*.25f);
            feature(31,(value[4]-value[3])*.01f);
        }
    }
};
}
