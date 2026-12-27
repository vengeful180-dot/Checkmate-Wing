#pragma once
#include "board.hpp"

// Fresh geometry for the side with a rook or queen against a bare king.
// No saved position values. The visit callback charges the normal search
// budget whenever a child or possible mating check is examined.
namespace cm::box {
struct Pos {
    int a, r, k, q;  // attacking king, major piece, bare king, piece type
    static int dx(int x,int y){return std::abs(fileof(x)-fileof(y));}
    static int dy(int x,int y){return std::abs(rankof(x)-rankof(y));}
    static int dist(int x,int y){return std::max(dx(x,y),dy(x,y));}
    static int width(int r,int k){return k<r?r:k>r?7-r:8;}
    U64 hits() const {return attacks(q,r,bit(a));}
    U64 replies() const {return tables::king[k]&~(tables::king[a]|hits());}
    template<class F>
    void moves(F f) const {
        for(U64 b=tables::king[a]&~(tables::king[k]|bit(r));b;){
            auto next=*this;next.a=pop(b);
            if(!f(next,Move(a,next.a)))return;
        }
        for(U64 b=hits()&~bit(a);b;){
            auto next=*this;next.r=pop(b);
            if(!f(next,Move(r,next.r)))return;
        }
    }
    int cost() const {
        int area=width(fileof(r),fileof(k))*width(rankof(r),rankof(k));
        if(q==QUEEN){
            // Approach a square two lines in from the edge. Leave enough
            // room between king and queen to avoid choking off the approach.
            int goal=std::clamp(fileof(k),2,5)+8*std::clamp(rankof(k),2,5);
            int separation=dist(a,r);
            return 4*area+12*dist(a,goal)+separation-8*(separation>1);
        }
        bool threatened=dist(k,r)==1&&dist(a,r)>1;
        return 100*(area+threatened)+10*dist(a,k)+dx(a,k)+dy(a,k);
    }
};
template<class Visitor>
struct Plan {
    Visitor& visit;
    bool stopped=false;
    bool enter(int ply){return !stopped && !(stopped=!visit(ply));}
    bool mating_check(Pos p,int ply){
        if(p.dist(p.a,p.k)>2 || !(bit(p.k)&(FILEA|FILEH|RANK1|RANK8)))return false;
        U64 squares=p.hits()&~bit(p.a)&attacks(p.q,p.k,bit(p.a));
        while(squares){
            if(!enter(ply))return false;
            p.r=pop(squares);
            if(!p.replies())return true;
        }
        return false;
    }
    static constexpr int draw=30000;
    // Rooks need an extra maneuver. Queens can rank just the first set
    // of replies. A smaller value is better for the attacker.
    int worst_reply(Pos p,int ply,int bound) {
        U64 replies=p.replies();
        if(replies&bit(p.r))return draw;
        if(!replies)return (p.hits()&bit(p.k))?-draw:draw;
        int worst=-draw;
        while(replies){
            if(!enter(ply+1))return draw;
            auto next=p;next.k=pop(replies);
            int cost;
            if(mating_check(next,ply+2))cost=ply==1?-25000:-20000;
            else if(ply==1&&p.q==ROOK){
                int best=draw;
                next.moves([&](Pos child,Move){
                    if(!enter(3))return false;
                    best=std::min(best,worst_reply(child,3,best));
                    return !stopped&&best>worst;
                });
                cost=best==draw?next.cost():best;
            }else cost=next.cost();
            worst=std::max(worst,cost);
            if(worst>=bound)break;
        }
        return worst;
    }
    template<class Reject>
    Move choose(const Board& b,Reject reject) {
        int r=std::countr_zero(b.rooks());
        Pos pos{b.king(b.stm),r,b.king(1-b.stm),type(b.at[r])};
        Move best;
        int score=draw*8;
        pos.moves([&](Pos child, Move m){
            if(!enter(1))return false;
            if(reject(m))return true;
            int d=pos.dist(child.a,pos.k);
            int cost=worst_reply(child,1,score/8+1);
            if(stopped)return false;
            if(pos.q==QUEEN&&std::abs(cost)<draw)cost+=2*d;
            int v=8*cost+d;
            if(v<score){score=v;best=m;}
            return cost!=-draw;
        });
        return best;
    }
};
inline bool applies(const Board& b){
    return std::popcount(b.occ())==3 && (b.rooks()&b.by[b.stm]);
}
template<class Visitor>
Move choose(const Board& b,const std::vector<U64>& past,Visitor visit){
    if(!applies(b))return {};
    Plan<Visitor> plan{visit};
    return plan.choose(b,[&](Move m){
        if(b.half<7 || past.size()<7)return false;
        Board next=b;
        return !next.play(m) || std::count(past.begin(),past.end(),next.key)>=2;
    });
}
}
