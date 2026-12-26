#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>

namespace routes {
using U = std::uint64_t;
constexpr U fileA=0x0101010101010101ULL, fileH=fileA<<7, rank1=255;
constexpr int P=0,N=1,B=2,R=3,Q=4,K=5;
constexpr int val[]={1,3,3,5,9,20};
constexpr U bit(int s){return U(1)<<s;}
constexpr int file(int s){return s&7;}
constexpr int rank(int s){return s>>3;}
constexpr int rel(int s,int c){return rank(s)^(c?7:0);}
constexpr int step(int c){return c?-8:8;}
constexpr U east(U b){return (b&~fileH)<<1;}
constexpr U west(U b){return (b&~fileA)>>1;}
constexpr U horiz(U b){return east(b)|west(b);}
constexpr U push(U b,int c){return c?b>>8:b<<8;}
constexpr U attacks(U b,int c){return push(horiz(b),c);}
constexpr U fill(U b,int c) {
    b|=push(b,c);
    b|=c?b>>16:b<<16;
    return b|(c?b>>32:b<<32);
}
constexpr U lanes(U b){return fill(b,0)|fill(b,1);}
constexpr U near(U b){
    U a=b|horiz(b);
    return horiz(b)|(a>>8)|(a<<8);
}
constexpr int count(U b){return std::popcount(b);}
constexpr int one(U b){return std::countr_zero(b);}
inline int pop(U &b){int s=one(b); b&=b-1; return s;}
inline int dist(int x,int y){return std::max(std::abs(rank(x)-rank(y)),std::abs(file(x)-file(y)));}
inline U passed(U p,U q,int c){
    // Count only the front pawn in each stack.
    return p & ~fill(push(p|q|horiz(q),1-c),1-c);
}

struct Board {
    U b[2][6]{};
    int turn=0; // 0=White, a1 is bit 0
    U ep=0;
    int king(int c) const {return one(b[c][K]);}
    U occ(int c) const {
        auto &x=b[c];
        return x[P]|x[N]|x[B]|x[R]|x[Q]|x[K];
    }
};

inline U reach_after_reply(U cloud,U protected_by_us) {
    // Staying is allowed. Other pieces may move instead of the king.
    return (cloud|near(cloud))&~protected_by_us;
}

struct Path {
    int progress=0; // Relative rank index reached safely
    int cost=0; // Number of our moves until promotion, 0 if stopped
};

// Test a straight sprint after a proposed first move. For the enemy king
// we retain the union of all possible replies, relaxing piece occupancy.
// Other pawns keep their attacks unless captured on the first step.
inline Path sprint(int c,int p,int first,U cloud,U guards,U obstacles,U threats){
    Path out{rel(p,c),0};
    int t=0;
    for(int to=first;;to+=step(c)){
        U m=bit(to);
        if((m&(obstacles|cloud|threats)) ||
           (!t && std::abs(first-p)==16 && (bit(p+step(c))&(obstacles|cloud)))) return out;
        ++t;
        cloud=reach_after_reply(cloud, guards|attacks(m,c));
        if(cloud&m) return out;
        out.progress=rel(to,c);
        if(out.progress==7){out.cost=t; return out;}
    }
}

inline U before_move(int c,int p,U cloud,U guards,bool wait){
    if(wait) cloud=reach_after_reply(cloud,guards|attacks(bit(p),c));
    return (cloud&bit(p))?0:cloud;
}

// One king move to make room or escort. The move must be possible for
// every defender location in 'cloud'. Used only with very few other pieces.
inline int escort(int c,int p,U cloud,int king,U friends,U enemy,U obstacles){
    int best=99;
    U choices=near(bit(king))&~(obstacles|bit(p)|cloud|near(cloud)|attacks(enemy,1-c));
    while(choices){
        int k=pop(choices);
        U guards=near(bit(k))|attacks(friends,c);
        U replies=before_move(c,p,cloud,guards,true);
        if(!replies) continue;
        int skip=rel(p,c)==1 ? 2:1;
        for(int i=1;i<=skip;++i){
            Path d=sprint(c,p,p+i*step(c),replies,guards,obstacles|bit(k),attacks(enemy,1-c));
            if(d.cost) best=std::min(best,d.cost+1);
        }
    }
    return best;
}

// Cheap summary of the pawn graph after one potential move. Pure bitboard
// operations. Its differences capture new passers on *either* flank.
struct Shape {
    int lanes_score, links, breach;
    Shape(U p,U q,int c,U our_rooks,U their_king) {
        U f=passed(p,q,c);
        U advance=c ? 0x0000000000ffffffULL : 0xffffff0000000000ULL;
        U sixth=c? 0x000000000000ffffULL : 0xffff000000000000ULL;
        lanes_score=count(f)+count(f&advance)+count(f&sixth)
                   +count(our_rooks&~lanes(p));
        links=count(p&attacks(p,c))+count(east(p)&p)
              -count(p&~lanes(horiz(p)))-count(p&fill(push(p,c),c));
        breach=count((p|attacks(p,c))&near(their_king))
               -count(q&near(their_king));
    }
};

enum Route { Progress, Sprint, First, Reserve, Escort, Runner, Fast, Race, RouteN };
enum Move { Lane, Link, Breach, Total, Backup, Now, MoveN };
enum Threat { NewAttack, SafeFork, Seize, Immediate, ThreatN };

struct Features {
    std::array<int,RouteN> route{};
    std::array<int,MoveN> change{};
    std::array<int,ThreatN> threat{};
    int finish=17; // censored half-move clock
};

inline Features evaluate(const Board &b,int c,U our_attacks,U their_attacks){
    Features f;
    int d=c^1, k=b.king(c);
    bool wait=b.turn!=c;
    U p=b.b[c][P],q=b.b[d][P], ally=b.occ(c),enemy=b.occ(d);
    U resid=(ally|enemy)&~(p|q|b.b[d][K]|b.b[c][K]);
    U occ=ally|enemy, pass=passed(p,q,c);
    Shape a(p,q,c,b.b[c][R],b.b[d][K]),z(q,p,d,b.b[d][R],b.b[c][K]);
    U todo=p;
    while(todo){
        int s=pop(todo), r=rel(s,c);
        U m=bit(s), other=p^m, guard=near(bit(k))|attacks(other,c);
        U dk=b.b[d][K];
        U cloud=before_move(c,s,dk,guard,wait);
        U slow=cloud?before_move(c,s,cloud,guard,true):0;
        U one_step=push(m,c)&~occ;
        U options=one_step|(r==1?(push(one_step,c)&~occ):0)
           |(attacks(m,c)&((enemy&~dk)|(wait?0:b.ep)));
        int progress=r, best=99, spare=99, gain=0;
        while(options){
            int t=pop(options);
            U n=bit(t);
            U gone=n==b.ep && !wait && (attacks(m,c)&n) ? push(n,d):n;
            U newp=other|(rel(t,c)==7?0:n), newq=q&~gone;
            U obstacles=occ&~(gone|m|dk);
            U enemy_pawn=attacks(newq,d);
            Path run=cloud?sprint(c,s,t,cloud,guard,obstacles,enemy_pawn):Path{r,0};
            progress=std::max(progress,run.progress);
            if(run.cost){
                best=std::min(best,run.cost);
                if(slow) {
                    int late=sprint(c,s,t,slow,guard,obstacles,enemy_pawn).cost;
                    if(late) spare=std::min(spare,late);
                }
            }

            bool guarded=(our_attacks&n) && !(attacks(m,c)&n);
            guarded|=bool(guard&n);
            bool unsafe=bool(enemy_pawn&n) || ((their_attacks&n)&&!guarded);
            // Pawn-specific immediate tactical control for a stronger baseline.
            auto value=[&](U x){
                for(int j=K;j>=P;--j) if(x&b.b[d][j]) return val[j];
                return 0;
            };
            U targets=attacks(n,c)&(enemy&~(q|gone));
            int seize=std::max(0,value(gone)-(unsafe?1:0));
            int pressure=unsafe?0:std::min(5,value(targets));
            f.threat[Seize]=std::max(f.threat[Seize],seize);
            f.threat[NewAttack]=std::max(f.threat[NewAttack],pressure);
            f.threat[SafeFork]+=!unsafe && count(targets)>1;
            f.threat[Immediate]=std::max(f.threat[Immediate],wait?0:pressure+seize);

            if(unsafe && !(q&gone)) continue;
            Shape u(newp,newq,c,b.b[c][R],dk),v(newq,newp,d,b.b[d][R]&~gone,b.b[c][K]);
            int lane=(u.lanes_score-a.lanes_score)-(v.lanes_score-z.lanes_score);
            int link=(u.links-a.links)-(v.links-z.links);
            int breach=(u.breach-a.breach)-(v.breach-z.breach);
            f.change[Lane]=std::max(f.change[Lane],lane);
            f.change[Link]=std::max(f.change[Link],link);
            f.change[Breach]=std::max(f.change[Breach],breach);
            gain=std::max(gain,2*lane+link+breach);
        }
        f.change[Backup]=std::max(f.change[Backup],std::min(gain,f.change[Total]));
        f.change[Total]=std::max(f.change[Total],gain);
        f.change[Now]=wait?0:f.change[Total];
        f.route[Progress]+=progress-r;
        f.route[Sprint]+=best<99;
        f.route[First]+=(best<99 && spare==99);
        f.route[Reserve]+=(spare<99)*(r+1);
        if(best==99 && cloud && (m&pass) && count(resid)<=2){
            best=escort(c,s,cloud,k,other,q,occ&~(m|dk|bit(k)));
            f.route[Escort]+=best<99;
        }
        if(best<99){
            f.route[Runner]+=8-best;
            f.route[Fast]=std::max(f.route[Fast],8-best);
            f.finish=std::min(f.finish,2*best-1+int(wait));
        }
    }
    return f;
}
inline void race(Features &a,Features &b){
    a.route[Race]=std::clamp(b.finish-a.finish,0,4);
    b.route[Race]=std::clamp(a.finish-b.finish,0,4);
}
} // namespace routes
