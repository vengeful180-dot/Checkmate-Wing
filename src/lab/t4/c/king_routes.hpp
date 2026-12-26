#pragma once
#include "routes.hpp"

// K+P vs K only. Fresh geometric backward search after every call, no
// persistent state, precomputed outcomes or external engine. Bits encode
// possible defender squares, indexed by attacking king square.
namespace routes::kpk {
using Front = std::array<U,64>;
struct Region { Front push{}, defend{}; };
struct Query {
    int w;
    U defender;
    bool defend_to_move;
    int plies=0;
};

// Compute all legal defending king squares where promoting to R or Q
// wins immediately by mate, or leaves a non-stalemated, uncapturable R/Q.
inline U promote(int goal,int w){
    if(w==goal) return 0;
    U wk=bit(w), g=bit(goal), legal=~(wk|near(wk)|g);
    U capture=(near(wk)&g)?0:near(g);
    U mask=0, win=0;
    for(int diagonal=0;diagonal<=1;++diagonal){
        for(int x=-1;x<=1;++x)for(int y=-1;y<=1;++y){
            if((x==0&&y==0)||int(x!=0&&y!=0)!=diagonal) continue;
            for(int i=file(goal)+x,j=rank(goal)+y;unsigned(i)<8&&unsigned(j)<8;i+=x,j+=y){
                U s=bit(i+8*j);
                if(s&wk) break;
                mask|=s;
            }
        }
        win|=mask|near(legal&~mask); // check or a non-capturing escape
    }
    return win&legal&~capture;
}

// limit is the allowed number of king moves before *each* push. Negative
// requests the least fixed point and includes every winning maneuver.
inline Region solve(int pawn,int limit=-1,Query* query=nullptr){
    const int goal=56+file(pawn);
    Front next{}, two{};
    for(int w=0;w<64;++w) next[w]=promote(goal,w);
    Region cur;
    for(int p=goal-8;p>=pawn;p-=8){
        U m=bit(p), check=attacks(m,0);
        Front legal{}, movable{}, active{};
        for(int w=0;w<64;++w){
            U free=p==w?0:~(near(bit(w))|bit(w));
            legal[w]=free&~(m|check);
            movable[w]=free&~check; // includes a legal capture of the pawn
            active[w]=free&~m&(check|near(movable[w])); // no stalemate
            U choices=next[w];
            if(rank(p)==1 && w!=p+8) choices|=two[w]&~bit(p+8);
            cur.push[w]=choices&legal[w];
        }
        int depth=0;
        for(;;){
            for(int w=0;w<64;++w)
                cur.defend[w]=active[w]&~near(movable[w]&~cur.push[w]);
            if(query && p==pawn) {
                auto& f=query->defend_to_move?cur.defend:cur.push;
                if(f[query->w]&query->defender){
                    query->plies=2*depth+1+int(query->defend_to_move);
                    return cur;
                }
            }
            if(depth==limit) break;
            // Shift along files first, then ranks. A king cannot pass.
            Front around{}, across{};
            for(int w=0;w<64;++w) {
                across[w]=(file(w)>0?cur.defend[w-1]:0)|
                          (file(w)<7?cur.defend[w+1]:0);
                around[w]=across[w]|cur.defend[w];
            }
            U changed=0;
            for(int w=0;w<64;++w){
                U response=across[w]|(w>=8?around[w-8]:0)|(w<56?around[w+8]:0);
                U add=response&legal[w]&~cur.push[w];
                changed|=add;
                cur.push[w]|=add;
            }
            if(!changed) break;
            ++depth;
        }
        two=next;
        next=cur.defend;
    }
    return cur;
}

// Legal KPK only, a1=0, white=0. Zero means draw, otherwise the minimum
// forced plies to the next winning pawn push, ignoring draw claims. If
// a finite limit is used, zero merely means "no certified win".
inline int distance(int pawn,int attacking_king,int defending_king,
                    int pawn_side,int turn,int limit=-1){
    int flip=pawn_side?56:0;
    Query q{attacking_king^flip,bit(defending_king^flip),turn!=pawn_side};
    solve(pawn^flip,limit,&q);
    return q.plies;
}
inline bool forced_win(int pawn,int attacking_king,int defending_king,
                       int pawn_side,int turn,int limit=-1){
    return distance(pawn,attacking_king,defending_king,pawn_side,turn,limit)>0;
}
} // namespace routes::kpk
