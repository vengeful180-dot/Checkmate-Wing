#pragma once
#include "board.hpp"

namespace cm::sprint {
inline U64 king_step(U64 reach) {
    U64 row=reach|((reach&~FILEA)>>1)|((reach&~FILEH)<<1);
    return row|(row<<8)|(row>>8);
}
inline U64 push(int c,U64 p){return c?p>>8:p<<8;}

// Sources with an open route and a promotion square the defender does
// not currently attack. Vacate the source before checking rook lines.
// The search still decides whether the defender can stop the pawn.
template<int steps> inline U64 runners(const Board& b,int c){
    static_assert(steps==1||steps==2);
    constexpr int shift=8*(steps-1);
    U64 from=b.pcs(c,PAWN)&(c?(RANK2<<shift):(RANK7>>shift));
    if(!from||b.bb[QUEEN]||std::popcount(b.occ())>12)return 0;
    U64 ready=0;
    while(from){
        const int s=pop(from),goal=s+steps*forward(c);
        const U64 rest=b.occ()^bit(s);
        if(b.at[goal]||b.at[s+forward(c)]||b.attacked(goal,1-c,rest))continue;
        if(b.attacked(b.king(c),1-c,rest|bit(goal)))continue;
        ready|=bit(s);
    }
    return ready;
}

// Can any possible defending king or pawn stop straight pushes? Allow the
// king and every defending pawn to move or wait at every defending tempo.
// Empty squares may even be crossed by a pawn that would really be blocked.
inline bool clear(const Board& b,int c,int s,int moves) {
    int other=1-c;
    U64 king=bit(b.king(other)),enemy=b.pcs(other,PAWN);
    U64 stationary=b.pcs(c,PAWN)^bit(s);
    U64 guard=tables::king[b.king(c)];
    for(int i=0;i<moves;++i){
        if(i||b.stm==other){
            king=king_step(king)&~(guard|tables::pawn[c][s]);
            U64 first=push(other,enemy);
            U64 twice=push(other,push(other,enemy&(other?RANK7:RANK2)));
            enemy|=first|twice|(pawn_hits(other,enemy)&(stationary|bit(s)));
            if((king|enemy)&bit(s))return false;
            if(pawn_hits(other,enemy)&bit(b.king(c)))return false;
        }
        bool two=rankrel(c,s)==1;
        s+=forward(c);
        if((king|enemy)&bit(s))return false;
        if(two){
            if(pawn_hits(other,enemy)&bit(s))return false;
            s+=forward(c);
            if((king|enemy)&bit(s))return false;
        }
    }
    return !(king_step(king)&~guard&bit(s));
}

// Optimistic arrival of the fastest enemy pawn. Capturing cannot advance
// more ranks than pushing. Allow an unobstructed double move from home.
inline int deadline(const Board& b,int c){
    U64 pawns=b.pcs(c,PAWN);
    if(!pawns)return 100;
    int front=c?std::countr_zero(pawns):63-std::countl_zero(pawns);
    return 2*std::min(5,7-rankrel(c,front))-int(b.stm==c);
}
inline int arrival(const Board& b,int c,int cutoff,int* square=nullptr){
    int best=100;
    for(U64 p=b.pcs(c,PAWN);p;){
        int s=pop(p),n=std::min(5,7-rankrel(c,s)),plies=2*n-int(b.stm==c);
        if(plies>=best||plies+3>cutoff)continue;
        int goal=relative(c,fileof(s)+56);
        U64 lane=tables::between[s][goal]|bit(goal);
        if((lane&b.occ())||(((lane&~FILEA)>>1|(lane&~FILEH)<<1)&b.pcs(1-c,PAWN)))continue;
        if(!clear(b,c,s,n))continue;
        if(square)*square=s;
        best=plies;
    }
    return best;
}

// A promising race is not an adjudication. Keeping a bounded score allows
// the normal search to see checks, stalemate, more pawns or a queen ending.
inline int adjust(const Board& b,int score){
    if((b.bb[KNIGHT]|b.bb[BISHOP]|b.rooks())||b.ep!=64||b.half>=99)return score;
    int a=deadline(b,b.stm),d=deadline(b,1-b.stm);
    int lead=a<d?b.stm:1-b.stm;
    if(std::abs(a-d)<3)return score;
    int plies=arrival(b,lead,std::max(a,d));
    if(plies==100)return score;
    int bonus=220+10*(11-plies);
    return lead==b.stm?std::max(score,bonus):std::min(score,-bonus);
}
}
