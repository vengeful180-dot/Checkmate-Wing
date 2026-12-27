#pragma once
#include "board.hpp"
namespace cm {
// Cheap direct checking destinations. Movements of sliders and knights are
// intersected with checking squares around the enemy king. Pawns are handled
// as bitboard shifts. This looks only for positive proofs of mate in one.
// The regular search retains discovered checks, promotions and all evasions.
inline Move direct_mate(const Board& b) {
    const int c=b.stm, k=b.king(1-c);
    const U64 o=b.occ(), ours=b.by[c];
    const U64 r=rook_hits(k,o)&~ours;
    const U64 d=bishop_hits(k,o)&~ours;
    auto mate=[&](int from,U64 mask) {
        while(mask){
            const int to=pop(mask);
            const U64 rest=(o^bit(from)^bit(k))|bit(to);
            U64 flights=tables::king[k]&~(b.by[1-c]&~bit(to))&~attacks(b.at[from],to,rest);
            bool escapes=false;
            while(flights){if(!b.attacked(pop(flights),c,rest)){escapes=true;break;}}
            if(escapes)continue;
            Move m(from,to);
            Board next=b;
            if(next.play(m)&&next.check()&&!next.has_move())return m;
        }
        return Move{};
    };
    for(U64 men=ours&b.bb[QUEEN];men;){
        int s=pop(men);
        if(auto m=mate(s,(r|d)&(rook_hits(s,o)|bishop_hits(s,o))))return m;
    }
    for(U64 men=ours&b.bb[ROOK];men;){
        int s=pop(men);
        if(auto m=mate(s,r&rook_hits(s,o)))return m;
    }
    for(U64 men=ours&b.bb[BISHOP];men;){
        int s=pop(men);
        if(auto m=mate(s,d&bishop_hits(s,o)))return m;
    }
    const U64 n=tables::knight[k]&~ours;
    for(U64 men=ours&b.bb[KNIGHT];men;){
        int s=pop(men);
        if(auto m=mate(s,n&tables::knight[s]))return m;
    }
    const U64 p=tables::pawn[1-c][k];
    const U64 pawns=ours&b.bb[PAWN];
    const int st=forward(c);
    auto step=[&](U64 v){return c?v>>8:v<<8;};
    U64 single=step(pawns)&~o;
    U64 dbl=step(single&(c?(RANK7>>8):(RANK2<<8)))&~o;
    for(U64 steps=single&p;steps;){int t=pop(steps);if(auto m=mate(t-st,bit(t)))return m;}
    for(U64 steps=dbl&p;steps;){int t=pop(steps);if(auto m=mate(t-2*st,bit(t)))return m;}
    for(U64 victims=p&b.by[1-c];victims;){
        int t=pop(victims);
        for(U64 caps=tables::pawn[1-c][t]&pawns;caps;){
            if(auto m=mate(pop(caps),bit(t)))return m;
        }
    }
    return {};
}

inline bool mate_threat(const Board& b) {
    Board other=b;other.pass();
    return bool(direct_mate(other));
}
}
