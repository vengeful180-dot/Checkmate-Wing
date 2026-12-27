#pragma once
#include "board.hpp"

namespace cm::fortress {

// For KN+N vs K or one minor each, every legal nonterminal defender
// placement has a move avoiding mate in one. The attacker can still
// win immediately. See the exhaustive invariant check in lab/crown/17.
inline bool minors(const Board& b) {
    return !(b.bb[PAWN]|b.rooks()) && std::popcount(b.occ())==4 &&
           (!b.bb[BISHOP] || (std::popcount(b.by[WHITE])==2));
}
struct Result { int sign=0; Move move{}; };
[[gnu::noinline]] inline Result resolve(const Board& b) {
    const bool split=std::popcount(b.by[WHITE])==2;
    constexpr U64 ends=RANK1|RANK8, sides=FILEA|FILEH;
    // With one minor each the checked king must be in a corner for
    // mate. Against two knights it may be elsewhere on the rim.
    const U64 mateSites=split?(ends&sides):(ends|sides);
    if((b.pcs(b.stm,KING)&mateSites)&&b.check()&&!b.has_move())return {-1,{}};
    int target=b.king(1-b.stm);
    if(!(bit(target)&mateSites)||std::has_single_bit(b.by[b.stm]))return {};
    // The defender's own minor must fill a flight square for a lone
    // enemy minor to mate. Include discovered checks and all evasions.
    if(split&&!(tables::king[target]&b.by[1-b.stm]))return {};
    Moves moves;
    b.generate(moves);
    for(Move m:moves) {
        Board next=b;
        if(next.play(m)&&next.check()&&!next.has_move())return {1,m};
    }
    return {};
}

inline U64 area(U64 zone) {
    U64 line=zone|((zone&~FILEA)>>1)|((zone&~FILEH)<<1);
    return line|(line<<8)|(line>>8);
}

// Conservative distance for a bare king to hold the promotion corner
// against one or more wrong-color bishops and same-file rook pawns.
// All future attackers may move independently or wait. Enemy pawns
// on chosen steps can be taken. Only their attacks forbid entry.
[[gnu::noinline]] inline int route(const Board& b) {
    const int d=std::has_single_bit(b.by[WHITE])?WHITE:BLACK, a=1-d;
    if(!std::has_single_bit(b.by[d])||!b.bb[PAWN]||
       b.rooks()||b.bb[KNIGHT])return -1;
    U64 pawns=b.bb[PAWN];
    if((pawns&~FILEA)&&(pawns&~FILEH))return -1;
    U64 goal=bit(relative(a,(pawns&FILEA)?56:63)), home=area(goal);
    constexpr U64 dark=0xaa55aa55aa55aa55ULL;
    U64 right=(goal&dark)?dark:~dark;
    if(b.bb[BISHOP]&right)return -1;
    U64 reach=b.by[d],seen=reach;
    if(reach&home)return 0;
    if(!b.bb[BISHOP])return -1;
    U64 king=b.pcs(a,KING);
    for(int steps=1;steps<=6;++steps) {
        U64 unsafe=~right;
        if(steps>1||b.stm==a) {
            king=area(king);
            pawns|=a?((pawns>>8)|((pawns&RANK7)>>16)):
                      ((pawns<<8)|((pawns&RANK2)<<16));
            if(pawns&goal)break;
        }else{
            // The very first defense sees actual bishop lines. Vacate
            // the old king square so it cannot hide a sliding attack.
            // A last bishop capture outside home leaves the domain of
            // this policy. Let the usual pawn search handle that case.
            unsafe=std::has_single_bit(b.bb[BISHOP])?(b.bb[BISHOP]&~home):0;
            for(U64 bishops=b.bb[BISHOP];bishops;)
                unsafe|=bishop_hits(pop(bishops),b.occ()^b.by[d]);
        }
        unsafe|=area(king)|pawn_hits(a,pawns);
        reach=area(reach)&~(unsafe|seen);
        if(!reach)break;
        if(reach&home)return steps;
        seen|=reach;
    }
    return -1;
}
inline Move toward(const Board& b,const Moves& legal) {
    const int distance=route(b);
    if(distance<=0)return {};
    for(Move m:legal) {
        Board next=b;
        if(!next.play(m))continue;
        if(next.insufficient())return m;
        const int remaining=route(next);
        if(remaining>=0&&remaining<distance)return m;
    }
    return {};
}
} // namespace cm::fortress
