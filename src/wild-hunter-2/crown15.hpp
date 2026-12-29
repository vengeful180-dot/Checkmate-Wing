#pragma once
#include "board.hpp"

// Reuse the delayed quiet ordering pass in Summit. No board make, SEE,
// search or evaluation here. Coefficients are in 1/100 natural-log units.
namespace cm::crown15 {
inline constexpr int TO = 384, SAFETY = 768, THREAT = 960, COVER = 1056, COUNT = 1152;
using Table = std::array<I16, COUNT>;
using Indices = std::array<int, 5>;

inline constexpr auto folded = [] {
    std::array<int, 64> a{};
    for(int s=0; s<64; ++s) a[s]=4*rankof(s)+std::min(fileof(s),7-fileof(s));
    return a;
}();

// Fold the original per-move terms into the same five tables. Source
// pressure, castling and mobility remain unchanged outside the tables.
// A zero delta matches the old score exactly, including its rounding.
constexpr Table bake(Table t) {
    for(int i=0; i<384; ++i) {
        const int pc=(i/32)%6+1, rank=(i%32)/4, file=i%4;
        const int d=7-file-std::min(rank,7-rank);
        t[TO+i] += -10*d + 124*(pc==PAWN && rank>=5);
    }
    for(int i=0; i<192; ++i)
        t[SAFETY+i] += -266*bool(i&1)+80*bool(i&2)-161*bool(i&4)+20*bool(i&8);
    for(int i=0; i<96; ++i) {
        t[THREAT+i] += 38*bool(i&1)+86*bool(i&2)+32*bool(i&4);
        t[COVER+i] += 81*bool(i&1)+41*bool(i&2)-83*bool(i&4);
    }
    return t;
}

template<class Pressure>
inline Indices indices(const Pressure& h,const Board& b,Move m,U64 a) {
    const int s=m.from(),t=m.to(),p=type(b.at[s]),k=p-1;
    const U64 f=bit(s),g=bit(t),before=h.old[s],add=a&~before;
    const int plane=(k+6*int(b.bb[QUEEN]!=0))*32;
    const int danger=bool(g&h.danger[p]) + 2*bool(f&h.loose)
        +4*bool(g&h.unsafeSquare[p==PAWN])+8*bool(g&h.pawns)+16*bool(g&h.unsafe);
    const int attack=bool(add&h.targets)+2*bool(add&h.gain[p])
        +4*bool(add&h.exposed)+8*bool(add&h.king);
    const int duty=bool(add&h.loose)+2*bool(add&h.contested)
        +4*bool(h.fragile&before&~a)+8*bool(f&h.contested);
    return {plane+folded[relative(b.stm,s)],TO+plane+folded[relative(b.stm,t)],
            SAFETY+k*32+danger,THREAT+k*16+attack,COVER+k*16+duty};
}

template<class Pressure>
inline int score(const Pressure& h,const Board& b,Move m,const Table& w) {
    const int s=m.from();
    const U64 a=attacks(b.at[s],m.to(),h.occ^bit(s));
    const auto x=indices(h,b,m,a);
    return h.source[s]+212*int(m.kind()==CASTLE)+9*std::popcount(a&h.safe)
           +w[x[0]]+w[x[1]]+w[x[2]]+w[x[3]]+w[x[4]];
}
} // namespace cm::crown15
