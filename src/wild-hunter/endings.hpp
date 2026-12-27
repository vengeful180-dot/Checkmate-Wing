#pragma once
#include "board.hpp"
#include "../lab/t4/c/king_routes.hpp"
namespace cm {
// A geometric fixed point, recomputed from scratch. No stored positions.
inline int kpk(const Board& b) {
    int c=std::countr_zero(b.bb[PAWN]),side=color(b.at[c]);
    int d=routes::kpk::distance(c,b.king(side),b.king(1-side),side,b.stm);
    if(!d||int(b.half)+d>100)return 0;
    int v=10000+rankrel(side,c)*32-d;
    return side==b.stm?v:-v;
}
}
