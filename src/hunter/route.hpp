#pragma once
#include "features.hpp"
namespace cm::features {
inline int expert(const Board& b) {
    const int p=std::popcount(b.bb[KNIGHT]|b.bb[BISHOP])
        +2*std::popcount(b.bb[ROOK])+4*std::popcount(b.bb[QUEEN]);
    return int(p>=8)+int(p>=16)+int(p>=22);
}
// Only phase two may enter a compact table. Preserve Meridian's fallback
// for advanced kings in higher phases, even when queens are present.
inline bool summit_split(const Board& b,int h) {
    return h==1 && bool(b.bb[QUEEN]);
}
inline Frame routed(const Board& b,int c,int h) {
    Frame f(c,b.king(c),4);
    int sector=f.offset/base;
    int apart=((b.king(c)^b.king(1-c))>>2)&1;
    if(summit_split(b,h))
        f.offset=compact_base+(2*sector+apart)*compact_width;
    else if(h==1 || (h>1 && sector>=2))
        f.offset=(4+2*sector+apart)*base;
    else if(h>=2)f.offset=(12+2*sector+apart)*base;
    return f;
}
}
