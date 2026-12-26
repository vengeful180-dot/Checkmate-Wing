#pragma once
#include "features.hpp"
namespace cm::features {
inline int expert(const Board& b) {
    const int p=std::popcount(b.bb[KNIGHT]|b.bb[BISHOP])
        +2*std::popcount(b.bb[ROOK])+4*std::popcount(b.bb[QUEEN]);
    return int(p>=8)+int(p>=16)+int(p>=22);
}
// Both king files are reflected together, retaining their relative wing.
// An advanced king with major material shares the medium-phase lanes.
inline Frame routed(const Board& b,int c,int h) {
    Frame f(c,b.king(c),4);
    if(h<2) f.offset+=h*4*base;
    else if(f.offset>=2*base) f.offset+=4*base;
    else {
        const int apart=((b.king(c)^b.king(1-c))>>2)&1;
        f.offset+=f.offset+(4*h+apart)*base;
    }
    return f;
}
}
