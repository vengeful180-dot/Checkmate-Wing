#pragma once
#include "tokens.hpp"
#include <algorithm>
#include <bit>

// Keep the original depth-five leader and two rivals. Compact *only* the
// transformer input. The legal list and the main search never lose moves.
namespace cm::prism {
inline unsigned wild_keep(const Snapshot& s, int threshold=768) {
    if (s.count <= 5) return (1u << s.count) - 1;
    unsigned bits=7;
    // Search effort and early rank can rescue a move whose last score was
    // an upper bound. All terms come directly from the quantized input.
    for (int j=3;j<s.count;++j) {
        const auto* v=s.x[j].v;
        int merit=3*(2*v[7]+v[8]+2*v[9]+v[4])+v[1]+v[2]+v[3];
        bits |= unsigned(merit >= 3*threshold) << j;
    }
    // Lengths that avoid the 1- and 2-row tails in Guide::linear.
    const int m=std::popcount(bits);
    const int n=std::min(s.count,m<=5 ? 5 : m<=8 ? 8 : m<=10 ? 10 :
                                 m<=13 ? 13 : m<=15 ? 15 : 16);
    for (int j=m;j<n;++j) bits |= bits+1u;
    return bits;
}

template<class Action>
inline unsigned wild_trim(Snapshot& s,Action* moves,int threshold=768) {
    unsigned bits=wild_keep(s,threshold);
    int dst=0;
    for (unsigned left=bits;left;left&=left-1) {
        int src=std::countr_zero(left);
        if (dst!=src) { s.x[dst]=s.x[src]; moves[dst]=moves[src]; }
        ++dst;
    }
    s.count=dst;
    return bits;
}
} // namespace cm::prism
