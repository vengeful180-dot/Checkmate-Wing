#pragma once
#include <cmath>
#include "net.hpp"
#include <type_traits>

namespace cm::spark04 {
inline constexpr int width=32, offset=48, candidates=16;

// Each candidate starts from the same immutable root accumulator. The
// ordinary Hunter updater handles changes to king sectors and routed experts.
// No writes to search history, eval cache, move order or search counters.
template<class Destination>
inline void encode(const nn::Net& net,const Board& root,const Move* moves,
                   int count,Destination dst) {
    if(unsigned(count)>candidates)throw std::invalid_argument("invalid latent candidate count");
    if(!count)return;
    nn::Snapshot parent,child;
    net.reset(root,parent);
    for(int j=0;j<count;++j) {
        Board b=root;
        Changes changes;
        if(!b.play<true>(moves[j],&changes))throw std::logic_error("illegal latent candidate");
        net.update(root,b,changes,parent,child);
        net.projected(b,child,dst(j));
    }
}

template<class Snapshot>
inline void append(const nn::Net& net,const Board& root,Snapshot& snap,const Move* moves) {
    static_assert(std::extent_v<decltype(snap.x[0].v)> >= offset+width);
    static_assert(std::extent_v<decltype(snap.x)> == candidates);
    encode(net,root,moves,snap.count,[&](int j){return snap.x[j].v+offset;});
}
} // namespace cm::spark04
