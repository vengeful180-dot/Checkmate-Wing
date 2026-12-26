#pragma once
#include "major.hpp"
#include <algorithm>
#include <vector>
namespace cm {
// A root policy only, separate from evaluation. Do not enter for node,
// mate, depth or searchmoves limits. It stores no position information.
inline Move conversion_move(const Board& b,const Moves& legal,const std::vector<U64>& past){
    if(std::popcount(b.occ())!=3 || !(b.rooks()&b.by[b.stm]))return {};
    Move m=major::choose(b);
    if(!m || std::find(legal.begin(),legal.end(),m)==legal.end())return {};
    Board next=b;
    if(!next.play(m))return {};
    if(std::count(past.begin(),past.end(),next.key)>=2)return {};
    return m;
}
}
