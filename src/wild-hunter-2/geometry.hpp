#pragma once
#include "board.hpp"

// Root candidates only. Requires initialized Hunter attack tables and a legal move.
// Everything derives from the position or the position after the candidate.
// No evaluation, engine callback, search, learned constants, or external data.
namespace cm::prism {
inline constexpr int geometry_width=16;
namespace geo {
struct Map {
    U64 p,n,b,r,q,all;
    Map(const Board& x,int c):p(pawn_hits(c,x.pcs(c,PAWN))),n(0),b(0),r(0),q(0) {
        const U64 occ=x.occ();
        for(U64 a=x.pcs(c,KNIGHT);a;) n|=tables::knight[pop(a)];
        for(U64 a=x.pcs(c,BISHOP);a;) b|=bishop_hits(pop(a),occ);
        for(U64 a=x.pcs(c,ROOK);a;) r|=rook_hits(pop(a),occ);
        for(U64 a=x.pcs(c,QUEEN);a;){
            const int s=pop(a);
            q|=rook_hits(s,occ)|bishop_hits(s,occ);
        }
        all=p|n|b|r|q|tables::king[x.king(c)];
    }
    // Distinct safe-looking direct check destinations. Sliders and knights
    // only. Geometric estimate, so pinned pieces still contribute.
    int checks(const Board& x,int c,const Map& them) const {
        const int k=x.king(1-c);
        const U64 a=((b|q)&bishop_hits(k,x.occ()))|((r|q)&rook_hits(k,x.occ()))|(n&tables::knight[k]);
        return std::popcount(a&~(x.by[c]|them.all));
    }
    // Attacked without a geometric defender or attacked by a cheaper unit.
    U64 loose(const Board& x,int c,const Map& them) const {
        return x.by[c]&~x.bb[KING]&((them.all&~all)|(them.p&~x.bb[PAWN])|
            ((them.n|them.b)&x.rooks())|(them.r&x.bb[QUEEN]));
    }
};
// Buckets for pawns, minors, rooks and queens in quarter units, excluding kings.
inline int material(const Board& x,U64 s){
    s&=~x.bb[KING];
    return std::popcount(s)+std::popcount(s&~x.bb[PAWN])+std::popcount(s&x.rooks())+
           2*std::popcount(s&x.bb[QUEEN]);
}
inline int close(int s,int t){
    return 7-std::max(std::abs(rankof(s)-rankof(t)),std::abs(fileof(s)-fileof(t)));
}
inline int passer(const Board& x,int c,int t){
    if(type(x.at[t])!=PAWN || rankof(t)==7)return 0;
    const U64 file=FILEA<<fileof(t),near=file|pawn_hits(WHITE,file)|pawn_hits(BLACK,file);
    const U64 ahead=c?((U64(1)<<(8*rankof(t)))-1):(~U64(0)<<(8*(1+rankof(t))));
    return (x.pcs(1-c,PAWN)&near&ahead)?0:rankrel(c,t)-1;
}
} // namespace geo
inline void geometry(const Board& root,Move m,I16* v){
    Board x=root;
    if(!x.play<true>(m))throw std::logic_error("illegal geometry candidate");
    const int c=root.stm,d=1-c,s=m.from(),t=m.to();
    const geo::Map us(x,c),them(x,d);
    const U64 dst=x.all_attackers(t,x.occ());
    U64 a=attacks(x.at[t],t,x.occ());
    if(m.kind()==CASTLE)a|=rook_hits((s+t)/2,x.occ());
    const U64 mid=0x00003c3c3c3c0000ULL;
    auto put=[&](int i,int z){v[i]=I16(std::clamp(z,-1024,1024));};
    put(0,512*int(root.attacked(s,d,root.occ())));
    put(1,256*std::popcount(dst&x.by[c]));
    put(2,256*std::popcount(dst&x.by[d]));
    put(3,128*geo::material(x,a&x.by[d]));
    put(4,128*geo::material(x,a&x.by[c]&them.all));
    put(5,64*std::popcount(a&~(x.by[c]|them.p)));
    put(6,128*(geo::close(t,x.king(d))-3));
    put(7,128*geo::material(x,us.loose(x,c,them)));
    put(8,128*geo::material(x,them.loose(x,d,us)));
    put(9,256*std::popcount(tables::king[x.king(c)]&them.all));
    put(10,256*std::popcount(tables::king[x.king(d)]&us.all));
    put(11,256*them.checks(x,d,us));
    put(12,256*us.checks(x,c,them));
    put(13,128*geo::passer(x,c,t));
    put(14,64*(std::popcount(us.all&mid)-std::popcount(them.all&mid)));
    put(15,64*(std::popcount(x.occ()&~(x.bb[PAWN]|x.bb[KING]))-7));
}
} // namespace cm::prism
