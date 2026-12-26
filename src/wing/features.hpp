#pragma once
#include "board.hpp"
// The slow frame can be updated by move deltas. The obligation vectors are
// recomputed from occupied-square contacts, with no reference to move history.
namespace cm::features {
constexpr int frame_stride=40;
constexpr int base=768;
constexpr int frame_rows(int buckets){ return base*buckets+5; }
constexpr int material[7]={0,100,324,339,515,970,0};
inline int mat(const Board& b) {
    int m=0;
    for(int t=PAWN;t<=QUEEN;++t)
        m+=material[t]*(std::popcount(b.pcs(WHITE,t))-std::popcount(b.pcs(BLACK,t)));
    return m;
}
struct Frame {
    int flip,offset,c;
    Frame(int col,int king,int buckets):flip(col*56),offset(0),c(col){
        if(buckets==1)return;
        if(fileof(king)>=4)flip^=7;
        int s=king^flip,f=fileof(s),r=rankof(s);
        int sector;
        switch(buckets){
            case 2: sector=(r>1||f>=2);break;
            case 4: sector=(r>1?2:0)+(f>=2);break;
            case 6: sector=r==0?f:4+(r>1);break;
            case 8: sector=r==0?f:(r==1?4+(f>=2):6+(r>=4));break;
            case 12:sector=r<2?r*4+f:8+2*(r>=4)+(f>=2);break;
            case 16:sector=r<3?r*4+f:12+2*(r>=5)+(f>=2);break;
            default:assert(false);sector=0;
        }
        offset=sector*base;
    }
    inline int psq(int p,int s) const {
        return offset+64*(type(p)-1+6*(color(p)^c))+(s^flip);
    }
    inline int right(int i,int buckets) const {
        return buckets*base+(i^(c*2)^int((flip&7)!=0));
    }
    void list(const Board& b,int buckets,I16* a) const {
        int n=0;
        a[++n]=buckets*base+4; // bias
        for(U64 o=b.occ();o;){
            int s=pop(o);
            a[++n]=psq(b.at[s],s);
        }
        for(U64 rights=b.castle;rights;)a[++n]=right(pop(rights),buckets);
        assert(n<frame_stride);a[0]=I16(n);
    }
};
// Each pressure code records an empty set or a cheapest class plus one bit
// indicating at least one substitute. Knights and bishops share cost class.
constexpr int tier[7]={0,1,2,2,3,4,5};
inline int pressure(const Board& b,U64 a){
    if(!a)return 0;
    int m=(a&(a-1))?5:0;
    if(a&b.bb[PAWN])return 1+m;
    if(a&(b.bb[KNIGHT]|b.bb[BISHOP]))return 2+m;
    if(a&b.bb[ROOK])return 3+m;
    if(a&b.bb[QUEEN])return 4+m;
    return 5+m;
}
constexpr int CELL=1, TOUCH=CELL+10*11*11, ROOM=TOUCH+10*5*32;
constexpr int DUTY=ROOM+8*28, PIN=DUTY+12*6*6, LANE=PIN+10;
constexpr int SIEGE=LANE+2*8*8, CHECKS=SIEGE+2*48, TOTAL=CHECKS+2*16;
constexpr int ledger_rows(int mode){
    return mode==0?0:mode==1?TOUCH:mode==2?DUTY:TOTAL;
}
constexpr int ledger_stride(int mode){return mode==0?0:mode==1?32:mode==2?96:160;}
struct Ledger {
    I16 *a,*b;
    int n=0;
    void put(int white,int black){++n;a[n]=I16(white);b[n]=I16(black);}
    void both(int start,int stride,int c,int index){
        put(start+stride*c+index,start+stride*(1-c)+index);
    }
    template<int Mode> inline void build(const Board& x) {
        static_assert(Mode>=1&&Mode<=3);
        n=0;put(0,0);
        const U64 occ=x.occ();
        U64 sole=0,overloaded=0;
        U8 debts[64]{};
        U64 unsafe[2]{};
        if constexpr(Mode>=2)for(int c=0;c<2;++c)
            unsafe[c]=x.by[c]|pawn_hits(1-c,x.pcs(1-c,PAWN));
        if constexpr(Mode==3){
            U16 contact[2][64]{};
            U64 touched[2]{},reach[2]{},backup[2]{},type_mask[2][6]{};
            auto extend=[&](int c,U64 mask) {
                backup[c]|=reach[c]&mask;
                reach[c]|=mask;
            };
            const U64 targets=occ&~x.bb[KING];
            // Iterate expensive attackers first so every later write replaces the source
            // with a cheaper one. Only the single-defender case needs its exact square.
            for(int c=0;c<2;++c){
                auto record=[&](int s,int t,U64 mask) {
                    mask&=targets;
                    touched[c]|=mask;
                    while(mask){
                        auto& slot=contact[c][pop(mask)];
                        slot=U16((s<<8)+tier[t]+5*(slot!=0));
                    }
                };
                const int k=x.king(c);
                record(k,KING,tables::king[k]);
                auto nonpawn=[&](int t){
                    for(U64 items=x.pcs(c,t);items;){
                        int s=pop(items);
                        U64 mask=attacks(piece(c,t),s,occ);
                        extend(c,mask);
                        type_mask[c][t]|=mask;
                        int m=std::popcount(mask&~unsafe[c]);
                        both(ROOM,4*28,c,(t-2)*28+m);
                        record(s,t,mask);
                    }
                };
                nonpawn(QUEEN);
                nonpawn(ROOK);
                nonpawn(BISHOP);
                nonpawn(KNIGHT);
                const U64 pawns=x.pcs(c,PAWN);
                const int fw=forward(c);
                auto add_pawns=[&](U64 mask,int delta){
                    extend(c,mask);
                    mask&=targets;
                    touched[c]|=mask;
                    while(mask){
                        const int s=pop(mask);
                        auto& slot=contact[c][s];
                        slot=U16(((s-delta)<<8)+1+5*(slot!=0));
                    }
                };
                add_pawns(c?(pawns&~FILEA)>>9:(pawns&~FILEA)<<7,fw-1);
                add_pawns(c?(pawns&~FILEH)>>7:(pawns&~FILEH)<<9,fw+1);
            }
            // Attack-union and double-cover counts track a race to enter a
            // king's neighborhood. A possible checking destination must be
            // reachable, free of friendly pieces, and free from immediate
            // non-king captures. A king contact requires a second attacker.
            for(int c=0;c<2;++c){
                const int e=1-c,k=x.king(e);
                const U64 ring=tables::king[k];
                const int pressure=std::min(5,std::popcount(reach[c]&ring));
                const int exits=std::min(3,std::popcount(ring&~(reach[c]|x.by[e])));
                const int seam=bool(ring&backup[c]&~reach[e]);
                both(SIEGE,48,c,8*pressure+2*exits+seam);
                const U64 landing=~(x.by[c]|reach[e])&(~ring|backup[c]);
                const U64 straight=rook_hits(k,occ)&landing, slant=bishop_hits(k,occ)&landing;
                const int options=int(bool(type_mask[c][KNIGHT]&landing&tables::knight[k]))
                    +2*int(bool(type_mask[c][BISHOP]&slant))
                    +4*int(bool(type_mask[c][ROOK]&straight))
                    +8*int(bool(type_mask[c][QUEEN]&(straight|slant)));
                both(CHECKS,16,c,options);
            }
            for(int c=0;c<2;++c){
                for(U64 v=touched[c]&~touched[1-c]&x.by[c];v;){
                    int s=pop(v),t=type(x.at[s])-1,def=contact[c][s]&255;
                    both(CELL,5*121,c,t*121+def);
                }
                for(U64 v=touched[1-c]&x.by[c];v;){
                    int s=pop(v),t=type(x.at[s])-1;
                    int ae=contact[1-c][s]&255,def=contact[c][s]&255;
                    both(CELL,5*121,c,t*121+ae*11+def);
                    int f=fileof(s);
                    int loc=rankrel(c,s)*4+std::min(f,7-f);
                    both(TOUCH,5*5*32,c,(t*5+(ae-1)%5)*32+loc);
                    if(unsigned(def-1)<5){
                        int d=contact[c][s]>>8;
                        int lo=debts[d]%6,hi=debts[d]/6;
                        debts[d]=U8(6*std::max(hi,t+1)+std::max(lo,std::min(hi,t+1)));
                        overloaded|=sole&bit(d);
                        sole|=bit(d);
                    }
                }
            }
        } else {
            // For each attacked man on which a defender is the only resource,
            // assign that defender an obligation. Keep its two largest liabilities.
            for(U64 v=occ&~x.bb[KING];v;){
                const int s=pop(v),pc=x.at[s],c=color(pc),t=type(pc)-1;
                const U64 all=x.all_attackers(s,occ), ours=all&x.by[c], theirs=all&x.by[1-c];
                if(all){
                    int ae=pressure(x,theirs),def=pressure(x,ours);
                    both(CELL,5*121,c,t*121+ae*11+def);
                    if constexpr(Mode>=2)if(ae){
                        int f=fileof(s);
                        int loc=rankrel(c,s)*4+std::min(f,7-f);
                        both(TOUCH,5*5*32,c,(t*5+(ae-1)%5)*32+loc);
                    }
                    if constexpr(Mode>=3)if(ae&&std::has_single_bit(ours)){
                        int d=std::countr_zero(ours);
                        int lo=debts[d]%6,hi=debts[d]/6;
                        debts[d]=U8(6*std::max(hi,t+1)+std::max(lo,std::min(hi,t+1)));
                        overloaded|=sole&ours;
                        sole|=ours;
                    }
                }
                if constexpr(Mode>=2)if(t>=1){
                    int m=std::popcount(attacks(pc,s,occ)&~unsafe[c]);
                    both(ROOM,4*28,c,(t-1)*28+m);
                }
            }
        }
        if constexpr(Mode>=3){
            for(U64 v=sole;v;){
                int s=pop(v),pc=x.at[s];
                both(DUTY,6*36,color(pc),(type(pc)-1)*36+debts[s]);
            }
            // Ray vacancy: whose guard would be lost by a pinned or
            // multiply obligated source? Preserve the endpoint identity.
            for(int c=0;c<2;++c){
                U64 p=x.pinned(c);
                for(U64 v=p;v;){
                    int s=pop(v);
                    both(PIN,5,c,type(x.at[s])-1);
                }
                U64 fragile=(p|overloaded)&sole&x.by[c];
                int seen=0,missing=0;
                while(fragile){
                    int s=pop(fragile);
                    seen+=debts[s]/6;
                    missing+=((p&bit(s))?debts[s]/6:debts[s]%6);
                }
                if(seen)both(LANE,64,c,std::min(seen,7)*8+std::min(missing,7));
            }
        }
        assert(n<ledger_stride(Mode));
        a[0]=b[0]=I16(n);
    }
    void list(const Board& x,int mode){
        if(mode==1)build<1>(x);
        if(mode==2)build<2>(x);
        if(mode==3)build<3>(x);
    }
};
}
