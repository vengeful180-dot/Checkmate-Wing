#pragma once
#include "board.hpp"
// The slow frame can be updated by move deltas. The obligation vectors are
// recomputed from occupied-square contacts, with no reference to move history.
namespace cm::features {
constexpr int frame_stride=40;
constexpr int base=768;
constexpr int regular_buckets=16, summit_buckets=24;
constexpr int compact_base=regular_buckets*base, compact_width=704;
constexpr int frame_rows(int buckets){
    return buckets<=regular_buckets ? buckets*base+5 :
           compact_base+(buckets-regular_buckets)*compact_width+5;
}
static_assert(frame_rows(summit_buckets)==17925);
// Fold the square before indexing. A pawn cannot occupy an end rank and
// the friendly king is always on files a-d after horizontal mirroring.
constexpr auto compact_rows=[]{
    constexpr int start[12]={0,48,112,176,240,304,336,384,448,512,576,640};
    std::array<I16,base> rows{};
    for(int plane=0;plane<12;++plane)for(int s=0;s<64;++s){
        int pos=s;
        if(plane==0 || plane==6)pos=(s>=8 && s<56)?s-8:-1;
        if(plane==5)pos=fileof(s)<4?4*rankof(s)+fileof(s):-1;
        rows[64*plane+s]=I16(pos<0 ? -1 : start[plane]+pos);
    }
    return rows;
}();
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
    inline int bucket() const {
        return offset<compact_base ? offset/base : regular_buckets+(offset-compact_base)/compact_width;
    }
    inline int psq(int p,int s) const {
        const int row=64*(type(p)-1+6*(color(p)^c))+(s^flip);
        if(offset<compact_base)return offset+row;
        assert(compact_rows[row]>=0);
        return offset+compact_rows[row];
    }
    inline int right(int i,int buckets) const {
        return frame_rows(buckets)-5+(i^(c*2)^int((flip&7)!=0));
    }
    void list(const Board& b,int buckets,I16* a) const {
        int n=0;
        a[++n]=frame_rows(buckets)-1; // bias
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
// Merge the cheapest class and second-attacker flags directly from
// the king-pressure masks. Bit i of a lane describes square i.
struct ContactRows {
    U64 low,mid,high,multi;
    void assign(U64 pawn,U64 minor,U64 rook,U64 queen,U64 king,U64 reach,U64 backup){
        U64 r=rook&~(pawn|minor),k=king&~reach;
        low=pawn|r|k;
        mid=(minor|rook)&~pawn;
        high=(queen|king)&~(pawn|minor|rook);
        multi=backup|(reach&king);
    }
    int at(int sq) const {
        return int((low>>sq)&1)+2*int((mid>>sq)&1)+4*int((high>>sq)&1)+5*int((multi>>sq)&1);
    }
    U64 pack(U64 subset) const {
#if defined(__BMI2__)
        // At most fifteen non-kings of a given color. Values fit in
        // four bits including the second-attacker bonus.
        constexpr U64 every=0x1111111111111111ULL;
        const U64 a=_pdep_u64(_pext_u64(low,subset),every);
        const U64 b=_pdep_u64(_pext_u64(mid,subset),every<<1);
        const U64 c=_pdep_u64(_pext_u64(high,subset),every<<2);
        const U64 d=_pdep_u64(_pext_u64(multi,subset),every);
        return (a|b|c)+5*d;
#else
        U64 val=0;
        for(int shift=0;subset;shift+=4)val|=U64(at(pop(subset)))<<shift;
        return val;
#endif
    }
};
// Decode a contested target's two pressure nibbles together. All values
// are geometry constants, independent of weights and board history.
inline constexpr auto contested=[]{
    std::array<U32,5*256> data{};
    for(int t=0;t<5;++t)for(int ae=1;ae<=10;++ae)for(int def=0;def<=10;++def){
        int cost=1+(ae-1)%5;
        int value=tier[t+1];
        int risk=(!def || cost<value || (ae>5 && def<=5 && cost==value))?value:0;
        int cell=t*121+ae*11+def;
        int touch=(t*5+cost-1)*32;
        data[(t<<8)|(ae<<4)|def]=U32(cell|(touch<<10)|(risk<<20));
    }
    return data;
}();
struct Ledger {
    I16 *a,*b;
    int n=0;
    int risk[2]{},siege=0;
    void put(int white,int black){++n;a[n]=I16(white);b[n]=I16(black);}
    void both(int start,int stride,int c,int index){
        put(start+stride*c+index,start+stride*(1-c)+index);
    }
    template<int Mode> inline void build(const Board& x) {
        static_assert(Mode>=1&&Mode<=3);
        // Depth 21 folds the bias and both zero CHECKS rows into SIEGE.
        n=0;
        if constexpr(Mode!=3)put(0,0);
        const U64 occ=x.occ();
        U64 sole=0,overloaded=0;
        U8 debts[64]{};
        U64 unsafe[2]{};
        if constexpr(Mode>=2)for(int c=0;c<2;++c)
            unsafe[c]=x.by[c]|pawn_hits(1-c,x.pcs(1-c,PAWN));
        if constexpr(Mode==3){
            ContactRows contact[2];
            U64 touched[2]{},reach[2]{},backup[2]{},type_mask[2][6]{};
            auto extend=[&](int c,U64 mask) {
                backup[c]|=reach[c]&mask;
                reach[c]|=mask;
            };
            const U64 targets=occ&~x.bb[KING];
            // Iterate expensive attackers first so every later write replaces the source
            // with a cheaper one. Only the single-defender case needs its exact square.
#pragma GCC unroll 2
            for(int c=0;c<2;++c){
                auto nonpawn=[&](int t){
                    for(U64 items=x.pcs(c,t);items;){
                        int s=pop(items);
                        U64 mask=attacks(piece(c,t),s,occ);
                        extend(c,mask);
                        type_mask[c][t]|=mask;
                        int m=std::popcount(mask&~unsafe[c]);
                        both(ROOM,4*28,c,(t-2)*28+m);
                    }
                };
                nonpawn(QUEEN);
                nonpawn(ROOK);
                nonpawn(BISHOP);
                nonpawn(KNIGHT);
                const U64 pawns=x.pcs(c,PAWN);
                const U64 p1=c?(pawns&~FILEA)>>9:(pawns&~FILEA)<<7;
                const U64 p2=c?(pawns&~FILEH)>>7:(pawns&~FILEH)<<9;
                extend(c,p1);
                extend(c,p2);
                const U64 king=tables::king[x.king(c)];
                touched[c]=(reach[c]|king)&targets;
                contact[c].assign(p1|p2,type_mask[c][KNIGHT]|type_mask[c][BISHOP],
                                  type_mask[c][ROOK],type_mask[c][QUEEN],king,reach[c],backup[c]);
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
                if(options)both(CHECKS,16,c,options);
                siege|=int(pressure>=3 || options || seam);
            }
#pragma GCC unroll 2
            for(int c=0;c<2;++c){
                const U64 covered=touched[c]&~touched[1-c]&x.by[c];
                const U64 exposed=touched[1-c]&x.by[c];
                U64 ours=contact[c].pack(covered);
                // Spark 22. Keep the two lists in ascending square order.
#if defined(__AVX2__) && defined(__BMI2__)
                // Covered targets are non-kings. Deposit (piece type - 1) into
                // one nibble each, in the same order as the pressure nibbles.
                constexpr U64 every=0x1111111111111111ULL;
                const U64 types=
                    _pdep_u64(_pext_u64(x.bb[KNIGHT]|x.bb[ROOK],covered),every) |
                    _pdep_u64(_pext_u64(x.bb[BISHOP]|x.bb[ROOK],covered),every<<1) |
                    _pdep_u64(_pext_u64(x.bb[QUEEN],covered),every<<2);
                const __m128i pairs=_mm_unpacklo_epi8(_mm_cvtsi64_si128(ours),_mm_cvtsi64_si128(types));
                const __m128i odd=_mm_srli_epi16(pairs,4);
                const __m256i spread=_mm256_set_m128i(_mm_unpackhi_epi16(pairs,odd),
                                                      _mm_unpacklo_epi16(pairs,odd));
                const __m256i values=_mm256_maddubs_epi16(
                    _mm256_and_si256(spread,_mm256_set1_epi8(15)),_mm256_set1_epi16(121*256+1));
                // At most 35 rows precede white, and 65 precede black.
                // Unused lanes stay outside the active list until overwritten.
                assert(n+16<ledger_stride(Mode));
                _mm256_storeu_si256((__m256i*)(a+n+1),
                    _mm256_add_epi16(values,_mm256_set1_epi16(CELL+5*121*c)));
                _mm256_storeu_si256((__m256i*)(b+n+1),
                    _mm256_add_epi16(values,_mm256_set1_epi16(CELL+5*121*(1-c))));
                n+=std::popcount(covered);
#else
                for(U64 v=covered;v;ours>>=4){
                    int s=pop(v),t=type(x.at[s])-1,def=int(ours&15);
                    both(CELL,5*121,c,t*121+def);
                }
#endif
                ours=contact[c].pack(exposed);
                U64 theirs=contact[1-c].pack(exposed);
                for(U64 v=exposed;v;ours>>=4,theirs>>=4){
                    int s=pop(v),t=type(x.at[s])-1;
                    const int def=int(ours&15);
                    const auto rec=contested[(t<<8)|((theirs&15)<<4)|def];
                    risk[c]=std::max(risk[c],int(rec>>20));
                    both(CELL,5*121,c,rec&1023);
                    int f=fileof(s);
                    int loc=rankrel(c,s)*4+std::min(f,7-f);
                    both(TOUCH,5*5*32,c,((rec>>10)&1023)+loc);
                    if(unsigned(def-1)<5){
                        // Only a sole defender needs a source square.
                        int d=std::countr_zero(x.attackers(s,c,occ));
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
                    const int cost=1+(ae-1)%5;
                    if(!def || cost<tier[t+1] || (ae>5 && def<=5 && cost==tier[t+1]))
                        risk[c]=std::max(risk[c],tier[t+1]);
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
    // Four 2-bit axes in a ring. Read adjacent pairs, one per output tile.
    int context(const Board& x,int phase) const {
        const int exposure=risk[0]&&risk[1]?3:std::min(2,risk[0]+risk[1]);
        const int danger=2*int(bool(x.bb[QUEEN]))+siege;
        const U64 w=x.pcs(WHITE,PAWN),b=x.pcs(BLACK,PAWN);
        const int advance=bool((w&(RANK7|(RANK7>>8)))|(b&(RANK2|(RANK2<<8))));
        const int locked=bool((w<<8)&b);
        const int pawn=2*advance+locked;
        return phase|(exposure<<2)|(danger<<4)|(pawn<<6)|(phase<<8);
    }
    void list(const Board& x,int mode){
        if(mode==1)build<1>(x);
        if(mode==2)build<2>(x);
        if(mode==3)build<3>(x);
    }
};
}
