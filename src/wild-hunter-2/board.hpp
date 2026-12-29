#pragma once
#include "record.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <cmath>
#include <sstream>
#include <vector>
#if defined(__BMI2__)
#include <immintrin.h>
#endif

namespace cm {
constexpr const char* START="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
constexpr U64 RANK1=255, RANK2=255ULL<<8, RANK7=255ULL<<48, RANK8=255ULL<<56;
constexpr U64 FILEA=0x0101010101010101ULL, FILEH=FILEA<<7;
constexpr int forward(int side){return side==WHITE?8:-8;}
constexpr int relative(int side,int s) {return s^(side*56);}
constexpr int rankrel(int side,int s) {return rankof(relative(side,s));}
constexpr U64 pawn_hits(int c,U64 b){
    return c ? ((b&~FILEA)>>9)|((b&~FILEH)>>7) : ((b&~FILEA)<<7)|((b&~FILEH)<<9);
}
namespace tables {
inline U64 knight[64],king[64],pawn[2][64],between[64][64],line[64][64];
inline U8 keep_rights[64];
inline U64 safe_push[64],king_rays[64];
inline U64 beyond[64][64];
inline U64 zpc[16][64],zcastle[16],zep[65],zside,zhm[32];
struct Slide { U64 mask; int offset; };
inline Slide desc[2][64];
alignas(64) inline U64 table[107648];
inline int index(U64 b,U64 mask) {
#if defined(__BMI2__)
    return int(_pext_u64(b,mask));
#else
    int n=0,j=1;
    while(mask){if(b&(mask&-mask))n|=j; j<<=1; mask&=mask-1;}
    return n;
#endif
}
inline U64 step(int s,int df,int dr){
    const int f=fileof(s)+df,r=rankof(s)+dr;
    return unsigned(f)<8 && unsigned(r)<8 ? bit(8*r+f) : 0;
}
inline U64 slow_slide(int s,int diag,U64 occ,bool mask=false){
    U64 a=0;
    for(int df=-1;df<=1;++df)for(int dr=-1;dr<=1;++dr){
        if((!df&&!dr) || int(df!=0&&dr!=0)!=diag) continue;
        int t=s;
        while(U64 b=step(t,df,dr)){
            t=std::countr_zero(b);
            if(!mask||step(t,df,dr))a|=b;
            if(occ&b)break;
        }
    }
    return a;
}
inline void init(){
    static const bool done=[](){
        U64 seed=0x173326d812dc1f47ULL;
        auto rand=[&](){
            U64 z=(seed+=0x9e3779b97f4a7c15ULL);
            z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
            z=(z^(z>>27))*0x94d049bb133111ebULL;
            return z^(z>>31);
        };
        for(auto& row:zpc) for(auto& v:row) v=rand();
        for(auto& v:zcastle)v=rand();
        for(int i=0;i<64;i++)zep[i]=rand();
        zside=rand();
        for(auto& v:zhm)v=rand();
        int n=0;
        for(int s=0;s<64;++s){
            keep_rights[s]=15;
            // A straight pawn push can expose a rank or diagonal attack.
            // A pawn shielding a file keeps blocking it after a straight push.
            safe_push[s]=~((RANK1<<(s&56))|slow_slide(s,1,0));
            for(int f=-2;f<=2;++f)for(int r=-2;r<=2;++r){
                if(f*f+r*r==5) knight[s]|=step(s,f,r);
                if(f*f+r*r>0&&f*f+r*r<=2)king[s]|=step(s,f,r);
            }
            for(int c=0;c<2;++c) pawn[c][s]=pawn_hits(c,bit(s));
            for(int d=0;d<2;++d){
                U64 m=slow_slide(s,d,0,true),sub=0;
                desc[d][s]={m,n};
                do {
                    assert(n+index(sub,m)<107648);
                    table[n+index(sub,m)]=slow_slide(s,d,sub);
                    sub=(sub-m)&m;
                }while(sub);
                n+=1<<std::popcount(m);
                U64 ray=slow_slide(s,d,0);
                king_rays[s]|=ray;
                for(U64 b=ray;b;){
                    int t=pop(b);
                    const U64 blocked=slow_slide(s,d,bit(t));
                    beyond[s][t]=ray&~blocked;
                    between[s][t]=blocked&slow_slide(t,d,bit(s));
                    line[s][t]=(ray&slow_slide(t,d,0))|bit(s)|bit(t);
                }
            }
        }
        assert(n==107648);
        keep_rights[0]=13;keep_rights[4]=12;keep_rights[7]=14;
        keep_rights[56]=7;keep_rights[60]=3;keep_rights[63]=11;
        return true;
    }();
    (void)done;
}
}
inline U64 rook_hits(int s,U64 occ){
    const auto& d=tables::desc[0][s];return tables::table[d.offset+tables::index(occ,d.mask)];
}
inline U64 bishop_hits(int s,U64 occ){
    const auto& d=tables::desc[1][s];return tables::table[d.offset+tables::index(occ,d.mask)];
}
inline U64 attacks(int pc,int s,U64 occ){
    switch(type(pc)){
        case PAWN:return tables::pawn[color(pc)][s];
        case KNIGHT:return tables::knight[s];
        case BISHOP:return bishop_hits(s,occ);
        case ROOK:return rook_hits(s,occ);
        case QUEEN:return bishop_hits(s,occ)|rook_hits(s,occ);
        case KING:return tables::king[s];
        default: return 0;
    }
}
enum Special { NORMAL=0, CASTLE=1, EP=6 }; // Promotion uses the promoted piece type.
struct Move {
    U16 raw;
    constexpr Move():raw(0){}
protected:
    struct Unwritten {};
    explicit Move(Unwritten){}
public:
    explicit constexpr Move(U16 r):raw(r){}
    constexpr Move(int f,int t,int k=NORMAL):raw(U16(f|(t<<6)|(k<<12))){}
    constexpr int from() const { return raw&63; }
    constexpr int to() const { return (raw>>6)&63; }
    constexpr int kind() const { return raw>>12; }
    constexpr bool promotion() const { return kind()>=KNIGHT && kind()<=QUEEN; }
    constexpr explicit operator bool() const {return raw!=0;}
    constexpr bool operator==(const Move&) const=default;
    std::string uci() const {
        if(!raw)return "0000";
        auto s=square_name(from())+square_name(to());
        if(promotion())s+=codes[kind()+8];
        return s;
    }
};
// Keep Move{} zero while leaving unwritten buffer capacity untouched.
struct MoveSlot : Move {
    MoveSlot():Move(Unwritten{}){}
    MoveSlot(Move m):Move(m){}
};
struct Moves {
    MoveSlot a[256]; int n=0;
    const MoveSlot* begin() const {return a;}
    const MoveSlot* end() const {return a+n;}
    void push(Move m) {assert(n<256);a[n++]=m;}
    void targets(int s,U64 b){while(b)push(Move(s,pop(b)));}
    template<bool Sparse> void piece_targets(int s,U64 b){
        if constexpr(Sparse){
            // Most tactical target sets have zero or one bit. pop(0) uses
            // std::countr_zero(0), which is defined to return 64. Its slot
            // remains outside [0,n) and will be overwritten by the next move.
            if(n<256)[[likely]]{
                const bool any=b!=0;
                a[n]=Move(s,pop(b));n+=any;
            }
        }
        targets(s,b);
    }
    void promote(int s,int t){for(int p:{QUEEN,KNIGHT,ROOK,BISHOP})push(Move(s,t,p));}
};
// Always encoded as moving piece first, followed by either captured piece or castle rook.
struct Changes {
    struct Atom {U8 pc,sq;};
    Atom sub[2]{},add[2]{};
    int count() const {return int(sub[0].pc!=0)+int(sub[1].pc!=0)+int(add[0].pc!=0)+int(add[1].pc!=0);}
};
constexpr int EXCHANGE[7]={0,100,320,334,503,950,20000};
struct Board {
    U64 bb[7]{},by[2]{},key=0,pawns=0,nonpawn[2]{};
    U8 at[64]{};
    U8 stm=WHITE,castle=0,ep=64,half=0;
    int full=1;
    inline U64 occ() const {return by[0]|by[1];}
    inline U64 pcs(int c,int t) const {return by[c]&bb[t];}
    inline int king(int c) const {return std::countr_zero(pcs(c,KING));}
    inline U64 bishops() const {return bb[BISHOP]|bb[QUEEN];}
    inline U64 rooks() const {return bb[ROOK]|bb[QUEEN];}
    inline U64 all_attackers(int t,U64 occupied) const {
        return ((tables::pawn[1][t]&pcs(WHITE,PAWN))|(tables::pawn[0][t]&pcs(BLACK,PAWN))|
            (tables::knight[t]&bb[KNIGHT])|(tables::king[t]&bb[KING])|
            (bishop_hits(t,occupied)&bishops())|(rook_hits(t,occupied)&rooks()))&occupied;
    }
    inline U64 attackers_before_mask(int t,int c,U64 occupied) const {
        return ((tables::pawn[1-c][t]&bb[PAWN]) | (tables::knight[t]&bb[KNIGHT])
              | (tables::king[t]&bb[KING]) | (bishop_hits(t,occupied)&bishops()) | (rook_hits(t,occupied)&rooks())) & by[c];
    }
    inline U64 attackers(int t,int c,U64 occupied) const {
        return attackers_before_mask(t,c,occupied)&occupied;
    }
    inline bool attacked(int t,int c,U64 occupied) const {
        U64 side=by[c]&occupied;
        if(((tables::pawn[1-c][t]&bb[PAWN])|(tables::knight[t]&bb[KNIGHT])|(tables::king[t]&bb[KING]))&side)return true;
        if((bishops()&side) && (bishop_hits(t,occupied)&bishops()&side))return true;
        return (rooks()&side) && (rook_hits(t,occupied)&rooks()&side);
    }
    bool check(int c) const {return attacked(king(c),1-c,occ());}
    bool check() const {return check(stm);}
    // With full occupancy, by[1-stm] has already excluded every empty square.
    U64 checkers() const {return attackers_before_mask(king(stm),1-stm,occ());}
    U64 pinned(int c) const {
        int k=king(c);
        U64 out=0;
        U64 snipers=((rook_hits(k,0)&rooks())|(bishop_hits(k,0)&bishops()))&by[1-c];
        while(snipers){
            int p=pop(snipers);
            U64 block=tables::between[k][p]&occ();
            if(std::has_single_bit(block))out|=block;
        }
        return out&by[c];
    }
    inline void put(int s,int p){
        assert(!at[s] && type(p)>=1&&type(p)<=6);
        U64 b=bit(s),z=tables::zpc[p][s];
        at[s]=p;by[color(p)]|=b;bb[type(p)]|=b;key^=z;
        if(type(p)==PAWN)pawns^=z;
        else nonpawn[color(p)]^=z;
    }
    inline void lift(int s,int p){
        assert(at[s]==p && p);
        U64 b=bit(s),z=tables::zpc[p][s];
        at[s]=0;by[color(p)]^=b;bb[type(p)]^=b;key^=z;
        if(type(p)==PAWN)pawns^=z;
        else nonpawn[color(p)]^=z;
    }
    // A non-capturable ep square does not distinguish repetitions, including a pinned capturer.
    inline bool legal_ep(int t,int c) const {
        U64 from=tables::pawn[1-c][t]&pcs(c,PAWN);
        if(!from||at[t]||at[t-forward(c)]!=piece(1-c,PAWN))return false;
        U64 o=(occ()^bit(t-forward(c)))|bit(t);
        while(from){
            int s=pop(from);
            if(!attacked(king(c),1-c,o^bit(s)))return true;
        }
        return false;
    }
    inline void finish(){
        if(ep!=64 && !legal_ep(ep,stm))ep=64;
        key^=tables::zcastle[castle]^tables::zep[ep]^(stm?tables::zside:0);
    }
    static Board unpack(const Record& x) {
        Board b;
        b.stm=x.side(); b.castle=x.rights();b.ep=x.ep;b.half=x.half;b.full=x.ply/2+1;
        x.each([&](int s,int p){b.put(s,p);});
        b.finish();
        return b;
    }
    Record pack(int score=0,int flag=0,U16 group=0) const {
        Record x;
        x.flags=U8(stm|(castle<<1)|(flag<<5));x.ep=ep;x.half=half;
        x.score=I16(std::clamp(score,-32767,32767));x.group=group;
        x.ply=std::min(254,2*(full-1))+stm;
        U64 b=occ();
        for(int i=0;b;i++){int s=pop(b);x.add(i,s,at[s]);}
        return x;
    }
    static Board fen(std::string_view f) {
        auto bad=[](){ throw std::invalid_argument("invalid FEN"); };
        std::istringstream in{std::string(f)};
        std::string layout,side,rights,en,hm="0",fm="1",extra;
        if(!(in>>layout>>side>>rights>>en))bad();
        if(in>>hm){if(!(in>>fm)||in>>extra)bad();}
        auto number=[&](const std::string& str,int lo,int hi){
            int n=0;auto [p,ec]=std::from_chars(str.data(),str.data()+str.size(),n);
            if(ec!=std::errc{}||p!=str.data()+str.size()||n<lo||n>hi)bad();
            return n;
        };
        Board b;
        int r=7,c=0;
        for(char ch:layout){
            if(ch=='/'){if(c!=8||--r<0)bad();c=0;continue;}
            if(ch>='1'&&ch<='8'){c+=ch-'0';if(c>8)bad();continue;}
            int p=int(codes.find(ch));
            if(c>=8||p<=0||type(p)>KING||type(p)==EMPTY)bad();
            b.put(8*r+c++,p);
        }
        if(r||c!=8||(side!="w"&&side!="b"))bad();
        b.stm=side=="b";
        for(int i=0;i<2;++i){
            if(!std::has_single_bit(b.pcs(i,KING))||std::popcount(b.by[i])>16||std::popcount(b.pcs(i,PAWN))>8)bad();
        }
        if((b.bb[PAWN]&(RANK1|RANK8))||b.check(1-b.stm))bad();
        if(rights!="-")for(char ch:rights){
            auto i=std::string_view("KQkq").find(ch);
            if(i>=4 || b.castle&(1<<i))bad();
            int col=int(i)/2, sq=relative(col,i%2?0:7);
            if(b.king(col)!=relative(col,4)||b.at[sq]!=piece(col,ROOK))bad();
            b.castle|=1<<i;
        }
        if(en!="-"){
            int s=read_square(en);
            if(en.size()!=2||s>=64||rankrel(b.stm,s)!=5||b.at[s]||b.at[s+forward(b.stm)]||
               b.at[s-forward(b.stm)]!=piece(1-b.stm,PAWN))bad();
            b.ep=s;
        }
        b.half=std::min(number(hm,0,100000000),255);
        b.full=number(fm,1,100000000);b.finish();
        return b;
    }
    std::string fen() const {
        std::string f=pack().fen();return f.substr(0,f.rfind(' ')+1)+std::to_string(full);
    }
    inline bool capture(Move m) const {return at[m.to()]||m.kind()==EP;}
    inline bool loud(Move m) const {return at[m.to()]||m.kind()>=KNIGHT;}
    inline int victim(Move m) const {return m.kind()==EP ? PAWN:type(at[m.to()]);}
    inline int gain(Move m) const {
        return EXCHANGE[victim(m)]+(m.promotion()?EXCHANGE[m.kind()]-EXCHANGE[PAWN]:0);
    }
    inline void pass(){
        key^=tables::zside^tables::zep[ep];ep=64;
        full+=stm;stm^=1;half=std::min(int(half)+1,255);
    }
    // Input must be a generated pseudo-legal move. On false the child should be discarded.
    template<bool Generated=false> inline bool play(Move m,Changes* changes=nullptr) {
        // Keep castling, en passant and promotions on the complete path.
        if constexpr(Generated){
            if(m.kind()!=NORMAL)[[unlikely]]return play<false>(m,changes);
        }
        const int c=stm,s=m.from(),t=m.to(),pc=at[s];
        const int capSq=m.kind()==EP?t-forward(c):t, cap=at[capSq];
        const int newPc=m.promotion()?piece(c,m.kind()):pc;
        const int rights=castle & tables::keep_rights[s] & tables::keep_rights[t];
        assert(pc && color(pc)==c && (!cap || (color(cap)!=c && type(cap)!=KING)));
        if(changes){
            changes->sub[0]={U8(pc),U8(s)};changes->add[0]={U8(newPc),U8(t)};
            changes->sub[1]={U8(cap),U8(capSq)};changes->add[1]={0,0};
        }
        key^=tables::zside^tables::zep[ep]^tables::zcastle[castle]^tables::zcastle[rights];
        castle=rights;ep=64;
        half=(type(pc)==PAWN||cap)?0:std::min(255,half+1);
        if constexpr(Generated){
            // Same piece on both squares. Combine its two deltas, including
            // the case of a capture between pieces of the same type.
            const U64 move=bit(s)|bit(t),z=tables::zpc[pc][s]^tables::zpc[pc][t];
            at[s]=0;at[t]=pc;by[c]^=move;bb[type(pc)]^=move;key^=z;
            if(type(pc)==PAWN)pawns^=z;
            else nonpawn[c]^=z;
            if(cap){
                const U64 removed=tables::zpc[cap][t];
                by[1-c]^=bit(t);bb[type(cap)]^=bit(t);key^=removed;
                if(type(cap)==PAWN)pawns^=removed;
                else nonpawn[1-c]^=removed;
            }
        }else{
            lift(s,pc);
            if(cap)lift(capSq,cap);
            put(t,newPc);
            if(m.kind()==CASTLE){
                const int a=t>s?s+3:s-4, b=(s+t)/2,rook=piece(c,ROOK);
                lift(a,rook);put(b,rook);
                if(changes){changes->sub[1]={U8(rook),U8(a)};changes->add[1]={U8(rook),U8(b)};}
            }
        }
        // Generated non-king evasions block or remove the lone checker.
        // Leaving s can only uncover a slider farther out on the same ray.
        // A normal capture still blocks t. Always verify kings and en passant.
        const int k=king(c);
        if((!Generated||type(pc)==KING||m.kind()==EP||
             (tables::beyond[k][s]&by[1-c]&(bishops()|bb[ROOK])))
            &&attacked(k,1-c,occ()))return false;
        stm^=1;full+=c;
        if(type(pc)==PAWN && (s^t)==16 && legal_ep((s+t)/2,stm)){
            ep=(s+t)/2; key^=tables::zep[ep];
        }
        return true;
    }
    // In check the tactical generator returns all evasions, including quiet blocks.
    template<bool Tactical=false> inline void generate(Moves& out,U64 checks) const {
        const int c=stm,k=king(c);
        const U64 enemy=by[1-c],o=occ();
        U64 targets=Tactical&&!checks?enemy:~by[c];
        out.piece_targets<Tactical>(k,tables::king[k]&targets);
        if(checks){
            if(!std::has_single_bit(checks))return;
            targets=checks|tables::between[k][std::countr_zero(checks)];
        }else if(!Tactical && (castle&(3<<(2*c)))){
            U64 cleared=o^bit(k);
            if((castle&(WOO<<(2*c))) && !(o&(bit(k+1)|bit(k+2))) && !attacked(k+1,1-c,cleared))
                out.push(Move(k,k+2,CASTLE));
            if((castle&(WOOO<<(2*c))) && !(o&(bit(k-1)|bit(k-2)|bit(k-3))) && !attacked(k-1,1-c,cleared))
                out.push(Move(k,k-2,CASTLE));
        }
        for(U64 b=pcs(c,KNIGHT);b;){int s=pop(b);out.piece_targets<Tactical>(s,tables::knight[s]&targets);}
        for(U64 b=by[c]&bishops();b;){int s=pop(b);out.piece_targets<Tactical>(s,bishop_hits(s,o)&targets);}
        for(U64 b=by[c]&rooks();b;){int s=pop(b);out.piece_targets<Tactical>(s,rook_hits(s,o)&targets);}
        const int step=forward(c);
        U64 pawnsToVisit=pcs(c,PAWN);
        // In captures-only mode restrict sources, preserving pawn and promotion order.
        if(Tactical&&!checks)
            pawnsToVisit&=pawn_hits(1-c,enemy)|(c==WHITE?RANK7:RANK2);
        for(U64 b=pawnsToVisit;b;){
            const int s=pop(b),t=s+step;
            U64 caps=tables::pawn[c][s]&enemy&targets;
            if(rankrel(c,s)==6){
                while(caps)out.promote(s,pop(caps));
                if(!at[t] && (!checks || (targets&bit(t))))out.promote(s,t);
                continue;
            }
            out.targets(s,caps);
            if((!Tactical||checks)&&!at[t]){
                if(targets&bit(t))out.push(Move(s,t));
                if(rankrel(c,s)==1 && !at[t+step] && (targets&bit(t+step)))out.push(Move(s,t+step));
            }
        }
        if(ep<64)for(U64 b=tables::pawn[1-c][ep]&pcs(c,PAWN);b;)out.push(Move(pop(b),ep,EP));
    }
    template<bool Tactical=false> inline void generate(Moves& out) const {generate<Tactical>(out,checkers());}
    bool has_move() const {
        Moves ms;generate(ms);
        for(Move m:ms){Board b=*this;if(b.play(m))return true;}return false;
    }
    // Caller has established that our king is not in check.
    bool stalemate() const {
        const int k=king(stm);
        U64 occupied=occ();
        U64 forward_blocked=stm?occupied<<8:occupied>>8;
        if(pcs(stm,PAWN)&~forward_blocked&tables::safe_push[k])return false;
        U64 steps=tables::king[k]&~by[stm];
        while(steps){
            int sq=pop(steps);
            if(!attacked(sq,1-stm,occupied^bit(k)))return false;
        }
        return !has_move();
    }
    Move lookup(std::string_view text) const {
        Moves ms;generate(ms);
        for(Move m:ms)if(m.uci()==text){Board b=*this;if(b.play(m))return m;}
        return Move();
    }
    bool insufficient() const {
        if(bb[PAWN]|bb[ROOK]|bb[QUEEN])return false;
        U64 minors=bb[BISHOP]|bb[KNIGHT];
        if(!(minors&(minors-1)))return true;
        constexpr U64 dark=0xaa55aa55aa55aa55ULL;
        return !bb[KNIGHT]&&(!(minors&dark)||!(minors&~dark));
    }
    // Same-square exchanges in least valuable attacker order. The source
    // of the previous capture and this recapturer may BOTH expose a ray.
    // The target stays occupied but its original piece is out of the game.
    inline bool safe_retake(int side,int t,U64 o,U64 vacated,U64 u) const {
        const int k=king(side);
        if(!((vacated|u)&tables::king_rays[k]))return true;
        const U64 block=(o^u)|bit(t);
        const U64 sliders=(rook_hits(k,block)&rooks())|(bishop_hits(k,block)&bishops());
        return !(sliders&by[1-side]&o);
    }
    template<bool Test> int exchange(Move m,int floor) const {
        const int s=m.from(),t=m.to();
        int taken=m.promotion()?m.kind():type(at[s]);
        const int cash=gain(m);
        if(taken==KING)return Test?cash>=floor:cash; // king moves include castling
        int net[34],d=0,side=1-stm;
        int64_t budget=int64_t(cash)-floor;
        if constexpr(Test){
            if(budget<0)return false;
            if(budget>=EXCHANGE[taken]&&!(bit(t)&(RANK1|RANK8)))return true;
        }else net[0]=cash;
        U64 vacated=bit(s);
        if(m.kind()==EP)vacated|=bit(t-forward(stm));
        U64 o=occ()&~(vacated|bit(t));
        U64 a=all_attackers(t,o);
        while(U64 us=a&by[side]){
            int p=PAWN;
            U64 u;
            while(true){
                while(!(us&bb[p]))++p;
                u=us&bb[p];u&=-u;
                if(p==KING||safe_retake(side,t,o,vacated,u))break;
                us^=u;
                if(!us)break;
            }
            if(!us)break;
            o^=u;
            // Pinned pieces still cover squares for king moves.
            if(p==KING&&attacked(t,1-side,o))break;
            int value=EXCHANGE[taken];
            if(p==PAWN&&rankrel(side,t)==7){p=QUEEN;value+=EXCHANGE[QUEEN]-EXCHANGE[PAWN];}
            if constexpr(Test){
                // If this capture cannot exceed the remaining budget we
                // can stop. Otherwise reverse an integer inequality.
                if(value<=budget)return side!=stm;
                budget=value-budget-1;
                if(p==KING||(budget>=EXCHANGE[p]&&!(bit(t)&(RANK1|RANK8))))return side==stm;
            }else{
                net[d+1]=value-net[d];++d;
                if(p==KING)break;
            }
            taken=p;
            vacated=u;
            if(p==PAWN||p==BISHOP||p==QUEEN)a|=bishop_hits(t,o)&bishops();
            if(p==ROOK||p==QUEEN)a|=rook_hits(t,o)&rooks();
            a&=o;side^=1;
        }
        if constexpr(Test)return side!=stm;
        for(;d>0;--d)net[d-1]=std::min(net[d-1],-net[d]);
        return net[0];
    }
    int see(Move m) const {return exchange<false>(m,0);}
    bool see_ge(Move m,int floor) const {return exchange<true>(m,floor);}
};
inline uint64_t perft(const Board& b,int depth,bool verify=false){
    if(depth<=0)return 1;
    uint64_t n=0;
    Moves ms;b.generate(ms);
    for(Move m:ms){
        Board next=b;
        if(next.play(m)){
            if(verify){
                Board check=Board::fen(next.fen());
                if(next.key!=check.key||next.pawns!=check.pawns||next.nonpawn[0]!=check.nonpawn[0]||
                   next.nonpawn[1]!=check.nonpawn[1]||check.fen()!=next.fen()||
                   std::memcmp(check.at,next.at,sizeof(next.at))||std::memcmp(check.bb,next.bb,sizeof(next.bb)))
                    throw std::logic_error("state after "+m.uci()+" "+b.fen());
            }
            n+=depth==1?1:perft(next,depth-1,verify);
        }
    }
    return n;
}
}
