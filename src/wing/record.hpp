#pragma once
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cm {
using U64 = uint64_t;
using U32 = uint32_t;
using U16 = uint16_t;
using U8 = uint8_t;
using I16 = int16_t;
// Internal and disk piece codes. a1=0, h8=63. No engine-specific evaluator is needed to read the files.
enum Type : int { EMPTY, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
constexpr int WHITE = 0, BLACK = 1, WOO = 1, WOOO = 2, BOO = 4, BOOO = 8;
constexpr std::string_view codes = ".PNBRQK..pnbrqk.";
constexpr int type(int pc) { return pc & 7; }
constexpr int color(int pc) { return pc >> 3; }
constexpr int piece(int c,int t) { return 8*c+t; }
constexpr U64 bit(int s) { return U64(1) << s; }
constexpr int rankof(int s) { return s >> 3; }
constexpr int fileof(int s) { return s & 7; }
constexpr int pop(U64& b) { int s=std::countr_zero(b); b&=b-1; return s; }
inline std::string square_name(int s) { return std::string{char('a'+fileof(s)),char('1'+rankof(s))}; }
constexpr int read_square(std::string_view v) {
    return v.size()>=2 && v[0]>='a' && v[0]<='h' && v[1]>='1' && v[1]<='8' ? 8*(v[1]-'1')+v[0]-'a' : 64;
}
struct Record {
    U64 occupied=0;
    U8 men[16]={};
    I16 score=0; // White perspective, source units (per dataset).
    U16 group=0; // low 16 bits of game sequence, NOT a global ID
    U8 flags=0;  // 0: black to move, 1..4: KQkq, 5..7: source flag
    U8 ep=64, half=0, ply=0;
    int side() const { return flags&1; }
    int rights() const { return (flags>>1)&15; }
    int kind() const { return flags>>5; }
    int man(int i) const { return (men[i/2]>>((i&1)*4))&15; }
    void add(int i, int s, int pc) { occupied|=bit(s); men[i/2]|=pc<<((i&1)*4); }
    template<class F> void each(F f) const {
        U64 b=occupied;
        for(int i=0;b;++i){int s=pop(b);f(s,man(i));}
    }
    std::string fen() const {
        std::string f;
        int pc[64]={};
        each([&](int s,int p){pc[s]=p;});
        for(int r=7;r>=0;--r){
            int n=0;
            for(int s=8*r;s<8*r+8;++s){
                if(!pc[s]){++n;continue;}
                if(n){f+=char('0'+n); n=0;}
                f+=codes[pc[s]];
            }
            if(n)f+=char('0'+n);
            if(r)f+='/';
        }
        f+=side()?" b ":" w ";
        if(!rights())f+='-';
        for(int i=0;i<4;i++)if(rights()&(1<<i))f+="KQkq"[i];
        f+=' ';f+=ep==64?"-":square_name(ep);
        f+=' ';f+=std::to_string(half);f+=' ';f+=std::to_string(ply/2+1);
        return f;
    }
};
static_assert(sizeof(Record)==32);
static_assert(std::endian::native==std::endian::little);
}
