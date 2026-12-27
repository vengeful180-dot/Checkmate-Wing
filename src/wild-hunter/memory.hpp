#pragma once
#include "net.hpp"
#include <atomic>
#include <memory>
#include <algorithm>
#include <array>
#include <cmath>

namespace cm {
constexpr int MATE=31000, PLY_LIMIT=126, MATE_BOUND=MATE-PLY_LIMIT-2, INF=32000, NONE=32500;
inline int tt_store(int x,int ply){return x>=MATE_BOUND?x+ply:x<=-MATE_BOUND?x-ply:x;}
inline int tt_value(int x,int ply){return x>=MATE_BOUND?x-ply:x<=-MATE_BOUND?x+ply:x;}
enum Bound { MISS=0,UPPER=1,LOWER=2,EXACT=3 };
struct Hit {
    Move move{};
    int score=0,depth=-1,bound=MISS,age=0;
    bool cuts(int a,int b) const {return bound==EXACT||(bound==UPPER&&score<=a)||(bound==LOWER&&score>=b);}
};
class Table {
    // All persistent model information lives in the net. This is a volatile
    // search cache. A concurrent reader rejects a mismatched key/value pair.
    struct Slot {std::atomic<U64> lock{0},data{0};};
    struct alignas(64) Bucket {Slot slot[4];};
    static_assert(sizeof(Bucket)==64);
    size_t size=0;
    std::unique_ptr<Bucket[]> storage;
    U32 stamp=1;
    inline size_t index(U64 key) const {return size_t((__uint128_t(key)*size)>>64);}
public:
    explicit Table(size_t mb=32){resize(mb);}
    void resize(size_t mb){
        size=std::max<size_t>(1,mb)*16384;
        storage=std::make_unique<Bucket[]>(size);stamp=1;
    }
    void clear(){
        for(size_t i=0;i<size;i++)for(auto& s:storage[i].slot){s.lock.store(0,std::memory_order_relaxed);s.data.store(0,std::memory_order_relaxed);}
        stamp=1;
    }
    void advance(){stamp=(stamp+1)&255u;}
    int hashfull() const {
        int count=0;
        for(int i=0;i<250;++i)for(auto& s:storage[i].slot){
            U64 d=s.data.load(std::memory_order_relaxed);
            count+=bool(d)&&U8(d>>42)==stamp;
        }
        return count;
    }
    void prefetch(U64 key) const {__builtin_prefetch(storage.get()+index(key),0,1);}
    Hit probe(U64 key,int ply) const {
        const Bucket& b=storage[index(key)];
        for(const auto& e:b.slot){
            U64 h=e.lock.load(std::memory_order_relaxed);
            U64 v=e.data.load(std::memory_order_relaxed);
            if((h^v)==key && v){
                return {Move(U16(v)),tt_value(I16(v>>16),ply),int(U8(v>>32)),int((v>>40)&3),int(U8(v>>42))};
            }
        }
        return {};
    }
    void store(U64 key,int ply,int depth,int score,int bound,Move m){
        Bucket& b=storage[index(key)];
        Slot* where=&b.slot[0];
        int worst=1000;
        for(auto& e:b.slot){
            U64 v=e.data.load(std::memory_order_relaxed);
            if(!v){where=&e;break;}
            int d=U8(v>>32),age=U8(v>>42),q=int((v>>40)&3);
            int old=(stamp-age)&255;
            if((e.lock.load(std::memory_order_relaxed)^v)==key){
                if(!m)m=Move(U16(v));
                if(!old&&bound!=EXACT&&d>depth+3)return;
                where=&e;break;
            }
            int fit=d+3*(q==EXACT)-std::min(80,5*old);
            if(fit<worst){worst=fit;where=&e;}
        }
        U64 data=U64(m.raw)|(U64(U16(tt_store(score,ply)))<<16)|(U64(U8(depth))<<32)|
                 (U64(bound)<<40)|(U64(stamp)<<42);
        where->data.store(data,std::memory_order_relaxed);
        where->lock.store(key^data,std::memory_order_relaxed);
    }
};
constexpr int id(int pc,int to){return ((color(pc)*6+type(pc)-1)<<6)+to;}
constexpr int TYPES=768;
struct History {
    I16 move[2][4096]{};
    I16 cap[TYPES][7]{};
    I16 cont[TYPES][TYPES]{};
    Move counter[TYPES]{};
    I16 pawn[2][16384]{};
    I16 material[2][2][8192]{};
    inline static void add(I16& v,int delta) {
        delta=std::clamp(delta,-4096,4096);
        v=I16(v+delta-v*std::abs(delta)/16384);
    }
    int correction(const Board& b) const {
        int c=b.stm;
        return (2*int(pawn[c][b.pawns&16383])+material[c][0][b.nonpawn[0]&8191]+
                material[c][1][b.nonpawn[1]&8191])/256;
    }
    void learn(const Board& b,int depth,int error){
        int delta=std::clamp(error,-160,160)*64;
        int n=std::min(16,depth+1);
        auto learn_one=[&](I16& v){v=I16(v+(delta-v)*n/128);};
        int c=b.stm;
        learn_one(pawn[c][b.pawns&16383]);
        for(int k=0;k<2;k++)learn_one(material[c][k][b.nonpawn[k]&8191]);
    }
};
struct EvalCache {
    // All workers on this Engine use the same validated network. Share only
    // raw, orientation-normalized integer pairs. Keep corrections private.
    // 23 bits in the slot address + 41 bits in the word verify the full key.
    // Store exact White score and unrounded sum, never a clipped estimate.
    static constexpr size_t sharedCount=size_t(1)<<23;
    static constexpr U64 mask=sharedCount-1;
    std::atomic<U64>* shared=nullptr;
    struct Line {U64 key;I16 w,b;int padding;};
    alignas(64) std::array<Line,131072> a{};
    static_assert(sizeof(Line)==16);
    static size_t first(U64 key){return key&131070;}
    static U64 hash(const Board& b){
        return b.key^(b.stm?tables::zside:0)^tables::zep[b.ep];
    }
    void prefetch(const Board& b) const {
        if(shared)__builtin_prefetch(shared+(hash(b)&mask),0,1);
        else __builtin_prefetch(&a[first(hash(b))],0,1);
    }
    bool get(const Board& b,nn::Pair& v) const {
        auto key=hash(b);
        if(shared){
            const U64 word=shared[key&mask].load(std::memory_order_relaxed);
            if(!word||!key||((word^key)&~mask))return false;
            const int w=int(word&4095)-2048;
            const int k=int((word>>12)&2047)-512-w;
            v=b.stm?nn::Pair{k,w}:nn::Pair{w,k};
            return true;
        }
        const auto* bucket=&a[first(key)];
        const auto& z=bucket[bucket[0].key!=key];
        if(z.key!=key||!key)return false;
        v=b.stm?nn::Pair{z.b,z.w}:nn::Pair{z.w,z.b};
        return true;
    }
    void set(const Board& b,const nn::Pair& v){
        auto key=hash(b);
        if(shared){
            const unsigned w=unsigned((b.stm?v.other:v.now)+2048);
            const unsigned sum=unsigned(v.now+v.other+512);
            if(w<4096&&sum<2048&&key){
                const U64 word=(key&~mask)|(U64(sum)<<12)|w;
                // Zero is always a miss, including the rare all-zero encoding.
                shared[key&mask].store(word,std::memory_order_relaxed);
            }
            return;
        }
        // A collision evicts the older entry of this two-slot FIFO.
        auto& z=a[first(key)];
        a[first(key)+1]=z;
        z={key,I16(b.stm?v.other:v.now),I16(b.stm?v.now:v.other),0};
    }
};
struct Memory {
    History hist;
    EvalCache cache;
};
}
