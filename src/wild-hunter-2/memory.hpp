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
    // Private cache. The address, tag and payload verify 15+16+33 key
    // bits. Two biased 15-bit scores cover the net's [-15000,15000]
    // range. Bit 30 distinguishes a valid entry from a zeroed slot.
    static constexpr U64 high=~((U64{1}<<31)-1);
    struct alignas(64) Line {
        U16 tag[8];  // slots 0..5, FIFO cursor in 6, padding in 7
        U64 data[6];
        unsigned find(U16 t) const {
#if defined(__AVX2__)
            auto tags=_mm_load_si128((const __m128i*)tag);
            return _mm_movemask_epi8(_mm_cmpeq_epi16(tags,_mm_set1_epi16(I16(t))))&0x555;
#else
            unsigned bits=0;
            for(unsigned i=0;i<6;++i)if(tag[i]==t)bits|=1u<<(2*i);
            return bits;
#endif
        }
    };
    std::array<Line,32768> a{};
    static_assert(sizeof(Line)==64 && sizeof(a)==2097152);
    static size_t first(U64 key){return key&32767;}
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
        const auto& z=a[first(key)];
        for(unsigned bits=z.find(U16(key>>15));bits;bits&=bits-1){
            const U64 word=z.data[std::countr_zero(bits)/2];
            if(!word||((word^key)&high))continue;
            const int w=int(word&32767)-16384;
            const int k=int((word>>15)&32767)-16384;
            v=b.stm?nn::Pair{k,w}:nn::Pair{w,k};
            return true;
        }
        return false;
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
        const unsigned w=unsigned(b.stm?v.other:v.now)+16384u;
        const unsigned k=unsigned(b.stm?v.now:v.other)+16384u;
        if(!key||(w|k)>32767u)return;
        auto& z=a[first(key)];
        const unsigned slot=z.tag[6];
        z.tag[6]=U16(slot==5?0:slot+1);
        z.tag[slot]=U16(key>>15);
        z.data[slot]=(key&high)|(U64{1}<<30)|(U64(k)<<15)|w;
    }
};
struct Memory {
    History hist;
    EvalCache cache;
};
}
