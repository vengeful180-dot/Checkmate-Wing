#pragma once
#include "route.hpp"
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef RISE04_TRACE
#include <ostream>
#endif

namespace cm::nn {
#ifdef RISE04_TRACE
struct RefreshTrace {
    U64 updates=0,nulls=0,switches=0,kings=0,views=0,cold=0,again=0,full=0,actual=0,hits=0,delta=0;
    void report(std::ostream& out){
        for(U64 n:{updates,nulls,switches,kings,views,cold,again,full,actual,hits,delta})out<<' '<<n;
        *this={};
    }
};
inline thread_local RefreshTrace trace;
#endif

// One short-lived cache per Search worker. Re-entry into a specific
// expert, king region and orientation only needs changed piece-square rows.
// The input map is compared directly, without any board-hash assumptions.
struct FrameRefresh {
    static constexpr int width=352;
    struct alignas(64) Entry {
        I16 sum[width];
        U8 at[64];
        U64 occ;
        U8 rights;
    };
    U64 initialized=0;
    Entry entry[64];
    static U64 changes(const U8* a,const U8* b) {
#if defined(__AVX2__)
        auto equal=[&](int i){
            auto x=_mm256_loadu_si256((const __m256i*)(a+i));
            auto y=_mm256_loadu_si256((const __m256i*)(b+i));
            return U32(_mm256_movemask_epi8(_mm256_cmpeq_epi8(x,y)));
        };
        return ~(U64(equal(0))|(U64(equal(32))<<32));
#else
        U64 d=0;
        for(int i=0;i<64;i++)if(a[i]!=b[i])d|=bit(i);
        return d;
#endif
    }
    static void combine(I16* out,I16* save,const I16* src,const I16* const* rows,int cut,int n){
#if defined(__AVX2__)
        // Each tile fits in eleven registers. The source may alias save.
        for(int j=0;j<width;j+=176){
            __m256i v[11];
#pragma GCC unroll 11
            for(int i=0;i<11;++i)v[i]=_mm256_loadu_si256((const __m256i*)(src+j+16*i));
            for(int k=0;k<cut;++k){
#pragma GCC unroll 11
                for(int i=0;i<11;++i)v[i]=_mm256_sub_epi16(v[i],_mm256_loadu_si256((const __m256i*)(rows[k]+j+16*i)));
            }
            for(int k=cut;k<n;++k){
#pragma GCC unroll 11
                for(int i=0;i<11;++i)v[i]=_mm256_add_epi16(v[i],_mm256_loadu_si256((const __m256i*)(rows[k]+j+16*i)));
            }
#pragma GCC unroll 11
            for(int i=0;i<11;++i){
                _mm256_storeu_si256((__m256i*)(out+j+16*i),v[i]);
                _mm256_storeu_si256((__m256i*)(save+j+16*i),v[i]);
            }
        }
#else
        for(int i=0;i<width;++i){
            int total=src[i];
            for(int k=0;k<cut;++k)total-=rows[k][i];
            for(int k=cut;k<n;++k)total+=rows[k][i];
            out[i]=save[i]=I16(total);
        }
#endif
    }
    void rebuild(const Board& b,const features::Frame& f,const I16* frame,I16* out){
        constexpr int buckets=16;
        int key=f.c*32+int((f.flip&7)!=0)*16+f.offset/features::base;
        assert(unsigned(key)<64);
        Entry& prior=entry[key];
        const I16* source=frame+(buckets*features::base+4)*width;
        U64 add=b.occ(),sub=0;
        U8 lost=0,gained=b.castle;
        if(initialized&bit(key)){
            U64 dirty=changes(b.at,prior.at);
            U64 less=prior.occ&dirty,more=add&dirty;
            if(std::popcount(less)+std::popcount(more)<std::popcount(add)){
                source=prior.sum;
                sub=less;
                add=more;
                lost=prior.rights&~b.castle;
                gained=b.castle&~prior.rights;
            }
        }
        const I16* rows[2*features::frame_stride];
        int n=0;
        while(sub){int s=pop(sub);rows[n++]=frame+f.psq(prior.at[s],s)*width;}
        for(U64 m=lost;m;)rows[n++]=frame+f.right(pop(m),buckets)*width;
        const int cut=n;
        while(add){int s=pop(add);rows[n++]=frame+f.psq(b.at[s],s)*width;}
        for(U64 m=gained;m;)rows[n++]=frame+f.right(pop(m),buckets)*width;
        combine(out,prior.sum,source,rows,cut,n);
#ifdef RISE04_TRACE
        ++trace.views;
        if(!(initialized&bit(key)))++trace.cold;
        else if(source!=prior.sum)++trace.again;
        else ++trace.hits;
        trace.full+=1+std::popcount(b.occ())+std::popcount(b.castle);
        trace.actual+=n+(source!=prior.sum);
#endif
        initialized|=bit(key);
        std::memcpy(prior.at,b.at,64);
        prior.occ=b.occ();
        prior.rights=b.castle;
    }
};
}
