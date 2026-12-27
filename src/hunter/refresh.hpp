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
    static constexpr int buckets=features::summit_buckets;
    static_assert(buckets<=32);
    U32 initialized[4]{};
    Entry entry[4*buckets];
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
    template<bool Save=true>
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
                if constexpr(Save)_mm256_storeu_si256((__m256i*)(save+j+16*i),v[i]);
            }
        }
#else
        for(int i=0;i<width;++i){
            int total=src[i];
            for(int k=0;k<cut;++k)total-=rows[k][i];
            for(int k=cut;k<n;++k)total+=rows[k][i];
            out[i]=I16(total);
            if constexpr(Save)save[i]=I16(total);
        }
#endif
    }
    // Keep an exact view descriptor next to each materialized snapshot.
    struct Maps {
        features::Frame v[2]{{0,0,1},{0,0,1}};
        void reset(const Board& b){
            const int expert=features::expert(b);
            v[0]=features::routed(b,0,expert);
            v[1]=features::routed(b,1,expert);
        }
    };
    template<bool Capture>
    static void direct(I16* __restrict__ out,const I16* src,const I16* add,
                       const I16* sub,const I16* cap){
        for(int i=0;i<width;++i){
            int x=int(src[i])+add[i]-sub[i];
            if constexpr(Capture)x-=cap[i];
            out[i]=I16(x);
        }
    }
    template<class Snap> void step(const Board& a,const Board& b,const Snap& src,
                                   Snap& dst,const I16* frame,const Changes& e,
                                   const Maps& prev,Maps& next,bool single){
        // A non-king quiet move or pawn capture, without promotion,
        // preserves material phase, queen split and both king frames.
        if(!single || type(e.sub[0].pc)==KING ||
           e.sub[0].pc!=e.add[0].pc || type(e.sub[1].pc)>PAWN)
            next.reset(b);
        else next=prev;
#ifdef RISE04_TRACE
        ++trace.updates;
        trace.nulls+=single&&!e.sub[0].pc;
        int from=features::expert(a),to=features::expert(b);
        bool switched=from!=to||features::summit_split(a,from)!=features::summit_split(b,to);
        trace.switches+=switched;
        for(int c=0;c<2;++c)if(!switched&&
            (next.v[c].offset!=prev.v[c].offset||next.v[c].flip!=prev.v[c].flip))++trace.kings;
#endif
        if(!single || !e.sub[0].pc || a.castle!=b.castle || e.add[1].pc ||
           next.v[0].offset!=prev.v[0].offset || next.v[1].offset!=prev.v[1].offset ||
           next.v[0].flip!=prev.v[0].flip || next.v[1].flip!=prev.v[1].flip){
            advance(a,b,src,dst,frame,prev,next);
            return;
        }
#ifdef RISE04_TRACE
        trace.delta+=2*e.count();
#endif
        for(int c=0;c<2;++c){
            const auto& f=next.v[c];
            auto row=[&](Changes::Atom r){return frame+f.psq(r.pc,r.sq)*width;};
            const auto *add=row(e.add[0]),*sub=row(e.sub[0]);
            if(e.sub[1].pc)direct<true>(dst.v[c],src.v[c],add,sub,row(e.sub[1]));
            else direct<false>(dst.v[c],src.v[c],add,sub,nullptr);
        }
    }
    // A check or raw evaluation cache hit can leave several ancestors
    // without a frame. Compare endpoint boards directly. A row is reusable
    // only if both its feature map and its orientation are unchanged.
    template<class Snap> void advance(const Board& a,const Board& b,const Snap& src,
                                      Snap& dst,const I16* frame,const Maps& prev,const Maps& next){
        const U64 dirty=changes(a.at,b.at);
        for(int c=0;c<2;++c){
            const auto& f=next.v[c];const auto& g=prev.v[c];
            if(f.flip!=g.flip||f.offset!=g.offset){
                rebuild(b,f,frame,dst.v[c]);
                continue;
            }
            const I16* rows[2*features::frame_stride];
            int n=0;
            for(U64 m=dirty&a.occ();m;){
                int i=pop(m);rows[n++]=frame+f.psq(a.at[i],i)*width;
            }
            for(U64 m=a.castle&~b.castle;m;)rows[n++]=frame+f.right(pop(m),buckets)*width;
            const int cut=n;
            for(U64 m=dirty&b.occ();m;){
                int i=pop(m);rows[n++]=frame+f.psq(b.at[i],i)*width;
            }
            for(U64 m=b.castle&~a.castle;m;)rows[n++]=frame+f.right(pop(m),buckets)*width;
#ifdef RISE04_TRACE
            trace.delta+=n;
#endif
            combine<false>(dst.v[c],nullptr,src.v[c],rows,cut,n);
        }
    }
    void rebuild(const Board& b,const features::Frame& f,const I16* frame,I16* out){
        const int orientation=f.c*2+int((f.flip&7)!=0), bucket=f.bucket();
        assert(unsigned(bucket)<buckets);
        const U32 mask=U32{1}<<bucket;
        const bool warm=initialized[orientation]&mask;
        Entry& prior=entry[orientation*buckets+bucket];
        const I16* source=frame+(features::frame_rows(buckets)-1)*width;
        U64 add=b.occ(),sub=0;
        U8 lost=0,gained=b.castle;
        if(warm){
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
        if(!warm)++trace.cold;
        else if(source!=prior.sum)++trace.again;
        else ++trace.hits;
        trace.full+=1+std::popcount(b.occ())+std::popcount(b.castle);
        trace.actual+=n+(source!=prior.sum);
#endif
        initialized[orientation]|=mask;
        std::memcpy(prior.at,b.at,64);
        prior.occ=b.occ();
        prior.rights=b.castle;
    }
};
}
