#pragma once
#include "prism.hpp"
#include "crown15_weights.hpp"
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace cm::depth13 {
inline constexpr int R=16, Q=crown15::COUNT;
struct Header {
    char magic[8];
    U32 width, rank, sides, columns, count, crc;
};
static_assert(sizeof(Header)==32 && Q==1152);
static_assert(sizeof(float)==4 && sizeof(I16)==2);

struct alignas(64) Tables {
    crown15::Table side[2]; // even ply for root player, odd for opponent
};

class Weights {
    prism::packed::Storage weights;
    int width=0;
public:
    size_t count() const { return weights.size(); }
    void read(std::istream& in,U32 expected) {
        // Old models end immediately after the validated SPARK01 payload.
        if(in.peek()==std::char_traits<char>::eof()){
            if(!in.eof()||in.bad())throw std::runtime_error("quiet trailer read error");
            weights.clear(); width=0; return;
        }
        Header h{};
        if(!in.read(reinterpret_cast<char*>(&h),sizeof h)||std::memcmp(h.magic,"DQPAIR01",8)||
           h.width!=expected||(h.width!=64&&h.width!=96)||h.rank!=R||h.sides!=2||
           h.columns!=Q||h.count!=R*(2*h.width+Q))
            throw std::runtime_error("invalid quiet header");
        prism::packed::Storage data(h.count);
        const size_t bytes=data.size()*sizeof(float);
        if(!in.read(reinterpret_cast<char*>(data.data()),bytes)||in.peek()!=std::char_traits<char>::eof()||
           !in.eof()||in.bad()||nn::crc32(reinterpret_cast<const U8*>(data.data()),bytes)!=h.crc)
            throw std::runtime_error("quiet payload length or checksum failure");
        for(float v:data)if(!std::isfinite(v)||std::abs(v)>=64.f)
            throw std::runtime_error("invalid quiet weight");
        weights=std::move(data); width=int(h.width);
    }

    // Consume a single normalized branch token at D5. Fuse the conversion and
    // residual addition. Both sides share the reads from the larger basis.
    void generate(const float* x,Tables& dst) const {
        const float* a=weights.data();
        const float* b=a+width*2*R;
        alignas(64) float h[2*R]{};
#if defined(__AVX2__) && defined(__FMA__) && !defined(DEPTH13_SCALAR)
        __m256 z[4]{};
        for(int i=0;i<width;++i){
            const auto v=_mm256_broadcast_ss(x+i);
#pragma GCC unroll 4
            for(int j=0;j<4;++j)
                z[j]=_mm256_fmadd_ps(v,_mm256_load_ps(a+32*i+8*j),z[j]);
        }
        for(int j=0;j<4;++j)_mm256_store_ps(h+8*j,z[j]);

        auto rounded=[](__m256 s){
            s=_mm256_mul_ps(s,_mm256_set1_ps(100.f));
            s=_mm256_max_ps(_mm256_set1_ps(-72.f),_mm256_min_ps(_mm256_set1_ps(72.f),s));
            return _mm256_cvttps_epi32(_mm256_round_ps(s,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));
        };
        for(int i=0;i<Q;i+=32){
            __m256 u[4]{},v[4]{};
            for(int k=0;k<R;++k){
                const auto l=_mm256_broadcast_ss(h+k),r=_mm256_broadcast_ss(h+R+k);
#pragma GCC unroll 4
                for(int j=0;j<4;++j){
                    const auto w=_mm256_load_ps(b+Q*k+i+8*j);
                    u[j]=_mm256_fmadd_ps(l,w,u[j]);
                    v[j]=_mm256_fmadd_ps(r,w,v[j]);
                }
            }
#pragma GCC unroll 2
            for(int j=0;j<2;++j){
                const auto off=i+16*j;
                const auto base=_mm256_load_si256(reinterpret_cast<const __m256i*>(crown15::learned.data()+off));
                auto save=[&](const __m256* row,crown15::Table& t){
                    auto d=_mm256_packs_epi32(rounded(row[2*j]),rounded(row[2*j+1]));
                    d=_mm256_permute4x64_epi64(d,0xd8);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(t.data()+off),_mm256_add_epi16(d,base));
                };
                save(u,dst.side[0]);
                save(v,dst.side[1]);
            }
        }
#else
        for(int i=0;i<width;++i)
            for(int j=0;j<2*R;++j)h[j]=std::fma(x[i],a[2*R*i+j],h[j]);
        for(int side=0;side<2;++side)for(int j=0;j<Q;++j){
            float value=0.f;
            for(int i=0;i<R;++i)value=std::fma(h[R*side+i],b[Q*i+j],value);
            const int delta=int(std::nearbyint(std::clamp(100.f*value,-72.f,72.f)));
            dst.side[side][j]=I16(crown15::learned[j]+delta);
        }
#endif
    }
};
}
