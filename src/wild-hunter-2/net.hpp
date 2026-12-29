#pragma once
#include "route.hpp"
#include "prism.hpp"
#include "depth13.hpp"
#include "refresh.hpp"
#include <fstream>
#include <memory>
#include <filesystem>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace cm {
namespace nn {
constexpr int MAX_FRAME=1024,MAX_CHANNEL=3*MAX_FRAME,MAX_HEAD=64;
constexpr int Q=1024, W=4096, SCALE=256;
constexpr U32 GUARD=4096; // includes the learned ordering coefficients
constexpr U32 LIMIT=7000000, ORDERING=1178;
struct Snapshot {alignas(64) I16 v[2][352];};
struct Pair {
    int now,other; // each side in its own perspective on the same board
    int tempo() const {return (now+other)/2;}
    int potential() const {return (now-other)/2;}
};
struct Arch {
    U32 buckets,frame,mode,ledger,cross,latent,mix,params,crc;
    constexpr int channels() const {return frame+(1+cross)*ledger;}
    constexpr size_t expected() const {
        return size_t(features::frame_rows(buckets))*frame+size_t(features::ledger_rows(mode))*ledger+
            16*(channels()+1)*latent+(2*(latent-2)+1)*mix+mix+1;
    }
    void validate() const {
        if(buckets!=features::summit_buckets||frame!=352||mode!=3||ledger!=128||cross!=1||latent!=16||mix!=16||
           params>LIMIT-GUARD||params!=expected())throw std::runtime_error("invalid network shape or parameter cap");
    }
};
static_assert(sizeof(Arch)==36);
static_assert(Arch{features::summit_buckets,352,3,128,1,16,16,0,0}.expected()+ORDERING==6944987);
static_assert(ORDERING<GUARD && 6944987<LIMIT);
inline U32 crc32(const U8* p,size_t bytes){
    static constexpr auto table=[](){
        std::array<U32,256> a{};
        for(U32 i=0;i<256;++i){U32 v=i;for(int j=0;j<8;++j)v=(v>>1)^((v&1)?0xedb88320u:0);a[i]=v;}
        return a;
    }();
    U32 v=~0u;
    for(size_t i=0;i<bytes;i++)v=(v>>8)^table[(v^p[i])&255];
    return ~v;
}
inline void sum(I16* __restrict__ out,const I16* __restrict__ table,int w,const I16* list){
    // Accumulate a vertical strip while its entire state is in registers.
    int n=list[0];
    const I16* addr[160];
    for(int k=0;k<n;++k)addr[k]=table+w*list[1+k];
    for(int j=0;j<w;j+=64){
        int len=std::min(w-j,64);
#if defined(__AVX2__)
        if(len==64){
            __m256i a=_mm256_setzero_si256(),b=a,c=a,d=a;
            for(int k=0;k<n;k++){
                const auto* t=(const __m256i*)(addr[k]+j);
                a=_mm256_add_epi16(a,_mm256_loadu_si256(t));
                b=_mm256_add_epi16(b,_mm256_loadu_si256(t+1));
                c=_mm256_add_epi16(c,_mm256_loadu_si256(t+2));
                d=_mm256_add_epi16(d,_mm256_loadu_si256(t+3));
            }
            auto* p=(__m256i*)(out+j);
            _mm256_storeu_si256(p,a);_mm256_storeu_si256(p+1,b);
            _mm256_storeu_si256(p+2,c);_mm256_storeu_si256(p+3,d);
            continue;
        }
#endif
        std::fill_n(out+j,len,0);
        for(int k=0;k<n;k++)for(int x=0;x<len;x++)out[j+x]+=addr[k][j+x];
    }
}
#if defined(__AVX2__)
// Frame rows span two strips of 11 registers. Ledger rows fit in 8.
template<int Width> inline void sum_rows(I16* out,const I16* table,const I16* list){
    static_assert(Width==128||Width==352);
    constexpr int lanes=Width==128?8:11;
    for(int col=0;col<Width;col+=lanes*16){
        __m256i sums[lanes]{};
        for(int k=1;k<=list[0];++k){
            const auto* row=(const __m256i*)(table+Width*list[k]+col);
            for(int i=0;i<lanes;++i)sums[i]=_mm256_add_epi16(sums[i],_mm256_load_si256(row+i));
        }
        auto* dst=(__m256i*)(out+col);
        for(int i=0;i<lanes;++i)_mm256_store_si256(dst+i,sums[i]);
    }
}
#else
template<int Width> inline void sum_rows(I16* out,const I16* table,const I16* list){
    sum(out,table,Width,list);
}
#endif
inline void act(I16* __restrict__ out,const I16* a,const I16* b,int d){
#if defined(__AVX2__)
    auto zero=_mm256_setzero_si256(),hi=_mm256_set1_epi16(Q);
    for(int j=0;j<d;j+=16){
        __m256i x=_mm256_min_epi16(hi,_mm256_max_epi16(zero,_mm256_loadu_si256((const __m256i*)(a+j))));
        __m256i y=_mm256_min_epi16(hi,_mm256_max_epi16(zero,_mm256_loadu_si256((const __m256i*)(b+j))));
        _mm256_storeu_si256((__m256i*)(out+j),_mm256_mulhrs_epi16(_mm256_slli_epi16(x,2),_mm256_slli_epi16(y,3)));
    }
#else
    for(int j=0;j<d;j++)out[j]=I16((std::clamp(int(a[j]),0,Q)*std::clamp(int(b[j]),0,Q)+Q/2)/Q);
#endif
}
inline int dot(const I16* __restrict__ a,const I16* __restrict__ b,int d){
#if defined(__AVX2__)
    __m256i s0=_mm256_setzero_si256(),s1=s0;
    for(int j=0;j<d;j+=32){
        const auto* x=(const __m256i*)(a+j);const auto* y=(const __m256i*)(b+j);
        s0=_mm256_add_epi32(s0,_mm256_madd_epi16(_mm256_loadu_si256(x),_mm256_loadu_si256(y)));
        s1=_mm256_add_epi32(s1,_mm256_madd_epi16(_mm256_loadu_si256(x+1),_mm256_loadu_si256(y+1)));
    }
    s0=_mm256_add_epi32(s0,s1);
    auto h=_mm_add_epi32(_mm256_castsi256_si128(s0),_mm256_extracti128_si256(s0,1));
    h=_mm_add_epi32(h,_mm_srli_si128(h,8));
    h=_mm_add_epi32(h,_mm_srli_si128(h,4));
    return _mm_cvtsi128_si32(h);
#else
    int z=0;
    for(int j=0;j<d;j++)z+=int(a[j])*b[j];
    return z;
#endif
}
#if defined(__AVX2__)
// Reduce four rows in parallel. Each 128-bit half holds four partial sums.
inline __m128i reduce4(__m256i a,__m256i b,__m256i c,__m256i d){
    const auto ab=_mm256_hadd_epi32(a,b),cd=_mm256_hadd_epi32(c,d);
    const auto v=_mm256_hadd_epi32(ab,cd);
    return _mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
}
// One load per weight vector for both perspectives, one load per
// activation vector for four outputs. The loader bounds all partial sums.
#if defined(__AVX2__) && defined(__FMA__) && defined(__GNUC__) && defined(__x86_64__)
inline __attribute__((noinline)) __m256i project4(const I16* w,const I16* x,const I16* y,int n){
#else
inline void project4(const I16* w,const I16* x,const I16* y,int n,
                     int* white,int* black){
#endif
    auto a0=_mm256_setzero_si256(),a1=a0,a2=a0,a3=a0;
    auto b0=a0,b1=a0,b2=a0,b3=a0;
    for(int i=0;i<n;i+=16){
        const auto u=_mm256_load_si256((const __m256i*)(x+i));
        const auto v=_mm256_load_si256((const __m256i*)(y+i));
        auto step=[&](__m256i& a,__m256i& b,const I16* row){
            const auto m=_mm256_load_si256((const __m256i*)(row+4*i));
            a=_mm256_add_epi32(a,_mm256_madd_epi16(m,u));
            b=_mm256_add_epi32(b,_mm256_madd_epi16(m,v));
        };
        step(a0,b0,w);step(a1,b1,w+16);step(a2,b2,w+32);step(a3,b3,w+48);
#if defined(__GNUC__) && defined(__x86_64__)
        // Keep all eight sums in registers across the loop back edge.
        // GCC otherwise spills one accumulator per block on Zen 3.
        __asm__("" : "+x"(a0), "+x"(b0), "+x"(a1), "+x"(b1),
                     "+x"(a2), "+x"(b2), "+x"(a3), "+x"(b3));
#endif
    }
#if defined(__AVX2__) && defined(__FMA__) && defined(__GNUC__) && defined(__x86_64__)
    const auto a=reduce4(a0,a1,a2,a3),b=reduce4(b0,b1,b2,b3);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(a),b,1);
#else
    _mm_storeu_si128((__m128i*)white,reduce4(a0,a1,a2,a3));
    _mm_storeu_si128((__m128i*)black,reduce4(b0,b1,b2,b3));
#endif
}
#endif
inline float square(float x){x=std::clamp(x,0.f,1.f);return x*x;}
// The validated rows are multiples of 64 bytes.
template<class T> struct AlignedAllocator {
    using value_type=T;
    T* allocate(size_t n) {
        if(n>size_t(-1)/sizeof(T))throw std::bad_array_new_length();
        return static_cast<T*>(::operator new(n*sizeof(T),std::align_val_t(64)));
    }
    void deallocate(T* p,size_t) noexcept {::operator delete(p,std::align_val_t(64));}
    bool operator==(const AlignedAllocator&) const noexcept {return true;}
};
using AlignedRows=std::vector<I16,AlignedAllocator<I16>>;
#if defined(__AVX2__) && defined(__FMA__) && defined(__GNUC__) && defined(__x86_64__)
// For frame lanes 0..127 pair each square with its cross product. Both
// vanish on a clipped zero frame lane. Unpack operates within 128-bit halves.
inline constexpr int tile_column(int c){
    if(c>=256)return c-128;
    return (c/32)*16+((c/16)&1)*4+((c/8)&1)*8+(c%8)/2+(c&1)*480;
}
static_assert([]{
    bool used[608]{};
    for(int c=0;c<608;++c){
        const int i=tile_column(c);
        if(i<0||i>=608||used[i])return false;
        used[i]=true;
    }
    return true;
}());
// A 32-byte tile contains four weights for each of four outputs.
inline __attribute__((noinline)) void project16(const I16* weights,const int* offsets,
        const I16 (&input)[2][608],__m256i (&sums)[4]){
    // packs_epi32 is lane local. Its two inputs are groups 0..3 and 4..7.
    static constexpr auto active=[]{
        std::array<std::array<U8,8>,256> out{};
        constexpr U8 group[8]={0,1,4,5,2,3,6,7};
        for(unsigned m=0;m<256;++m){
            int n=0;
            for(int j=0;j<8;++j)if(m&(1u<<j))out[m][n++]=group[j];
        }
        return out;
    }();
    U8 indices[120];
    int count=0;
    auto both=[&](int i){
        return _mm256_or_si256(_mm256_load_si256((const __m256i*)(input[0]+i)),
                               _mm256_load_si256((const __m256i*)(input[1]+i)));
    };
#pragma GCC unroll 5
    for(int k=0;k<120;k+=8){
        // Every activation is in 0..1024. Packing each pair to 0..32767
        // preserves zero and leaves the sign bit of the combined group clear.
        const auto groups=_mm256_packs_epi32(both(4*k),both(4*k+16));
        const auto nz=_mm256_cmpgt_epi32(groups,_mm256_setzero_si256());
        const unsigned mask=_mm256_movemask_ps(_mm256_castsi256_ps(nz));
        const auto ids=_mm_loadl_epi64((const __m128i_u*)active[mask].data());
        _mm_storel_epi64((__m128i_u*)(indices+count),_mm_add_epi8(ids,_mm_set1_epi8(k)));
        count+=std::popcount(mask);
    }
    const __m256i* w[4];
    for(int j=0;j<4;++j)w[j]=(const __m256i*)(weights+offsets[j]*608);
    __m256i x[4]{},y[4]{};
    auto step=[&](int k){
        const auto a=_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i_u*)(input[0]+4*k)));
        const auto b=_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i_u*)(input[1]+4*k)));
#pragma GCC unroll 4
        for(int j=0;j<4;++j){
            const auto v=_mm256_load_si256(w[j]+k);
            x[j]=_mm256_add_epi32(x[j],_mm256_madd_epi16(a,v));
            y[j]=_mm256_add_epi32(y[j],_mm256_madd_epi16(b,v));
        }
        __asm__("" : "+x"(x[0]), "+x"(y[0]), "+x"(x[1]), "+x"(y[1]),
                     "+x"(x[2]), "+x"(y[2]), "+x"(x[3]), "+x"(y[3]));
    };
#pragma GCC unroll 2
    for(int i=0;i<count;++i)step(indices[i]);
    // The last 128 inputs are contact squares, kept dense.
#pragma GCC unroll 2
    for(int k=120;k<152;++k)step(k);
    for(int j=0;j<4;++j)
        sums[j]=_mm256_permute4x64_epi64(_mm256_hadd_epi32(x[j],y[j]),0xd8);
}
#endif
struct Net {
    Arch s{};
    prism::Guide guide;
    depth13::Weights quiet13;
    AlignedRows frame,ledger,project;
    std::vector<float> p_bias,merge,m_bias,out;
    float bias=0;
    std::string source;
    bool ready() const {return s.params>0;}
    static Net read(const std::filesystem::path& path) {
        Net m;
        std::ifstream in(path,std::ios::binary);
        if(!in)throw std::runtime_error("cannot open model "+path.string());
        char tag[8];
        if(!in.read(tag,8)||std::memcmp(tag,"CMSUM01",8)!=0||!in.read((char*)&m.s,sizeof(m.s)))
            throw std::runtime_error("invalid CMSUM01 header");
        auto& a=m.s;a.validate();
        std::vector<float> raw(a.params);
        size_t bytes=a.params*4;
        if(!in.read((char*)raw.data(),bytes)||crc32((const U8*)raw.data(),bytes)!=a.crc)
            throw std::runtime_error("model length or checksum failure");
        for(float v:raw)if(!std::isfinite(v)||std::abs(v)>64.f)throw std::runtime_error("bad weight");
        size_t i=0;
        auto quant=[&](auto& vec,size_t n,float scale){
            vec.resize(n);
            for(auto& q:vec){
                long u=std::lround(raw[i++]*scale);
                if(u<-32767||u>32767)throw std::runtime_error("quantization range exceeded");
                q=I16(u);
            }
        };
        auto floats=[&](auto& vec,size_t n){vec.assign(raw.begin()+i,raw.begin()+i+n);i+=n;};
        quant(m.frame,features::frame_rows(a.buckets)*a.frame,Q);
        quant(m.ledger,features::ledger_rows(a.mode)*a.ledger,Q);
        // Depth 21. For each viewpoint exactly one SIEGE row lies in
        // the first 48. Share the common no-check contribution across
        // quiet positions. Nonzero options supply only the difference.
        // Perform the change after quantization, modulo 2^16, matching
        // the AVX2 accumulator before clipping. No additional weights.
        static_assert(features::CHECKS==features::SIEGE+96 &&
                      features::TOTAL==features::CHECKS+32);
        for(int i=0;i<128;++i){
            auto row=[&](int j)->I16& {return m.ledger[128*j+i];};
            const int a0=row(features::CHECKS), b0=row(features::CHECKS+16);
            const int base=row(0)+a0+b0;
            for(int j=features::SIEGE;j<features::SIEGE+48;++j)
                row(j)=I16(row(j)+base);
            for(int j=1;j<16;++j){
                row(features::CHECKS+j)=I16(row(features::CHECKS+j)-a0);
                row(features::CHECKS+16+j)=I16(row(features::CHECKS+16+j)-b0);
            }
        }
        quant(m.project,16*a.latent*a.channels(),W);
        for(U32 h=0;h<16*a.latent;h++){
            long long z=0;for(int j=0;j<a.channels();j++)z+=std::abs(m.project[h*a.channels()+j]);
            if(z*Q>=2147483647)throw std::runtime_error("wide projection exceeds fixed-point range");
        }
#if defined(__AVX2__) && defined(__FMA__) && defined(__GNUC__) && defined(__x86_64__)
        AlignedRows tiles(m.project.size());
        for(int h=0;h<256;h+=4)
            for(int c=0;c<608;++c)
                for(int r=0;r<4;++r)
                    tiles[h*608+16*(c/4)+4*r+c%4]=m.project[(h+r)*608+tile_column(c)];
        m.project.swap(tiles);
#elif defined(__AVX2__)
        // Interleave four output rows after the original safety checks.
        AlignedRows tiles(m.project.size());
        for(int h=0;h<256;h+=4)
            for(int col=0;col<608;col+=16)
                for(int r=0;r<4;++r)
                    std::copy_n(m.project.data()+(h+r)*608+col,16,tiles.data()+h*608+4*col+r*16);
        m.project.swap(tiles);
#endif
        floats(m.p_bias,16*a.latent);
        floats(m.merge,a.mix*2*(a.latent-2));
#if defined(__AVX2__) && defined(__FMA__)
        // Transpose the 16 x (2 x 14) matrix for lane-wise readout.
        std::vector<float> columns(m.merge.size());
        for(int h=0;h<14;++h)
            for(int c=0;c<2;++c)
                for(int j=0;j<16;++j)columns[h*32+c*16+j]=m.merge[j*28+c*14+h];
        m.merge.swap(columns);
#endif
        floats(m.m_bias,a.mix);floats(m.out,a.mix);m.bias=raw[i++];
        if(i!=a.params)throw std::runtime_error("payload length mismatch");
        m.guide.read(in,true);
        m.quiet13.read(in,m.guide.shape.d);
        if(m.s.params+ORDERING+m.guide.shape.count+m.quiet13.count()>prism::cap)throw std::runtime_error("combined cap exceeded");
        m.source=path.string();
        return m;
    }
    void reset(const Board& b,Snapshot& snap,int c) const {
        I16 list[features::frame_stride];
        features::routed(b,c,features::expert(b)).list(b,s.buckets,list);
        sum_rows<352>(snap.v[c],frame.data(),list);
    }
    void reset(const Board& b,Snapshot& snap) const {reset(b,snap,0);reset(b,snap,1);}
    void update(const Board& before,const Board& after,const Changes& e,const Snapshot& src,Snapshot& dst,FrameRefresh* cache=nullptr) const {
        constexpr int w=352;
        const int route=features::expert(after);
        auto rebuild=[&](int c){
            if(cache && w==FrameRefresh::width && s.buckets==FrameRefresh::buckets)
                cache->rebuild(after,features::routed(after,c,route),frame.data(),dst.v[c]);
            else reset(after,dst,c);
        };
#ifdef RISE04_TRACE
        ++trace.updates;
        trace.nulls+=!e.sub[0].pc;
#endif
        // Captures and promotions can change the split within phase two,
        // even with both kings stationary. Both viewpoints then need a refresh.
        if(route!=features::expert(before) ||
           features::summit_split(before,route)!=features::summit_split(after,route)){
#ifdef RISE04_TRACE
            ++trace.switches;
#endif
            rebuild(0);rebuild(1);return;
        }
        for(int c=0;c<2;++c){
            const auto f=features::routed(after,c,route);
            if(type(e.sub[0].pc)==KING){
                const auto g=features::routed(before,c,route);
                if(g.flip!=f.flip||g.offset!=f.offset){
#ifdef RISE04_TRACE
                    ++trace.kings;
#endif
                    rebuild(c);continue;
                }
            }
            const auto* from=src.v[c];auto* to=dst.v[c];
            if(!e.sub[0].pc){std::copy_n(from,w,to);continue;}
#ifdef RISE04_TRACE
            trace.delta+=e.count()+std::popcount(unsigned(before.castle^after.castle));
#endif
            auto row=[&](Changes::Atom a){return &frame[f.psq(a.pc,a.sq)*w];};
            const auto *a=row(e.add[0]),*r=row(e.sub[0]);
            if(!e.sub[1].pc){
                for(int j=0;j<w;j++)to[j]=I16(from[j]+a[j]-r[j]);
            }else if(!e.add[1].pc){
                const auto* t=row(e.sub[1]);
                for(int j=0;j<w;j++)to[j]=I16(from[j]+a[j]-r[j]-t[j]);
            }else{
                const auto *t=row(e.sub[1]),*u=row(e.add[1]);
                for(int j=0;j<w;j++)to[j]=I16(from[j]+a[j]-r[j]-t[j]+u[j]);
            }
            for(U64 lost=before.castle^after.castle;lost;){
                const auto* t=&frame[f.right(pop(lost),s.buckets)*w];
                for(int j=0;j<w;j++)to[j]-=t[j];
            }
        }
    }
    void projected(const Board& board,const Snapshot& snap,I16* moverFirst) const {
        constexpr int h=352,d=128,n=608,l=14;
        I16 list[2][160];
        features::Ledger contacts{list[0],list[1]};
        contacts.build<3>(board);
        const int code=contacts.context(board,features::expert(board));
        int offset[4];
        for(int j=0;j<4;j++){
            offset[j]=64*j+4*((code>>(2*j))&15);
            __builtin_prefetch(project.data()+offset[j]*n,0,3);
        }
        alignas(64) I16 inputs[2][n];
#if !defined(__AVX2__)
        I16 tmp[d];
#endif
#if !(defined(__AVX2__) && defined(__FMA__) && defined(__GNUC__) && defined(__x86_64__))
        alignas(64) int sums[2][16];
#endif
        alignas(64) float hidden[2][16],skip[2][2];
#if defined(__AVX2__)
        // Keep the 128-dimensional contact sum live while forming all three products.
        const auto z=_mm256_setzero_si256();
        const auto hi=_mm256_set1_epi16(Q);
        auto bounded=[&](const I16* src){
            return _mm256_min_epi16(hi,_mm256_max_epi16(z,
                    _mm256_load_si256((const __m256i*)src)));
        };
        auto store=[](I16* dst,__m256i a,__m256i b){
            _mm256_store_si256((__m256i*)dst,_mm256_mulhrs_epi16(a,b));
        };
        for(int c=0;c<2;++c){
            const auto* frameIn=snap.v[c];
            auto* x=inputs[c];
            __m256i contactSums[8]{};
            for(int k=1;k<=list[c][0];++k){
                // Spark 21. Fetch the next two halves of one 256-byte ledger row.
                if(k+4<=list[c][0]){
                    const auto *pf=ledger.data()+size_t(d)*list[c][k+4];
                    __builtin_prefetch(pf,0,3);
                    __builtin_prefetch(pf+64,0,3);
                }
                const auto* row=(const __m256i*)(ledger.data()+size_t(d)*list[c][k]);
#pragma GCC unroll 8
                for(int i=0;i<8;++i)
                    contactSums[i]=_mm256_add_epi16(contactSums[i],_mm256_load_si256(row+i));
#if defined(__GNUC__) && defined(__x86_64__)
                __asm__("" : "+x"(contactSums[0]), "+x"(contactSums[1]), "+x"(contactSums[2]), "+x"(contactSums[3]),
                             "+x"(contactSums[4]), "+x"(contactSums[5]), "+x"(contactSums[6]), "+x"(contactSums[7]));
#endif
            }
#pragma GCC unroll 8
            for(int i=0;i<8;i++){
                int j=16*i;
                auto a=bounded(frameIn+j);
                auto b=_mm256_min_epi16(hi,_mm256_max_epi16(z,contactSums[i]));
                auto a2=_mm256_slli_epi16(a,2),b2=_mm256_slli_epi16(b,2);
                auto a3=_mm256_add_epi16(a2,a2);
#if defined(__FMA__) && defined(__GNUC__) && defined(__x86_64__)
                const auto f=_mm256_mulhrs_epi16(a2,a3),t=_mm256_mulhrs_epi16(b2,a3);
                _mm256_store_si256((__m256i*)(x+2*j),_mm256_unpacklo_epi16(f,t));
                _mm256_store_si256((__m256i*)(x+2*j+16),_mm256_unpackhi_epi16(f,t));
                store(x+h+d+j,b2,_mm256_add_epi16(b2,b2));
#else
                store(x+j,a2,a3);
                store(x+h+j,b2,_mm256_add_epi16(b2,b2));
                store(x+h+d+j,b2,a3);
#endif
            }
#if defined(__FMA__) && defined(__GNUC__) && defined(__x86_64__)
            x+=d;
#endif
            for(int j=d;j<h;j+=16){
                auto a=_mm256_slli_epi16(bounded(frameIn+j),2);
                store(x+j,a,_mm256_add_epi16(a,a));
            }
        }
#else
        for(int c=0;c<2;c++){
            auto* x=inputs[c];
            act(x,snap.v[c],snap.v[c],h);
            if(d){
                sum_rows<128>(tmp,ledger.data(),list[c]);
                act(x+h,tmp,tmp,d);
                act(x+h+d,tmp,snap.v[c],d);
            }
        }
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__GNUC__) && defined(__x86_64__)
        // Return each tile in white and black halves. This avoids reading
        // a 32-byte value assembled from two separate 16-byte stores.
        alignas(32) __m256i sums8x[4];
        project16(project.data(),offset,inputs,sums8x);
#pragma GCC unroll 4
        for(int j=0;j<16;j+=4){
            const auto o=offset[j/4];
            const auto sums8=sums8x[j/4];
            const auto b=_mm256_broadcast_ps((const __m128*)(p_bias.data()+o));
            const auto a=_mm256_fmadd_ps(_mm256_cvtepi32_ps(sums8),_mm256_set1_ps(1.f/(W*Q)),b);
            if(!j){
                _mm_storel_epi64((__m128i_u*)skip[0],_mm_castps_si128(_mm256_castps256_ps128(a)));
                _mm_storel_epi64((__m128i_u*)skip[1],_mm_castps_si128(_mm256_extractf128_ps(a,1)));
            }
            const auto r=_mm256_max_ps(_mm256_setzero_ps(),_mm256_min_ps(_mm256_set1_ps(1.f),a));
            const auto sq=_mm256_mul_ps(r,r);
            _mm_store_ps(hidden[0]+j,_mm256_castps256_ps128(sq));
            _mm_store_ps(hidden[1]+j,_mm256_extractf128_ps(sq,1));
        }
#else
        int first=0;
#if defined(__AVX2__)
        for(;first+4<=l+2;first+=4)
            project4(project.data()+offset[first/4]*n,inputs[0],inputs[1],n,
                     sums[0]+first,sums[1]+first);
#endif
#if defined(__AVX2__) && defined(__FMA__)
        // Keep all 16 projection outputs contiguous. The first pair bypasses clipping.
        for(int j=0;j<16;j+=8){
            const auto v0=_mm_loadu_ps(p_bias.data()+offset[j/4]);
            const auto v1=_mm_loadu_ps(p_bias.data()+offset[j/4+1]);
            const auto bias8=_mm256_insertf128_ps(_mm256_castps128_ps256(v0),v1,1);
            for(int c=0;c<2;++c){
                auto s8=_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i*)(sums[c]+j)));
                auto a=_mm256_fmadd_ps(s8,_mm256_set1_ps(1.f/(W*Q)),bias8);
                if(!j)_mm_storel_epi64((__m128i_u*)skip[c],_mm_castps_si128(_mm256_castps256_ps128(a)));
                a=_mm256_max_ps(_mm256_setzero_ps(),_mm256_min_ps(_mm256_set1_ps(1.f),a));
                _mm256_store_ps(hidden[c]+j,_mm256_mul_ps(a,a));
            }
        }
#else
        for(int c=0;c<2;c++){
            for(int k=first;k<l+2;k++)sums[c][k]=dot(inputs[c],project.data()+(offset[k/4]+k%4)*n,n);
            for(int k=0;k<l+2;k++){
                float value=p_bias[offset[k/4]+k%4]+float(sums[c][k])*(1.f/(W*Q));
                if(k<2)skip[c][k]=value;
                else hidden[c][k-2]=square(value);
            }
        }
#endif
#endif
        // The child's side to move is the second perspective. Keep the two
        // skip logits linear, then the 14 post-square activations per side.
        for(int p=0;p<2;++p) {
            const int c=board.stm^1^p;
            I16* dst=moverFirst+p*16;
#if defined(__AVX2__) && defined(__FMA__)
            // raw_pair stores clipped placeholders for the first two lanes
            // here. Restore the original skip outputs before quantization.
            _mm_storel_epi64((__m128i_u*)hidden[c],_mm_loadl_epi64((const __m128i_u*)skip[c]));
            const auto scale=_mm256_set1_ps(512.f);
            auto a=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(hidden[c]),scale));
            auto b=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(hidden[c]+8),scale));
            // Only the two bypass channels can exceed the signed representation.
            const auto shifted=_mm256_add_epi32(a,_mm256_set1_epi32(32768));
            if(!_mm256_testz_si256(shifted,_mm256_set1_epi32(-65536))) [[unlikely]]
                throw std::overflow_error("Hunter latent exceeds signed Q9");
            auto values=_mm256_permute4x64_epi64(_mm256_packs_epi32(a,b),0xd8);
            _mm256_storeu_si256((__m256i_u*)dst,values);
#else
            for(int k=0;k<16;++k) {
                float a=k<2?skip[c][k]:hidden[c][k-2];
                const long value=std::lrint(a*512.f);
                if(value < -32768 || value > 32767)
                    throw std::overflow_error("Hunter latent exceeds signed Q9");
                dst[k]=I16(value);
            }
#endif
        }

    }
    void raw_pair(const Board& board,const Snapshot& snap,float& wtm,float& btm) const {
        constexpr int h=352,d=128,n=608,l=14;
        I16 list[2][160];
        features::Ledger contacts{list[0],list[1]};
        contacts.build<3>(board);
        const int code=contacts.context(board,features::expert(board));
        int offset[4];
        for(int j=0;j<4;j++){
            offset[j]=64*j+4*((code>>(2*j))&15);
            __builtin_prefetch(project.data()+offset[j]*n,0,3);
        }
        alignas(64) I16 inputs[2][n];
#if !defined(__AVX2__)
        I16 tmp[d];
#endif
#if !(defined(__AVX2__) && defined(__FMA__) && defined(__GNUC__) && defined(__x86_64__))
        alignas(64) int sums[2][16];
#endif
        alignas(64) float hidden[2][16],skip[2][2];
#if defined(__AVX2__)
        // Keep the 128-dimensional contact sum live while forming all three products.
        const auto z=_mm256_setzero_si256();
        const auto hi=_mm256_set1_epi16(Q);
        auto bounded=[&](const I16* src){
            return _mm256_min_epi16(hi,_mm256_max_epi16(z,
                    _mm256_load_si256((const __m256i*)src)));
        };
        auto store=[](I16* dst,__m256i a,__m256i b){
            _mm256_store_si256((__m256i*)dst,_mm256_mulhrs_epi16(a,b));
        };
        for(int c=0;c<2;++c){
            const auto* frameIn=snap.v[c];
            auto* x=inputs[c];
            __m256i contactSums[8]{};
            for(int k=1;k<=list[c][0];++k){
                // Spark 21. Fetch the next two halves of one 256-byte ledger row.
                if(k+4<=list[c][0]){
                    const auto *pf=ledger.data()+size_t(d)*list[c][k+4];
                    __builtin_prefetch(pf,0,3);
                    __builtin_prefetch(pf+64,0,3);
                }
                const auto* row=(const __m256i*)(ledger.data()+size_t(d)*list[c][k]);
#pragma GCC unroll 8
                for(int i=0;i<8;++i)
                    contactSums[i]=_mm256_add_epi16(contactSums[i],_mm256_load_si256(row+i));
#if defined(__GNUC__) && defined(__x86_64__)
                __asm__("" : "+x"(contactSums[0]), "+x"(contactSums[1]), "+x"(contactSums[2]), "+x"(contactSums[3]),
                             "+x"(contactSums[4]), "+x"(contactSums[5]), "+x"(contactSums[6]), "+x"(contactSums[7]));
#endif
            }
#pragma GCC unroll 8
            for(int i=0;i<8;i++){
                int j=16*i;
                auto a=bounded(frameIn+j);
                auto b=_mm256_min_epi16(hi,_mm256_max_epi16(z,contactSums[i]));
                auto a2=_mm256_slli_epi16(a,2),b2=_mm256_slli_epi16(b,2);
                auto a3=_mm256_add_epi16(a2,a2);
#if defined(__FMA__) && defined(__GNUC__) && defined(__x86_64__)
                const auto f=_mm256_mulhrs_epi16(a2,a3),t=_mm256_mulhrs_epi16(b2,a3);
                _mm256_store_si256((__m256i*)(x+2*j),_mm256_unpacklo_epi16(f,t));
                _mm256_store_si256((__m256i*)(x+2*j+16),_mm256_unpackhi_epi16(f,t));
                store(x+h+d+j,b2,_mm256_add_epi16(b2,b2));
#else
                store(x+j,a2,a3);
                store(x+h+j,b2,_mm256_add_epi16(b2,b2));
                store(x+h+d+j,b2,a3);
#endif
            }
#if defined(__FMA__) && defined(__GNUC__) && defined(__x86_64__)
            x+=d;
#endif
            for(int j=d;j<h;j+=16){
                auto a=_mm256_slli_epi16(bounded(frameIn+j),2);
                store(x+j,a,_mm256_add_epi16(a,a));
            }
        }
#else
        for(int c=0;c<2;c++){
            auto* x=inputs[c];
            act(x,snap.v[c],snap.v[c],h);
            if(d){
                sum_rows<128>(tmp,ledger.data(),list[c]);
                act(x+h,tmp,tmp,d);
                act(x+h+d,tmp,snap.v[c],d);
            }
        }
#endif
#if defined(__AVX2__) && defined(__FMA__) && defined(__GNUC__) && defined(__x86_64__)
        // Return each tile in white and black halves. This avoids reading
        // a 32-byte value assembled from two separate 16-byte stores.
        alignas(32) __m256i sums8x[4];
        project16(project.data(),offset,inputs,sums8x);
#pragma GCC unroll 4
        for(int j=0;j<16;j+=4){
            const auto o=offset[j/4];
            const auto sums8=sums8x[j/4];
            const auto b=_mm256_broadcast_ps((const __m128*)(p_bias.data()+o));
            const auto a=_mm256_fmadd_ps(_mm256_cvtepi32_ps(sums8),_mm256_set1_ps(1.f/(W*Q)),b);
            if(!j){
                _mm_storel_epi64((__m128i_u*)skip[0],_mm_castps_si128(_mm256_castps256_ps128(a)));
                _mm_storel_epi64((__m128i_u*)skip[1],_mm_castps_si128(_mm256_extractf128_ps(a,1)));
            }
            const auto r=_mm256_max_ps(_mm256_setzero_ps(),_mm256_min_ps(_mm256_set1_ps(1.f),a));
            const auto sq=_mm256_mul_ps(r,r);
            _mm_store_ps(hidden[0]+j,_mm256_castps256_ps128(sq));
            _mm_store_ps(hidden[1]+j,_mm256_extractf128_ps(sq,1));
        }
#else
        int first=0;
#if defined(__AVX2__)
        for(;first+4<=l+2;first+=4)
            project4(project.data()+offset[first/4]*n,inputs[0],inputs[1],n,
                     sums[0]+first,sums[1]+first);
#endif
#if defined(__AVX2__) && defined(__FMA__)
        // Keep all 16 projection outputs contiguous. The first pair bypasses clipping.
        for(int j=0;j<16;j+=8){
            const auto v0=_mm_loadu_ps(p_bias.data()+offset[j/4]);
            const auto v1=_mm_loadu_ps(p_bias.data()+offset[j/4+1]);
            const auto bias8=_mm256_insertf128_ps(_mm256_castps128_ps256(v0),v1,1);
            for(int c=0;c<2;++c){
                auto s8=_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i*)(sums[c]+j)));
                auto a=_mm256_fmadd_ps(s8,_mm256_set1_ps(1.f/(W*Q)),bias8);
                if(!j)_mm_storel_epi64((__m128i_u*)skip[c],_mm_castps_si128(_mm256_castps256_ps128(a)));
                a=_mm256_max_ps(_mm256_setzero_ps(),_mm256_min_ps(_mm256_set1_ps(1.f),a));
                _mm256_store_ps(hidden[c]+j,_mm256_mul_ps(a,a));
            }
        }
#else
        for(int c=0;c<2;c++){
            for(int k=first;k<l+2;k++)sums[c][k]=dot(inputs[c],project.data()+(offset[k/4]+k%4)*n,n);
            for(int k=0;k<l+2;k++){
                float value=p_bias[offset[k/4]+k%4]+float(sums[c][k])*(1.f/(W*Q));
                if(k<2)skip[c][k]=value;
                else hidden[c][k-2]=square(value);
            }
        }
#endif
#endif
        float extra[2]={bias,bias};
#if defined(__AVX2__) && defined(__FMA__)
        // Inputs are [our hidden channels, opposing hidden channels].
        // Vectorize over outputs. Keep the order of the 14 adds and the
        // fused first product used in the original GCC AVX2/FMA binary.
        alignas(32) float values[2][16];
        auto a0=_mm256_loadu_ps(m_bias.data()),b0=a0;
        auto a1=_mm256_loadu_ps(m_bias.data()+8),b1=a1;
#pragma GCC unroll 7
        for(int i=0;i<14;++i){
            const auto x=_mm256_set1_ps(hidden[0][i+2]);
            const auto y=_mm256_set1_ps(hidden[1][i+2]);
            const auto *r=merge.data()+i*32;
            const auto p0=_mm256_loadu_ps(r),q0=_mm256_loadu_ps(r+16);
            const auto p1=_mm256_loadu_ps(r+8),q1=_mm256_loadu_ps(r+24);
            a0=_mm256_add_ps(a0,_mm256_fmadd_ps(x,p0,_mm256_mul_ps(y,q0)));
            b0=_mm256_add_ps(b0,_mm256_fmadd_ps(y,p0,_mm256_mul_ps(x,q0)));
            a1=_mm256_add_ps(a1,_mm256_fmadd_ps(x,p1,_mm256_mul_ps(y,q1)));
            b1=_mm256_add_ps(b1,_mm256_fmadd_ps(y,p1,_mm256_mul_ps(x,q1)));
        }
        auto act8=[](__m256 val){
            val=_mm256_max_ps(_mm256_setzero_ps(),_mm256_min_ps(_mm256_set1_ps(1.f),val));
            return _mm256_mul_ps(val,val);
        };
        _mm256_store_ps(values[0],act8(a0));
        _mm256_store_ps(values[1],act8(b0));
        _mm256_store_ps(values[0]+8,act8(a1));
        _mm256_store_ps(values[1]+8,act8(b1));
        for(int j=0;j<16;++j){
            extra[0]=std::fma(out[j],values[0][j],extra[0]);
            extra[1]=std::fma(out[j],values[1][j],extra[1]);
        }
#else
        for(unsigned j=0;j<s.mix;j++){
            const float* p=merge.data()+j*2*l;
            float a=m_bias[j],b=a;
            for(int i=0;i<l;i++){
                a+=hidden[0][i]*p[i]+hidden[1][i]*p[i+l];
                b+=hidden[1][i]*p[i]+hidden[0][i]*p[i+l];
            }
            extra[0]+=out[j]*square(a);extra[1]+=out[j]*square(b);
        }
#endif
        float v=skip[0][0]-skip[1][0],u=skip[0][1]+skip[1][1];
        float m=float(features::mat(board));
        wtm=m+(v+u+extra[0])*SCALE;
        btm=-m+(-v+u+extra[1])*SCALE;
    }
    Pair eval(const Board& b,const Snapshot& snap) const {
        float a,z;raw_pair(b,snap,a,z);
        int w=std::clamp(int(std::lrint(a)),-15000,15000);
        int k=std::clamp(int(std::lrint(z)),-15000,15000);
        return b.stm?Pair{k,w}:Pair{w,k};
    }
    Pair eval(const Board& b) const {Snapshot a;reset(b,a);return eval(b,a);}
    size_t bytes() const {
        return (frame.size()+ledger.size()+project.size())*2+(p_bias.size()+merge.size()+m_bias.size()+out.size()+1+guide.memory.size()+quiet13.count())*4;
    }
};
}
}
