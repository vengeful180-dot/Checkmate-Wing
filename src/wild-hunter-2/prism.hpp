#pragma once
#include "tokens.hpp"
namespace cm::nn {inline U32 crc32(const U8*,size_t);}
#include <vector>
#include <fstream>
#include <string>
#include <filesystem>
#include <cstring>
#include <cmath>
#include <new>

namespace cm::prism {
struct Header {char magic[8];U32 d,l,h,n,f,y,count,crc;};
static_assert(sizeof(Header)==40);
constexpr int base=6944987,cap=8000000;
constexpr int count(int d,int l) {return (d+1)*1024+(145+F)*d+2+l*(8*d*d+11*d);}
static_assert(count(48,2)==98898 && count(64,3)==181378);
static_assert(base+count(128,4)<=cap);
// Contiguous cache lines for all output panels, including the first one.
// Depth 24. K64 only. Keep the original weight order and alignment.
#if defined(__AVX2__) && defined(__FMA__)
namespace depth24 {
template<int S,int T>
inline void transpose8(const float* x,float* y) {
    // Separate halves of four adjacent pairs of rows, then stitch columns.
    __m256 p[8],q[8];
#pragma GCC unroll 4
    for(int i=0;i<8;i+=2){
        const auto a=_mm256_load_ps(x+S*i);
        const auto b=_mm256_load_ps(x+S*(i+1));
        p[i]=_mm256_unpacklo_ps(a,b);
        p[i+1]=_mm256_unpackhi_ps(a,b);
    }
#pragma GCC unroll 2
    for(int i=0;i<8;i+=4){
        q[i+0]=_mm256_shuffle_ps(p[i+0],p[i+2],0x44);
        q[i+1]=_mm256_shuffle_ps(p[i+0],p[i+2],0xee);
        q[i+2]=_mm256_shuffle_ps(p[i+1],p[i+3],0x44);
        q[i+3]=_mm256_shuffle_ps(p[i+1],p[i+3],0xee);
    }
#pragma GCC unroll 4
    for(int j=0;j<4;++j){
        _mm256_store_ps(y+j*T,_mm256_permute2f128_ps(q[j],q[j+4],0x20));
        _mm256_store_ps(y+(j+4)*T,_mm256_permute2f128_ps(q[j],q[j+4],0x31));
    }
}

// One AVX2 lane per candidate keeps channel reduction order unchanged.
template<int Batches=1>
inline void norm8(const float* x,float* y,const float* w) {
    alignas(64) float t[64*8*Batches];
#pragma GCC unroll 2
    for(int u=0;u<Batches;++u)
        for(int i=0;i<64;i+=8)
            transpose8<64,8*Batches>(x+u*512+i,t+i*8*Batches+8*u);
    __m256 mean[Batches]{},variance[Batches]{};
    for(int j=0;j<64;++j){
#pragma GCC unroll 2
        for(int u=0;u<Batches;++u)
            mean[u]=_mm256_add_ps(mean[u],_mm256_load_ps(t+8*(j*Batches+u)));
    }
    const auto inv=_mm256_set1_ps(1.f/64);
#pragma GCC unroll 2
    for(int u=0;u<Batches;++u)mean[u]=_mm256_mul_ps(mean[u],inv);
    for(int j=0;j<64;++j){
#pragma GCC unroll 2
        for(int u=0;u<Batches;++u){
            const auto d=_mm256_sub_ps(_mm256_load_ps(t+8*(j*Batches+u)),mean[u]);
            auto square=_mm256_mul_ps(d,d);
#if defined(__GNUC__) && defined(__x86_64__)
            // Z2 with native GCC rounds each square before its ordered
            // reduction. Keep this out of an FMA even for two live sums.
            __asm__("" : "+x"(square));
#endif
            variance[u]=_mm256_add_ps(variance[u],square);
        }
    }
    alignas(64) float m[8*Batches],s[8*Batches];
#pragma GCC unroll 2
    for(int u=0;u<Batches;++u){
        const auto v=_mm256_fmadd_ps(variance[u],inv,_mm256_set1_ps(1.e-5f));
        const auto sc=_mm256_div_ps(_mm256_set1_ps(1.f),_mm256_sqrt_ps(v));
        _mm256_store_ps(m+8*u,mean[u]);
        _mm256_store_ps(s+8*u,sc);
    }
    for(int i=0;i<8*Batches;++i){
        auto mu=_mm256_broadcast_ss(m+i),a=_mm256_broadcast_ss(s+i);
#pragma GCC unroll 8
        for(int j=0;j<64;j+=8){
            auto u=_mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(x+i*64+j),mu),a);
            auto value=_mm256_fmadd_ps(u,_mm256_load_ps(w+j),_mm256_load_ps(w+j+64));
            _mm256_store_ps(y+i*64+j,value);
        }
    }
}

template<bool Sparse>
inline void features(const Token& t,const float* w,float* dest) {
    __m256 acc[8];
#pragma GCC unroll 8
    for(int j=0;j<8;++j){
        auto v=_mm256_load_ps(w+64*t.key[0]+8*j);
        v=_mm256_add_ps(v,_mm256_load_ps(w+64*(64+t.key[1])+8*j));
        v=_mm256_add_ps(v,_mm256_load_ps(w+64*(128+t.key[2])+8*j));
        v=_mm256_add_ps(v,_mm256_load_ps(w+64*(135+t.key[3])+8*j));
        acc[j]=_mm256_add_ps(v,_mm256_load_ps(w+64*(140+F)+8*j));
    }
    auto add=[&](int k){
        const auto a=_mm256_set1_ps(t.v[k]*(1.f/512));
#pragma GCC unroll 8
        for(int j=0;j<8;++j)
            acc[j]=_mm256_fmadd_ps(a,_mm256_load_ps(w+64*(140+k)+8*j),acc[j]);
    };
    if constexpr(Sparse&&F%16==0){
        // Use one bit from each nonzero i16. A skipped product is +/-0.
        for(int start=0;start<F;start+=16){
            const auto group=_mm256_loadu_si256((const __m256i_u*)(t.v+start));
            unsigned live=0x55555555u & ~unsigned(_mm256_movemask_epi8(
                _mm256_cmpeq_epi16(group,_mm256_setzero_si256())));
            while(live){
                add(start+int(std::countr_zero(live)/2));
                live&=live-1;
            }
        }
    }else{
        for(int k=0;k<F;++k)add(k);
    }
#pragma GCC unroll 8
    for(int j=0;j<8;++j)_mm256_store_ps(dest+8*j,acc[j]);
}



} // namespace depth24
#endif

namespace packed {
#if defined(__AVX2__) && defined(__FMA__)
template<class T> struct Aligned {
    using value_type=T;
    T* allocate(size_t n) {
        if(n>size_t(-1)/sizeof(T))throw std::bad_array_new_length();
        return static_cast<T*>(::operator new(n*sizeof(T),std::align_val_t(64)));
    }
    void deallocate(T* p,size_t) noexcept {::operator delete(p,std::align_val_t(64));}
    bool operator==(const Aligned&) const noexcept {return true;}
};
using Storage=std::vector<float,Aligned<float>>;

// After format, length, CRC and bounds checks. Permute [K,O] into
// [O/16,K,16]. One scratch matrix is discarded when the loader returns.
inline void pack(Storage& weights,const Header& p){
    const int d=p.d;
    std::vector<float> scratch(1024*d);
    size_t off=(140+F+1)*d;
    auto matrix=[&](int k,int o){
        if(off+k*o+o>weights.size())throw std::logic_error("transformer pack bounds");
        auto* w=weights.data()+off;
        for(int j=0;j<o;j+=16)
            for(int t=0;t<k;++t)
                std::copy_n(w+t*o+j,16,scratch.data()+j*k+t*16);
        std::copy_n(scratch.data(),k*o,w);
        off+=k*o+o; // Skip the original bias
    };
    for(unsigned layer=0;layer<p.l;++layer){
        off+=2*d; // Layer norm
        matrix(d,3*d);
        matrix(d,d);
        off+=2*d;
        matrix(d,2*d);
        matrix(2*d,d);
    }
    if(off+(2+p.y)*d+p.y+1024*(d+1)!=weights.size())throw std::logic_error("transformer pack length");
    // Depth 22. Reuse the validated linear packer for the branch head.
    // Move the two policy biases behind it for 64-byte panel alignment.
    off+=(2+p.y)*d+p.y;
    matrix(d,1024);
    auto begin=weights.end()-1024*(d+1);
    std::rotate(begin-2,begin,weights.end());
}

// K successive 64-byte reads. Keep 2*R independent accumulation chains.
// Each output gets the exact original bias and the same K FMAs in order.
template<int K,int O,int R,int XS=K,int WS=16>
inline void rows(const float* x,float* y,const float* w,const float* bias){
    __m256 a[R],b[R];
    const auto ba=_mm256_load_ps(bias),bb=_mm256_load_ps(bias+8);
#pragma GCC unroll 6
    for(int r=0;r<R;++r){a[r]=ba;b[r]=bb;}
    for(int t=0;t<K;++t){
        const auto lo=_mm256_load_ps(w+WS*t),hi=_mm256_load_ps(w+WS*t+8);
#pragma GCC unroll 6
        for(int r=0;r<R;++r){
            const auto v=_mm256_broadcast_ss(x+r*XS+t);
            a[r]=_mm256_fmadd_ps(lo,v,a[r]);
            b[r]=_mm256_fmadd_ps(hi,v,b[r]);
        }
    }
#pragma GCC unroll 6
    for(int r=0;r<R;++r){
        _mm256_store_ps(y+r*O,a[r]);
        _mm256_store_ps(y+r*O+8,b[r]);
    }
}
template<int K,int O>
inline const float* linear(const float* x,float* y,const float* w,int n){
    static_assert(O%16==0);
    const auto* bias=w+K*O;
    // Finish all rows before advancing to the next K x 16 panel.
    for(int j=0;j<O;j+=16){
        const auto* panel=w+j*K;
        int i=0;
        for(;i+6<=n;i+=6)rows<K,O,6>(x+i*K,y+i*O+j,panel,bias+j);
        switch(n-i){
            case 5: rows<K,O,5>(x+i*K,y+i*O+j,panel,bias+j); break;
            case 4: rows<K,O,4>(x+i*K,y+i*O+j,panel,bias+j); break;
            case 3: rows<K,O,3>(x+i*K,y+i*O+j,panel,bias+j); break;
            case 2: rows<K,O,2>(x+i*K,y+i*O+j,panel,bias+j); break;
            case 1: rows<K,O,1>(x+i*K,y+i*O+j,panel,bias+j); break;
        }
    }
    return bias+O;
}
#else
using Storage=std::vector<float>;
inline void pack(Storage&,const Header&) {}
#endif

// A full list and a 16-channel head make both attention products 16x16.
// Reuse the panel kernel with the original 3D pitch of Q and V. Vector
// lanes cover distinct keys, preserving channel order in each dot product.
template<int D,int H>
inline bool full_attention(const float* qkv,float* context,int n){
#if defined(__AVX2__) && defined(__FMA__)
    if constexpr(N==16 && D==16*H){
        if(n!=16)return false;
        alignas(64) float keys[16*16],score[16*16],zero[16]{};
        for(int h=0;h<H;++h){
            const auto* q=qkv+h*16;
            if constexpr(D==64){
                for(int i=0;i<16;i+=8)
                    for(int j=0;j<16;j+=8)
                        depth24::transpose8<3*D,16>(q+i*3*D+D+j,keys+j*16+i);
            }else
            for(int i=0;i<16;++i)
                for(int j=0;j<16;++j)keys[j*16+i]=q[i*3*D+D+j];
            for(int r=0;r<16;r+=4)
                rows<16,16,4,3*D>(q+r*3*D,score+r*16,keys,zero);
            for(int i=0;i<16;++i){
                auto* z=score+i*16;
                float mx=-1.e35f,total=0;
                for(int m=0;m<16;++m){z[m]*=.25f;mx=std::max(mx,z[m]);}
                for(int m=0;m<16;++m)total+=(z[m]=std::exp(z[m]-mx));
                const auto den=_mm256_set1_ps(total);
                for(int m=0;m<16;m+=8)
                    _mm256_store_ps(z+m,_mm256_div_ps(_mm256_load_ps(z+m),den));
            }
            for(int r=0;r<16;r+=4)
                rows<16,D,4,16,3*D>(score+r*16,context+r*D+h*16,q+2*D,zero);
        }
        return true;
    }
#endif
    return false;
}
}
struct Guide {
    packed::Storage memory;
    Header shape{};
    void load(const std::filesystem::path& path){
        std::ifstream src(path,std::ios::binary);
        read(src);
    }
    void read(std::ifstream& src,bool trailer=false){
        Header p{};
        if(!src.read((char*)&p,sizeof(p))||std::memcmp(p.magic,"SPARK01",8)||
          !((p.d==32&&p.l==2&&p.h==2)||(p.d==48&&p.l==2&&p.h==4)||(p.d==96&&p.l==3&&p.h==6)||(p.d==64&&p.l==3&&p.h==4)||(p.d==128&&p.l==4&&p.h==8))||
          p.n!=N||p.f!=F||p.y!=2||p.count!=count(p.d,p.l)||p.count>cap-base)
            throw std::runtime_error("Invalid root transformer");
        packed::Storage tmp(p.count);
        if(!src.read((char*)tmp.data(),4*p.count)||(!trailer&&src.peek()!=EOF)||
            nn::crc32((const U8*)tmp.data(),4*p.count)!=p.crc)
            throw std::runtime_error("Bad transformer payload");
        for(float x:tmp)if(!std::isfinite(x)||std::abs(x)>64.f)throw std::runtime_error("Invalid coefficient");
        packed::pack(tmp,p);
        memory=std::move(tmp);shape=p;
    }
    template<int D>
    static inline void norm(const float* in,float* dst,const float* w,int n){
#if defined(__AVX2__) && defined(__FMA__)
        if constexpr(D==64){
            if(n==16)return depth24::norm8<2>(in,dst,w);
            for(;n>=8;n-=8,in+=512,dst+=512)depth24::norm8(in,dst,w);
        }
#endif
        for(int i=0;i<n;++i){
            const auto* x=in+i*D;
            float mean=0.f;
            for(int j=0;j<D;++j)mean+=x[j];
            mean/=D;
            float v=0.f;
            for(int j=0;j<D;++j)v+=(x[j]-mean)*(x[j]-mean);
            float scale=1.f/std::sqrt(std::fma(v,1.f/D,1.e-5f));
            for(int j=0;j<D;++j)dst[i*D+j]=std::fma((x[j]-mean)*scale,w[j],w[j+D]);
        }
    }
#if defined(__AVX2__) && defined(__FMA__)
    template<int K,int O>
    static inline const float* linear(const float* x,float* y,const float* w,int n){
        return packed::linear<K,O>(x,y,w,n);
    }
#else
    template<int K,int O,int R>
    static inline void tile(const float* x,float* y,const float* w,const float* bias){
        for(int j=0;j<O;j+=16){
#if defined(__AVX2__) && defined(__FMA__)
            __m256 a[R],b[R];
            const auto ba=_mm256_loadu_ps(bias+j),bb=_mm256_loadu_ps(bias+j+8);
#pragma GCC unroll 6
            for(int r=0;r<R;r++){a[r]=ba;b[r]=bb;}
            for(int t=0;t<K;++t){
                const auto p=_mm256_loadu_ps(w+O*t+j),q=_mm256_loadu_ps(w+O*t+j+8);
#pragma GCC unroll 6
                for(int r=0;r<R;++r){
                    auto xx=_mm256_broadcast_ss(x+r*K+t);
                    a[r]=_mm256_fmadd_ps(p,xx,a[r]);b[r]=_mm256_fmadd_ps(q,xx,b[r]);
                }
            }
#pragma GCC unroll 6
            for(int r=0;r<R;++r){
                _mm256_storeu_ps(y+r*O+j,a[r]);_mm256_storeu_ps(y+r*O+j+8,b[r]);
            }
#else
            for(int r=0;r<R;++r)for(int z=j;z<j+16;z++){
                float value=bias[z];for(int t=0;t<K;++t)value+=x[r*K+t]*w[O*t+z];
                y[r*O+z]=value;
            }
#endif
        }
    }
    template<int K,int O>
    static inline const float* linear(const float* x,float* y,const float* w,int n){
        static_assert(O%16==0);
        const float* bias=w+K*O;
        int i=0;
        for(;i+5<=n;i+=5)tile<K,O,5>(x+i*K,y+i*O,w,bias);
        if(i+3<=n){tile<K,O,3>(x+i*K,y+i*O,w,bias);i+=3;}
        if(i+2<=n){tile<K,O,2>(x+i*K,y+i*O,w,bias);i+=2;}
        if(i<n)tile<K,O,1>(x+i*K,y+i*O,w,bias);
        return bias+O;
    }
#endif
    template<int D,int H,int L>
    void forward(const Snapshot& snap,float out[N][2],float* context) const{
        const int n=snap.count;
        if(n<1||n>N||memory.size()!=count(D,L))throw std::runtime_error("Invalid candidate count");
        constexpr int C=D/H;
        static_assert(C*H==D);
        alignas(64) float x[N*D],y[N*D],tmp[N*D],projected[N*3*D];
        auto w=memory.data();
        for(int i=0;i<n;++i){
            const auto& t=snap.x[i];
#if defined(__AVX2__) && defined(__FMA__)
            if constexpr(D==64){
                depth24::features<false>(t,w,x+i*D);
                continue;
            }
#endif
            const auto* src=w+D*t.key[0];
            const auto* dst=w+D*(64+t.key[1]);
            const auto* pc=w+D*(128+t.key[2]);
            const auto* promotion=w+D*(135+t.key[3]);
            float* vec=x+i*D;
            for(int j=0;j<D;++j)vec[j]=src[j]+dst[j]+pc[j]+promotion[j]+w[(140+F)*D+j];
            for(int k=0;k<F;++k){
                float a=t.v[k]*(1.f/512);
                for(int j=0;j<D;++j)vec[j]+=a*w[(140+k)*D+j];
            }
        }
        w+=D*(140+F+1);
        for(int layer=0;layer<L;++layer){
            norm<D>(x,tmp,w,n);w+=2*D;
            w=linear<D,3*D>(tmp,projected,w,n);
            if(!packed::full_attention<D,H>(projected,y,n))
            for(int i=0;i<n;++i)for(int k=0;k<H;++k){
                const float* query=projected+i*3*D+k*C;
                float z[N],maximum=-1.e35f;
                for(int m=0;m<n;++m){
                    const float* key=projected+m*3*D+D+k*C;
                    float a=0;
#pragma GCC unroll 16
                    for(int j=0;j<C;++j)a=std::fma(query[j],key[j],a);
                    z[m]=a*(1.f/std::sqrt(float(C)));maximum=std::max(maximum,z[m]);
                }
                float total=0;
                for(int m=0;m<n;++m)total+=(z[m]=std::exp(z[m]-maximum));
                float row[C]{};
                for(int m=0;m<n;++m){
                    const float* val=projected+m*3*D+2*D+k*C;
                    float factor=z[m]/total;
                    for(int j=0;j<C;++j)row[j]=std::fma(factor,val[j],row[j]);
                }
                std::copy_n(row,C,y+i*D+k*C);
            }
            w=linear<D,D>(y,tmp,w,n);
            for(int j=0;j<n*D;++j)x[j]+=tmp[j];
            norm<D>(x,tmp,w,n);w+=2*D;
            w=linear<D,2*D>(tmp,projected,w,n);
            for(int j=0;j<n*2*D;++j)projected[j]=std::max(0.f,projected[j]);
            w=linear<2*D,D>(projected,y,w,n);
            for(int j=0;j<n*D;++j)x[j]+=y[j];
        }
        norm<D>(x,tmp,w,n);w+=2*D;
        for(int i=0;i<n;++i)for(int j=0;j<2;++j){
#if defined(__AVX2__) && defined(__FMA__)
            float v=memory[memory.size()-2+j];
#else
            float v=w[2*D+j];
#endif
            for(int k=0;k<D;++k)v+=tmp[i*D+k]*w[2*k+j];
            out[i][j]=v;
        }
        std::copy_n(tmp,n*D,context);
        if(w+2*D+2+1024*(D+1)!=memory.data()+memory.size())throw std::logic_error("transformer read length");
    }
    void run(const Snapshot& snap,float out[N][2],float* context) const {
        switch(shape.d){
            case 32:return forward<32,2,2>(snap,out,context);
            case 48:return forward<48,4,2>(snap,out,context);
            case 64:return forward<64,4,3>(snap,out,context);
            case 96:return forward<96,6,3>(snap,out,context);
            case 128:return forward<128,8,4>(snap,out,context);
            default:throw std::logic_error("Invalid branch forecast shape");
        }
    }
#if defined(__AVX2__) && defined(__FMA__)
    // A tile holds R branches and P panels of 16 adjacent forecast logits.
    // The branch inputs need not be adjacent in the final LayerNorm matrix.
    template<int R,int P=(R==1?4:R==2?2:1)>
    static inline void project_rows(const float* const* xs,float* const* ys,
                                    const float* w,int d,int lo,int hi){
        constexpr int V=2*P;
        const auto* bias=w+1024*d;
        for(int i=lo;i<hi;i+=16*P){
            __m256 sum[R][V];
#pragma GCC unroll 8
            for(int k=0;k<V;++k){
                const auto b=_mm256_load_ps(bias+i+8*k);
#pragma GCC unroll 6
                for(int r=0;r<R;++r)sum[r][k]=b;
            }
            const auto* panel=w+i*d;
            for(int j=0;j<d;++j){
                __m256 coeff[V];
#pragma GCC unroll 8
                for(int k=0;k<V;++k)
                    coeff[k]=_mm256_load_ps(panel+16*j+(k/2)*16*d+(k%2)*8);
#pragma GCC unroll 6
                for(int r=0;r<R;++r){
                    auto x=_mm256_broadcast_ss(xs[r]+j);
#pragma GCC unroll 8
                    for(int k=0;k<V;++k)
                        sum[r][k]=_mm256_fmadd_ps(x,coeff[k],sum[r][k]);
                }
            }
#pragma GCC unroll 6
            for(int r=0;r<R;++r)
#pragma GCC unroll 8
                for(int k=0;k<V;++k)_mm256_storeu_ps(ys[r]+i+8*k,sum[r][k]);
        }
    }
#endif
    // Select any token rows of ONE immutable context. Each destination is
    // 1024 floats. Set bit 0 for even plies and bit 1 for odd plies.
    // Omitted halves are untouched. Every branch starts at its original bias.
    void map_many(const float* context,const int* ids,float* const* tables,
                  int n,unsigned sides=3) const{
        if(unsigned(n)>N)throw std::logic_error("Invalid forecast count");
        if(!n||!(sides&3))return;
        const int lo=(sides&1)?0:512,hi=(sides&2)?1024:512;
        const int d=shape.d;
        const float* x[N];
        float* y[N];
        int slot[N],unique=0;
        for(int i=0;i<n;++i){
            if(unsigned(ids[i])>=N)throw std::logic_error("Invalid forecast token");
            const auto* row=context+d*ids[i];
            int k=0;
            while(k<unique&&x[k]!=row)++k;
            if(k==unique){x[k]=row;y[k]=tables[i];++unique;}
            slot[i]=k;
        }
#if defined(__AVX2__) && defined(__FMA__)
        const auto* w=memory.data()+memory.size()-2-1024*(d+1);
        int i=0;
        for(;i+6<=unique;i+=6)project_rows<6>(x+i,y+i,w,d,lo,hi);
        switch(unique-i){
            case 5:project_rows<5>(x+i,y+i,w,d,lo,hi);break;
            case 4:project_rows<4>(x+i,y+i,w,d,lo,hi);break;
            case 3:project_rows<3>(x+i,y+i,w,d,lo,hi);break;
            case 2:project_rows<2>(x+i,y+i,w,d,lo,hi);break;
            case 1:project_rows<1>(x+i,y+i,w,d,lo,hi);break;
        }
#else
        const auto* w=memory.data()+memory.size()-1024*(d+1);
        for(int r=0;r<unique;++r){
            float* table=y[r];
            for(int i=lo;i<hi;i+=64){
                std::copy_n(w+1024*d+i,64,table+i);
                for(int j=0;j<d;++j){
                    const auto* row=w+1024*j+i;
                    const float f=x[r][j];
                    for(int k=0;k<64;++k)table[i+k]+=f*row[k];
                }
            }
        }
#endif
        if(unique!=n)for(int j=0;j<n;++j)if(tables[j]!=y[slot[j]])
            std::copy_n(y[slot[j]]+lo,hi-lo,tables[j]+lo);
    }
    void map(const float* context,int branch,float* table) const {
        map_many(context,&branch,&table,1);
    }
};
}
