// SPDX-License-Identifier: Apache-2.0
// SM75 v33 G32 expert prototype for vLLM 2080 Ti Definitive Edition
// (github.com/weicj), based on vLLM Marlin (Neural Magic, Elias Frantar)
// and HHD-Qixuan/H-vLLM 1738137, docker/sm75/qwen4/sm75_nvfp4_moe.cu.
// Tensor-core tile mapping adapted for signed INT4 and FP16 group-32 scales.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {
template<int M>
__global__ void align8(const int* ids, int* routes, int* experts, int* count) {
    // 256 local experts, eight distinct selections per row, no expert map.
    // Keep expert blocks in increasing ID order to preserve Marlin split-K.
    __shared__ unsigned masks[8];
    __shared__ int order[64];
    const int i=threadIdx.x;
    if (i<8) masks[i]=0;
    if (i<8*M) {
        int4 blank=make_int4(8*M,8*M,8*M,8*M);
        reinterpret_cast<int4*>(routes)[2*i]=blank;
        reinterpret_cast<int4*>(routes)[2*i+1]=blank;
        order[i]=ids[i];
    }
    __syncthreads();
    int e=order[i%(8*M)];
    unsigned bit=1u<<(e&31);
    // Match ignore_invalid_experts=True. vLLM encodes padding as -1.
    const bool valid=static_cast<unsigned>(e)<256u;
    if (i<8*M && valid) atomicOr(masks+(e>>5),bit);
    __syncthreads();
    int n=0, before=0;
    #pragma unroll
    for (int j=0;j<8;++j) {
        unsigned bits=masks[j];
        n+=__popc(bits);
        before+=__popc(bits & (j<(e>>5)?~0u:j==(e>>5)?(bit-1u):0u));
    }
    if (!i) count[0]=n*8;
    if (i>=8*M) return;
    int p=0;
    if constexpr(M>1) {
        const unsigned same=__match_any_sync(0xffffffff,e);
        p=__popc(same & ((1u<<(i&31))-1));
        if (i>=32) {
            #pragma unroll
            for (int j=0;j<32;++j) p+=order[j]==e;
        }
    }
    if (!valid) return;
    if (p==0) experts[before]=e;
    routes[before*8+p]=i;
}

__device__ __forceinline__ unsigned bits(half2 h) {
    return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ half2 frombits(unsigned v) {
    return *reinterpret_cast<half2*>(&v);
}
__device__ __forceinline__ unsigned expand(unsigned q, half2 scale) {
    // q0, q4 represent signed values encoded as uint4b8.
    return bits(__hmul2(__hsub2(frombits((q&0x000f000fu)|0x64006400u),
                                 frombits(0x64086408u)),scale));
}
__device__ __forceinline__ void mma(float (&d)[4], unsigned a, unsigned b, unsigned x) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                 : "r"(a),"r"(b),"r"(x));
}
template<bool DOWN,int W>
__global__ void proj(const half* x,const uint4* weight, const uint4* scale,
                     const int* sorted,const int* experts,const int* count,
                     const float* tw,half* dst,int rows) {
    constexpr int K=DOWN?256:2048, N=DOWN?2048:512, T=N/64;
    const int id=blockIdx.x/T, tile=blockIdx.x%T;
    if (id*8>=*count) return;
    const int lane=threadIdx.x&31, g=lane>>2, t=lane&3, w=threadIdx.x>>5;
    const int exp=experts[id];
    const int* token=sorted+8*id;
    int r=token[g];
    r=r>=rows ? 0 : DOWN?r:r/8;
    x+=r*K+2*t;
    weight+=exp*(K/16)*(N/2)+tile*32+lane;
    scale+=exp*(K/32)*(N/8)+tile*8+g;
    float acc[4][4]={};
    #pragma unroll 2
    for(int k=w;k<K/16;k+=W) {
        const uint4 qs=__ldg(weight+k*(N/2));
        const uint4 ss=__ldg(scale+(k/2)*(N/8));
        unsigned b0=__ldg(reinterpret_cast<const unsigned*>(x+16*k));
        unsigned b1=__ldg(reinterpret_cast<const unsigned*>(x+16*k+8));
        const unsigned qv[4]={qs.x,qs.y,qs.z,qs.w};
        const unsigned sv[4]={ss.x,ss.y,ss.z,ss.w};
        #pragma unroll
        for(int j=0;j<4;++j) {
            unsigned q=qv[j];
            half2 s=frombits(sv[j]);
            half2 a=__low2half2(s),b=__high2half2(s);
            mma(acc[j],expand(q,a),expand(q>>8,b),b0);
            mma(acc[j],expand(q>>4,a),expand(q>>12,b),b1);
        }
    }
    __shared__ float buf[W][8][72];
    #pragma unroll
    for(int j=0;j<4;++j) {
        #pragma unroll
        for (int v=0;v<4;++v)
            buf[w][t*2+(v&1)][j*16+g+(v>>1)*8]=acc[j][v];
    }
    __syncthreads();
    for(int i=threadIdx.x;i<512;i+=W*32) {
        const int pair=token[i>>6];
        if (pair>=rows) break;
        float a=buf[0][i>>6][i&63];
        #pragma unroll
        for(int w2=1;w2<W;w2++) a+=buf[w2][i>>6][i&63];
        half v=__float2half(a);
        if constexpr(DOWN) v=__hmul(v,__float2half(tw[pair]));
        dst[pair*N+tile*64+(i&63)]=v;
    }
}
}
extern "C" void align_m14(const int* ids,int* routes,int* experts,int* count,int m,cudaStream_t s) {
    if(m==1) align8<1><<<1,32,0,s>>>(ids,routes,experts,count);
    else align8<8><<<1,64,0,s>>>(ids,routes,experts,count);
}
extern "C" void gemm_m14(const half* x,const uint4* wt,const uint4* sc,
                         const int* ids,const int* experts,const int* count,
                         const float* tw,half* dst,int rows,int down,int W,cudaStream_t s) {
    #define RUN(D,WARPS) proj<D,WARPS><<<rows*(D?32:8),WARPS*32,0,s>>>(x,wt,sc,ids,experts,count,tw,dst,rows)
    if (down) {
        if (W==1) RUN(true,1);
        else if (W==2) RUN(true,2);
        else RUN(true,4);
    } else {
        if (W==8) RUN(false,8);
        else if (W==4) RUN(false,4);
        else RUN(false,2);
    }
    #undef RUN
}
