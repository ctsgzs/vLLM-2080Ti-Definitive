// SPDX-License-Identifier: Apache-2.0
// vLLM 2080 Ti Definitive Edition (github.com/weicj), based on upstream vLLM.
// W8 conversion and MMA adapted from Wave 14 sm75_draft_w8.cu, adapted from
// HHD-Qixuan/H-vLLM 1738137340acbbde22f33fd0d8250018a37c8781.
// Draft-only M=8 weight-only projections, not the verification network.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {
__device__ __forceinline__ void convert(unsigned q, unsigned &a, unsigned &b) {
    const half2 bias = __halves2half2(__ushort_as_half(0x6480),__ushort_as_half(0x6480));
    const unsigned lo=__byte_perm(q,0x00006464u,0x5140u);
    const unsigned hi=__byte_perm(q,0x00006464u,0x5342u);
    const half2 u=__hsub2(*reinterpret_cast<const half2*>(&lo),bias);
    const half2 v=__hsub2(*reinterpret_cast<const half2*>(&hi),bias);
    a=*reinterpret_cast<const unsigned*>(&u);
    b=*reinterpret_cast<const unsigned*>(&v);
}

__device__ __forceinline__ void mma(float (&d)[4], unsigned a, unsigned b, unsigned x) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                 : "r"(a),"r"(b),"r"(x));
}

template<int W, int J>
__global__ void proj(const half* __restrict__ x, const uint4* __restrict__ q,
                     const float* __restrict__ scale, half* __restrict__ out,
                     int n, int k) {
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5, g=lane>>2, t=lane&3;
    x+=g*k+2*t;
    q+=blockIdx.x*J*k+lane;
    float acc[J][4]={};
    #pragma unroll 2
    for(int h=warp*32; h<k; h+=W*32) {
        unsigned xreg[4];
        #pragma unroll
        for(int i=0; i<4; i++) xreg[i]=__ldg(reinterpret_cast<const unsigned*>(x+h+8*i));
        #pragma unroll
        for(int j=0; j<J; j++) {
            const uint4 v=__ldg(q+j*k+h);
            unsigned a[4], b[4];
            convert(v.x,a[0],a[1]);
            convert(v.y,a[2],a[3]);
            convert(v.z,b[0],b[1]);
            convert(v.w,b[2],b[3]);
            #pragma unroll
            for(int i=0;i<4;i++) mma(acc[j],a[i],b[i],xreg[i]);
        }
    }
    __shared__ float4 partial[W][J][32];
    #pragma unroll
    for(int j=0;j<J;j++)
        partial[warp][j][lane]=make_float4(acc[j][0],acc[j][1],acc[j][2],acc[j][3]);
    __syncthreads();
    if(warp<J) {
        float4 sum=partial[0][warp][lane];
        #pragma unroll
        for(int w=1;w<W;w++) {
            const float4 v=partial[w][warp][lane];
            sum.x+=v.x; sum.y+=v.y; sum.z+=v.z; sum.w+=v.w;
        }
        const int col=(blockIdx.x*J+warp)*16+g;
        const float s0=scale[col], s1=scale[col+8];
        const int pos=2*t*n+col;
        out[pos]=__float2half(sum.x*s0);
        out[pos+n]=__float2half(sum.y*s0);
        out[pos+8]=__float2half(sum.z*s1);
        out[pos+n+8]=__float2half(sum.w*s1);
    }
}
}
extern "C" void draft_mm(const half* x,const uint4* q,const float* s,half* y,
                         int n,int k,int w,int j,cudaStream_t st) {
    #define RUN(W,J) proj<W,J><<<n/(16*J),W*32,0,st>>>(x,q,s,y,n,k)
    if(j==1) {
        if(w==4) RUN(4,1);
        else RUN(8,1);
    } else {
        if(w==4) RUN(4,2);
        else RUN(8,2);
    }
    #undef RUN
}
