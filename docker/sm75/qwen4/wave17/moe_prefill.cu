// SPDX-License-Identifier: Apache-2.0
// Wave 17 SM75 opt-in Qwen4 prefill kernel. Based on upstream vLLM and github.com/weicj
// vLLM 2080 Ti Definitive Edition. Marlin packing follows Wave 14.
// Groupwise int8 tensor operations inspired by 2954-ly/shale (MIT).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int M=4032, K=2048, N=512, E=256, R=M*8;
constexpr int KG=K/32, KS=K/128, NS=N/64;
using u32=unsigned;
__global__ void quant(const uint4 *__restrict__ src, uint2 *__restrict__ a,
                      float *__restrict__ scale) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    uint4 x=src[i];
    float mx=0.f,f[8];
    #pragma unroll
    for(int j=0;j<8;++j) {
        f[j]=__half2float(reinterpret_cast<const half*>(&x)[j]);
        mx=fmaxf(mx,fabsf(f[j]));
    }
    mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,1));
    mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,2));
    float inv=mx>0.f ? 127.f/mx : 0.f;
    float dot=0.f,sq=0.f;
    u32 q0=0,q1=0;
    #pragma unroll
    for(int j=0;j<4;++j) {
        int u=__float2int_rn(f[j]*inv),v=__float2int_rn(f[j+4]*inv);
        q0|=(u&255u)<<(8*j); q1|=(v&255u)<<(8*j);
        dot+=float(u)*f[j]+float(v)*f[j+4];
        sq+=float(u*u+v*v);
    }
    // For fixed int8 codes, the least-squares scale minimizes group activation error.
    dot+=__shfl_xor_sync(~0u,dot,1);
    dot+=__shfl_xor_sync(~0u,dot,2);
    sq+=__shfl_xor_sync(~0u,sq,1);
    sq+=__shfl_xor_sync(~0u,sq,2);
    if(!(i&3)) scale[i/4]=sq>0.f ? dot/sq : 0.f;
    u32 other0=__shfl_xor_sync(~0u,q0,1);
    u32 other1=__shfl_xor_sync(~0u,q1,1);
    u32 lo=i%2 ? other1 : q0;
    u32 hi=i%2 ? q1 : other0;
    a[i]=make_uint2(__byte_perm(lo,hi,0x5140),__byte_perm(lo,hi,0x7362));
}
__device__ __forceinline__ void mma(int& d0, int& d1, u32 a, u32 b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d0), "+r"(d1) : "r"(a), "r"(b));
}
// 64×128 CTA, gate/up paired on the same warp, 128 K per CTA stage.
// Each warp computes 32×32 and writes the 32×16 SiLU product directly.
__global__ __launch_bounds__(256,2) void proj(const uint4 *__restrict__ a, const float *__restrict__ as,
                     const uint4 *__restrict__ w, const half *__restrict__ ws,
                     const int *__restrict__ routes, const int *__restrict__ experts,
                     const int *__restrict__ count, half2 *__restrict__ out) {
    constexpr int NR=4, NC=4, MT=64;
    const int bid=blockIdx.y,nt=blockIdx.x,tid=threadIdx.x;
    if(bid*MT>=*count) return;
    const int e=experts[bid];
    routes+=bid*MT;
    const int warp=tid>>5, lane=tid&31,g=lane>>2,t=lane&3;
    const int row=(warp/4)*NR*8+g;
    const int col=(warp%4)*16;
    const int ra=tid/8, qa=tid%8;
    __shared__ uint4 xa[MT][8];
    __shared__ float sa[MT][4];
    __shared__ u32 xb[2][8][128];
    __shared__ half sb[2][256];
    int ar[2];
    #pragma unroll
    for(int i=0;i<2;++i) {
        int rt=routes[ra+i*32];
        ar[i]=unsigned(rt) < R ? rt/8 : 0;
    }
    w+=(e*(K/16)+warp)*(N/2)+nt*32+lane;
    ws+=(e*KG+tid/64)*N+nt*64+tid%64;
    float acc[NR][NC][2]={};
    uint4 aa[2],bb[2];
    float scale_a;
    half scale_b[2];
    auto load=[&](int k) {
        #pragma unroll
        for(int j=0;j<2;++j) {
            bb[j]=w[k*8*(N/2)+j*128];
            scale_b[j]=ws[k*4*N+j*256];
        }
        #pragma unroll
        for(int i=0;i<2;++i)
            aa[i]=a[ar[i]*(K/16)+k*8+qa];
        scale_a=as[ar[qa/4]*KG+k*4+(qa%4)];
    };
    load(0);
    #pragma unroll 1
    for(int k=0;k<KS;++k) {
        __syncthreads();
        #pragma unroll
        for(int j=0;j<2;++j) {
            xb[j][warp][lane]=bb[j].x; xb[j][warp][32+lane]=bb[j].y;
            xb[j][warp][64+lane]=bb[j].z; xb[j][warp][96+lane]=bb[j].w;
            sb[j][(tid/64)*64+(tid%8)*8+(tid%64)/8]=scale_b[j];
        }
        #pragma unroll
        for(int i=0;i<2;++i) xa[ra+i*32][qa^(ra&7)]=aa[i];
        sa[ra+(qa/4)*32][qa%4]=scale_a;
        __syncthreads();
        if(k+1<KS) load(k+1);
        #pragma unroll
        for(int h=0;h<4;++h) {
            u32 ax[NR][2],bx[NC][2];
            float sca[NR]; float2 scb[NC];
            #pragma unroll
            for(int i=0;i<NR;++i) {
                int r=row+i*8;
                sca[i]=sa[r][h];
                #pragma unroll
                for(int j=0;j<2;++j)
                    ax[i][j]=reinterpret_cast<u32*>(&xa[r][(2*h+j)^g])[t];
            }
            #pragma unroll
            for(int j=0;j<NC;++j) {
                const int c=col+8*(j%2);
                if((j&1)==0) {
                    #pragma unroll
                    for(int b=0;b<2;++b) {
                        const u32 v=xb[j/2][h*2+b][(c/16)*32+lane];
                        u32 lo=((v&0x0f0f0f0fu)+0x78787878u)^0x80808080u;
                        u32 hi=(((v>>4)&0x0f0f0f0fu)+0x78787878u)^0x80808080u;
                        bx[j][b]=__byte_perm(lo,hi,0x6240);
                        bx[j+1][b]=__byte_perm(lo,hi,0x7351);
                    }
                }
                scb[j]=__half22float2(reinterpret_cast<half2*>(sb[j/2]+h*64+c)[t]);
            }
            #pragma unroll
            for(int i=0;i<NR;++i) {
                #pragma unroll
                for(int j=0;j<NC;++j) {
                    int d0=0,d1=0;
                    mma(d0,d1,ax[i][0],bx[j][0]);
                    mma(d0,d1,ax[i][1],bx[j][1]);
                    acc[i][j][0]+=float(d0)*(sca[i]*scb[j].x);
                    acc[i][j][1]+=float(d1)*(sca[i]*scb[j].y);
                }
            }
        }
    }
    #pragma unroll
    for(int i=0;i<NR;++i) {
        int rt=routes[row+8*i];
        if(unsigned(rt)<R) {
            #pragma unroll
            for(int j=0;j<2;++j) {
                // Match the existing FP16 gate and up rounding boundaries.
                half2 gt=__floats2half2_rn(acc[i][j][0],acc[i][j][1]);
                half2 up=__floats2half2_rn(acc[i][j+2][0],acc[i][j+2][1]);
                float2 z=__half22float2(gt);
                half2 silu=__floats2half2_rn(z.x/(1.f+expf(-z.x)), z.y/(1.f+expf(-z.y)));
                out[(rt*(N/2)+nt*64+col+8*j)/2+t]=__hmul2(silu,up);
            }
        }
    }
}
}
// Borrow the inactive Gate+Up workspace. Its 32,256 x 512 half elements
// more than cover one int8 code per activation and a float scale per group.
// The same stream reuses this space for the original down projection next.
extern "C" int gate_up_silu(const uint4 *x, const uint4 *w, const half *s,
                            const int *routes, const int *experts, const int *count,
                            uint2 *scratch, half2 *out, cudaStream_t stream) {
    static_assert(M*K + M*KG*sizeof(float) <= R*N*sizeof(half));
    float *scales=reinterpret_cast<float*>(scratch + M*K/sizeof(uint2));
    quant<<<M*(K/8)/256,256,0,stream>>>(x,scratch,scales);
    const auto codes=reinterpret_cast<const uint4*>(scratch);
    proj<<<dim3(NS/2,R/64+E),256,0,stream>>>(codes,scales,w,s,routes,experts,count,out);
    return static_cast<int>(cudaGetLastError());
}
