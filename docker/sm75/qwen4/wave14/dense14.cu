// SPDX-License-Identifier: Apache-2.0
// vLLM 2080 Ti Definitive Edition (github.com/weicj), based on vLLM Marlin.
// Wave 14 dense TP2 per-output-channel F8_E4M3 weights. Shares the existing
// 16x64 Marlin repack; the 2^8 exponent-bias correction is already in scales.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
namespace {
__device__ __forceinline__ unsigned half_pair(unsigned q) {
    // [sign | eeee | mmm] -> [sign | 0eeee | mmm0000000] for q0 and q2.
    return ((q & 0x007f007fu) << 7) | ((q & 0x00800080u) << 8);
}
__device__ __forceinline__ void mma(float (&d)[4], unsigned a, unsigned b, unsigned x) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                 : "r"(a),"r"(b),"r"(x));
}
__device__ __forceinline__ half epilogue(float y, const half* s, int n) {
    const int si=(n & ~31) | ((n & 6)<<2) | ((n & 24)>>2) | (n & 1);
    const half scale=s[si];
    return __float2half(y*__half2float(scale));
}

template<int M, int W>
__global__ void proj(const half* __restrict__ x,const uint4* __restrict__ weight,
                     const half* __restrict__ scale, float* __restrict__ scratch,
                     half* __restrict__ out,int n,int k) {
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5, g=lane>>2, t=lane&3;
    const int tile=blockIdx.x, split=blockIdx.y;
    x+=(M==1?0:g*k)+2*t;
    // Swap the low group bit and high row bit: contiguous 512-byte
    // warp loads, without changing any Marlin bytes or token layout.
    weight+=tile*64+8*(g>>1)+2*t+(g&1);
    float acc[4][4]={};
    // Each warp gets 16x64 bytes. Lane's 32 bytes hold four groups
    // of channel pairs 8 apart, with k packed [2t, 2t+8, 2t+1, 2t+9].
    #pragma unroll 2
    for(int j=split*W+warp;j<k/16;j+=gridDim.y*W) {
        const uint4 q0=__ldg(weight+j*n);
        const uint4 q1=__ldg(weight+j*n+32);
        const unsigned x0=__ldg(reinterpret_cast<const unsigned*>(x+16*j));
        const unsigned x1=__ldg(reinterpret_cast<const unsigned*>(x+16*j+8));
        const unsigned q[8]={q0.x,q0.y,q0.z,q0.w,q1.x,q1.y,q1.z,q1.w};
        #pragma unroll
        for(int i=0;i<4;++i) {
            mma(acc[i],half_pair(q[2*i]),half_pair(q[2*i+1]),x0);
            mma(acc[i],half_pair(q[2*i]>>8),half_pair(q[2*i+1]>>8),x1);
        }
    }
    __shared__ float sh[W][M][68];
    #pragma unroll
    for(int j=0;j<4;++j) {
        #pragma unroll
        for(int z=0;z<4;z++) {
            int token=2*t+(z&1);
            if (token < M) sh[warp][token][16*(j&1)+(g>>1)+32*(g&1)+4*(j>>1)+8*(z>>1)] = acc[j][z];
        }
    }
    __syncthreads();
    for(int i=threadIdx.x;i<M*64;i+=32*W) {
        float sum=sh[0][i/64][i&63];
        #pragma unroll
        for(int w=1;w<W;++w) sum+=sh[w][i/64][i&63];
        const int col=tile*64+(i&63), pos=i/64*n+col;
        if (gridDim.y==1) out[pos]=epilogue(sum,scale,col);
        else scratch[split*n*M+pos]=sum;
    }
}
__global__ void reduce(const float* scratch, const half* scale, half* out, int n, int mn,
                       int splits) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=mn) return;
    float y=scratch[i];
    for(int j=1;j<splits;j++) y+=scratch[j*mn+i];
    out[i]=epilogue(y,scale,i%n);
}
template<int M>
void launch(const half* x,const uint4* q,const half* s,float* tmp,half* y,int n,int k,
            int w,int splits,cudaStream_t st) {
    dim3 grid(n/64,splits);
    if(w==4) proj<M,4><<<grid,128,0,st>>>(x,q,s,tmp,y,n,k);
    else proj<M,8><<<grid,256,0,st>>>(x,q,s,tmp,y,n,k);
    if(splits>1) reduce<<<(M*n+127)/128,128,0,st>>>(tmp,s,y,n,M*n,splits);
}
}
extern "C" void dense14(const half* x,const uint4* q,const half* s,float* tmp,half* y,int m,int n,int k,
                        int w,int splits,cudaStream_t st) {
    if(m==1) launch<1>(x,q,s,tmp,y,n,k,w,splits,st);
    if(m==8) launch<8>(x,q,s,tmp,y,n,k,w,splits,st);
}
