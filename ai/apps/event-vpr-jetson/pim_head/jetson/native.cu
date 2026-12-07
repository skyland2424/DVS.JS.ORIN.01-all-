// Fixed trained two-layer head, B=1. All scales, skip, biases and normalization are FP32.
#include <cuda_runtime.h>
#include <cstdint>

template<bool MAXIMUM>
__device__ float block_reduce(float v) {
    __shared__ float warp_totals[8];
    const int lane=threadIdx.x&31, warp=threadIdx.x/32;
    for(int d=16;d;d/=2) {
        float other=__shfl_down_sync(0xffffffff,v,d);
        v=MAXIMUM ? fmaxf(v,other) : __fadd_rn(v,other);
    }
    if(lane==0)warp_totals[warp]=v;
    __syncthreads();
    v=(warp==0 && lane<8)?warp_totals[lane]:0.f;
    if(warp==0){
        for(int d=16;d;d/=2){
            float other=__shfl_down_sync(0xffffffff,v,d);
            v=MAXIMUM ? fmaxf(v,other) : __fadd_rn(v,other);
        }
        if(lane==0)warp_totals[0]=v;
    }
    __syncthreads();
    return warp_totals[0];
}

template<int K,int KP>
__global__ void quantize(const float* __restrict__ x, int* packed,float* sx){
    float maximum=0.f;
    for(int j=threadIdx.x;j<K;j+=256) maximum=fmaxf(maximum,fabsf(x[j]));
    maximum=block_reduce<true>(maximum);
    const float scale=maximum==0.f ? 1.f : __fdiv_rn(maximum,127.f);
    if(threadIdx.x==0)*sx=scale;
    for(int group=threadIdx.x;group<KP/4;group+=256){
        unsigned int out=0;
        #pragma unroll
        for(int a=0;a<4;a++){
            int j=group*4+a;
            int v=j<K ? __float2int_rn(__fdiv_rn(x[j],scale)) : 0;
            out|=(static_cast<unsigned int>(max(-127,min(127,v)))&255u)<<(a*8);
        }
        packed[group]=static_cast<int>(out);
    }
}

template<int KPAD,int N,bool FIRST,int WARPS>
__global__ void project(const int* __restrict__ packed,const int4* __restrict__ weight,
                        const float* __restrict__ ws, const float* __restrict__ xs,
                        const float* __restrict__ bias,const float* __restrict__ skip,
                        float* __restrict__ output){
    int row=blockIdx.x*WARPS+threadIdx.x/32,lane=threadIdx.x&31;
    if(row>=N)return;
    const int4* qq=reinterpret_cast<const int4*>(packed);
    const int4* ww=weight+row*(KPAD/16);
    int acc=0;
    #pragma unroll
    for(int i=lane;i<KPAD/16;i+=32){
        int4 w=ww[i],a=qq[i];
        acc=__dp4a(w.x,a.x,acc);acc=__dp4a(w.y,a.y,acc);
        acc=__dp4a(w.z,a.z,acc);acc=__dp4a(w.w,a.w,acc);
    }
    #pragma unroll
    for(int n=16;n;n/=2)acc+=__shfl_down_sync(0xffffffff,acc,n);
    if(!lane){
        float v=__fadd_rn(__fmul_rn(__int2float_rn(acc),__fmul_rn(*xs,ws[row])),bias[row]);
        output[row]=FIRST?fmaxf(v,0.f):__fadd_rn(skip[row],v);
    }
}

__global__ void normalize(const float* __restrict__ y,float* __restrict__ out){
    float ss=0.f;
    for(int i=threadIdx.x;i<2048;i+=256)ss=__fadd_rn(ss,__fmul_rn(y[i],y[i]));
    float norm=fmaxf(sqrtf(block_reduce<false>(ss)),1e-12f);
    for(int i=threadIdx.x;i<2048;i+=256)out[i]=__fdiv_rn(y[i],norm);
}

template<int W>
void launch(cudaStream_t stream,const float* x,const int4* w0,const float* sw0,const float* b0,
    const int4* w1,const float* sw1,const float* b1,int* pack,float* scale,float* h,float* y,float* out){
    quantize<2048,2048><<<1,256,0,stream>>>(x,pack,scale);
    project<2048,1638,true,W><<<(1638+W-1)/W,W*32,0,stream>>>(pack,w0,sw0,scale,b0,nullptr,h);
    quantize<1638,1664><<<1,256,0,stream>>>(h,pack,scale);
    project<1664,2048,false,W><<<(2048+W-1)/W,W*32,0,stream>>>(pack,w1,sw1,scale,b1,x,y);
    normalize<<<1,256,0,stream>>>(y,out);
}

extern "C" int run_head(int warps,void* stream_p,const float* x,const int4* w0,const float* sw0,
    const float* b0,const int4* w1,const float* sw1,const float* b1,int* pack,float* scale,
    float* h,float* y,float* out){
    auto stream=reinterpret_cast<cudaStream_t>(stream_p);
    #define LAUNCH(W) launch<W>(stream,x,w0,sw0,b0,w1,sw1,b1,pack,scale,h,y,out)
    switch(warps){case 2:LAUNCH(2);break;case 4:LAUNCH(4);break;case 8:LAUNCH(8);break;
        default:return cudaErrorInvalidValue;}
    return static_cast<int>(cudaGetLastError());
}

// Packed signed W4A4 stored two elements per byte (low nibble first).


template<int K,int KP>
__global__ void quantize_nibbles(const float* x,unsigned* packed,float* scale) {
    float maxabs=0.f;
    for(int i=threadIdx.x;i<K;i+=256) maxabs=fmaxf(maxabs,fabsf(x[i]));
    maxabs=block_reduce<true>(maxabs);
    float s=maxabs==0.f ? 1.f : __fdiv_rn(maxabs,7.f);
    if(threadIdx.x==0) *scale=s;
    for(int g=threadIdx.x;g<KP/8;g+=256) {
        unsigned word=0;
        #pragma unroll
        for(int j=0;j<8;++j) {
            int i=8*g+j;
            int val=i<K ? __float2int_rn(__fdiv_rn(x[i],s)) : 0;
            word|=(unsigned(max(-7,min(7,val)))&15u)<<(j*4);
        }
        packed[g]=word;
    }
}

__device__ __forceinline__ int signed_low_nibbles(unsigned word) {
    return static_cast<int>(__vsub4((word&0x0f0f0f0fu)^0x08080808u,0x08080808u));
}

template<int KP,int N,bool FIRST>
__global__ void nibble_gemv(const uint4* x,const uint4* weights,const float* ws,const float* sx,
                            const float* bias,const float* skip,float* out) {
    const int row=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if(row>=N) return;
    int acc=0;
    #pragma unroll
    for(int i=lane;i<KP/32;i+=32) {
        const uint4 a=x[i],w=weights[row*(KP/32)+i];
        unsigned av[]={a.x,a.y,a.z,a.w},wv[]={w.x,w.y,w.z,w.w};
        #pragma unroll
        for(int j=0;j<4;++j) {
            acc=__dp4a(signed_low_nibbles(av[j]),signed_low_nibbles(wv[j]),acc);
            acc=__dp4a(signed_low_nibbles(av[j]>>4),signed_low_nibbles(wv[j]>>4),acc);
        }
    }
    for(int d=16;d;d/=2) acc+=__shfl_down_sync(0xffffffff,acc,d);
    if(lane==0) {
        float y=__fadd_rn(__fmul_rn(__int2float_rn(acc),__fmul_rn(*sx,ws[row])),bias[row]);
        out[row]=FIRST?fmaxf(y,0.f):__fadd_rn(skip[row],y);
    }
}

extern "C" int run_nibble_head(void* stream_arg,const float* x,const uint4* w0,const float* s0,
                                  const float* b0,const uint4* w1,const float* s1,const float* b1,
                                  unsigned* pack,float* sx,float* h,float* y,float* out) {
    auto stream=static_cast<cudaStream_t>(stream_arg);
    quantize_nibbles<2048,2048><<<1,256,0,stream>>>(x,pack,sx);
    nibble_gemv<2048,1638,true><<<(1638+7)/8,256,0,stream>>>(reinterpret_cast<uint4*>(pack),w0,s0,sx,b0,nullptr,h);
    quantize_nibbles<1638,1664><<<1,256,0,stream>>>(h,pack,sx);
    nibble_gemv<1664,2048,false><<<2048/8,256,0,stream>>>(reinterpret_cast<uint4*>(pack),w1,s1,sx,b1,x,y);
    normalize<<<1,256,0,stream>>>(y,out);
    return cudaGetLastError();
}
