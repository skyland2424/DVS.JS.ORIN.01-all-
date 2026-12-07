#include <cuda_runtime_api.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" int run_head(int,void*,const float*,const void*,const float*,const float*,const void*,
                        const float*,const float*,int*,float*,float*,float*,float*);

namespace {
constexpr size_t bytes = 2048 * sizeof(float);
float *device_input=nullptr, *device_output=nullptr, *host_input=nullptr, *host_output=nullptr;
cudaStream_t stream;
cudaGraph_t graph;
cudaGraphExec_t executable;
std::vector<void*> graph_storage;
float *static_input;
void check(cudaError_t value) {
    if (value!=cudaSuccess) { std::fprintf(stderr,"CUDA endpoint: %s\n",cudaGetErrorString(value)); std::abort(); }
}
}

extern "C" void configure_gpu_control(const void *w0,const float *sw0,const float *b0,
                                      const void *w1,const float *sw1,const float *b1)
{
    auto alloc=[&](size_t n,const void *src=nullptr) -> void* {
        void *v=nullptr; check(cudaMalloc(&v,n));
        graph_storage.push_back(v);
        if (src) check(cudaMemcpy(v,src,n,cudaMemcpyHostToDevice));
        return v;
    };
    const void *W0=alloc(1638*2048,w0), *W1=alloc(2048*1664,w1);
    auto *S0=(float*)alloc(1638*4,sw0), *S1=(float*)alloc(2048*4,sw1);
    auto *B0=(float*)alloc(1638*4,b0), *B1=(float*)alloc(2048*4,b1);
    auto *pack=(int*)alloc(512*4); auto *scale=(float*)alloc(4);
    auto *hidden=(float*)alloc(1638*4), *y=(float*)alloc(bytes);
    static_input=(float*)alloc(bytes);
    check(cudaMemcpyAsync(static_input,device_input,bytes,cudaMemcpyDeviceToDevice,stream));
    auto invoke=[&](){check(static_cast<cudaError_t>(run_head(8,stream,static_input,W0,S0,B0,W1,S1,B1,pack,scale,hidden,y,device_output)));};
    invoke();check(cudaStreamSynchronize(stream));
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    invoke();
    check(cudaStreamEndCapture(stream,&graph));
    check(cudaGraphInstantiate(&executable,graph,0));
}

extern "C" double timed_gpu_control(int query)
{
    const auto begin=std::chrono::steady_clock::now();
    check(cudaMemcpyAsync(static_input,device_input+query*2048,bytes,cudaMemcpyDeviceToDevice,stream));
    check(cudaGraphLaunch(executable,stream));check(cudaStreamSynchronize(stream));
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count();
}

extern "C" void configure_endpoint(const float *inputs,int query_count)
{
    check(cudaSetDevice(0));
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cudaMalloc(reinterpret_cast<void**>(&device_input),size_t(query_count)*bytes));
    check(cudaMalloc(reinterpret_cast<void**>(&device_output),bytes));
    check(cudaMallocHost(reinterpret_cast<void**>(&host_input),bytes));
    check(cudaMallocHost(reinterpret_cast<void**>(&host_output),bytes));
    check(cudaMemcpy(device_input,inputs,size_t(query_count)*bytes,cudaMemcpyHostToDevice));
}

extern "C" void read_return(float *out)
{ check(cudaMemcpy(out,device_output,bytes,cudaMemcpyDeviceToHost)); }

extern "C" void finish_endpoint()
{
    check(cudaGraphExecDestroy(executable));check(cudaGraphDestroy(graph));
    for (auto v:graph_storage)check(cudaFree(v));
    check(cudaStreamDestroy(stream)); check(cudaFreeHost(host_input)); check(cudaFreeHost(host_output));
    check(cudaFree(device_input)); check(cudaFree(device_output));
}

extern "C" int run_nibble_head(void*,const float*,const void*,const float*,const float*,const void*,
                               const float*,const float*,unsigned*,float*,float*,float*,float*);
namespace {
cudaGraphExec_t nibble_graph;
}

extern "C" void setup_nibbles(const void* w0,const float* s0,const float* b0,
                               const void* w1,const float* s1,const float* b1) {
    auto allocate=[](size_t n,const void* source=nullptr) {
        void* address;check(cudaMalloc(&address,n));graph_storage.push_back(address);
        if(source) check(cudaMemcpy(address,source,n,cudaMemcpyHostToDevice));
        return address;
    };
    auto *a=allocate(1638*2048/2,w0), *b=allocate(2048*1664/2,w1);
    auto *sa=(float*)allocate(1638*4,s0), *sb=(float*)allocate(2048*4,s1);
    auto *ba=(float*)allocate(1638*4,b0), *bb=(float*)allocate(2048*4,b1);
    auto *pack=(unsigned*)allocate(2048);auto *scale=(float*)allocate(4);
    auto *h=(float*)allocate(1638*4), *y=(float*)allocate(bytes);
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    check((cudaError_t)run_nibble_head(stream,static_input,a,sa,ba,b,sb,bb,pack,scale,h,y,device_output));
    cudaGraph_t g;check(cudaStreamEndCapture(stream,&g));
    check(cudaGraphInstantiate(&nibble_graph,g,0));check(cudaGraphDestroy(g));
}
extern "C" double timed_nibbles(int index) {
    const auto start=std::chrono::steady_clock::now();
    check(cudaMemcpyAsync(static_input,device_input+index*2048,bytes,cudaMemcpyDeviceToDevice,stream));
    check(cudaGraphLaunch(nibble_graph,stream));check(cudaStreamSynchronize(stream));
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
}
extern "C" void finish_nibbles() {check(cudaGraphExecDestroy(nibble_graph));}

// Host input quantization uses the same round-to-nearest-even arithmetic as the native controls.
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <chrono>

static float prepare(const float *x, int n, int bits, uint8_t *out)
{
    const int limit = (1 << (bits-1))-1;
    float32x4_t m = vdupq_n_f32(0);
    int i=0;
    for (; i+4<=n; i+=4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(x+i)));
    float maximum = vmaxvq_f32(m);
    for (; i<n; ++i) maximum = std::max(maximum, std::abs(x[i]));
    float scale=maximum/static_cast<float>(limit);
    if (scale == 0) scale=1;
    const auto denom=vdupq_n_f32(scale);
    const auto lo=vdupq_n_s32(-limit), hi=vdupq_n_s32(limit);
    auto quant4=[&](int j){
        const auto q=vcvtnq_s32_f32(vdivq_f32(vld1q_f32(x+j),denom));
        return vminq_s32(hi,vmaxq_s32(q,lo));
    };
    i=0;
    for (;i+16<=n;i+=16) {
        const auto a=vcombine_s16(vmovn_s32(quant4(i)),vmovn_s32(quant4(i+4)));
        const auto b=vcombine_s16(vmovn_s32(quant4(i+8)),vmovn_s32(quant4(i+12)));
        const auto bytes=vreinterpretq_u8_s8(vcombine_s8(vmovn_s16(a),vmovn_s16(b)));
        if(bits==8) vst1q_u8(out+i,bytes);
        else {
            const auto pairs=vreinterpretq_u16_u8(bytes);
            const auto packed=vorr_u8(vand_u8(vmovn_u16(pairs),vdup_n_u8(15)),
                                      vshl_n_u8(vshrn_n_u16(pairs,8),4));
            vst1_u8(out+i/2,packed);
        }
    }
    for (;i<n;++i) {
        const int v=std::max(-limit,std::min(limit,static_cast<int>(std::nearbyint(x[i]/scale))));
        if (bits==8) out[i]=static_cast<uint8_t>(v);
        else if (!(i&1)) out[i/2]=v&15;
        else out[i/2]|=(v&15)<<4;
    }
    return scale;
}


namespace {
struct Returned {
    int32_t sums[2048];
    float hidden_scale;
};
static_assert(sizeof(Returned) == 8196);
void normalize_return() {
    float32x4_t norms = vdupq_n_f32(0);
    for (int j=0; j<2048; j+=4) {
        auto values = vld1q_f32(host_output+j);
        norms = vaddq_f32(norms, vmulq_f32(values,values));
    }
    auto denominator = vdupq_n_f32(std::sqrt(vaddvq_f32(norms)));
    for (int j=0; j<2048; j+=4) vst1q_f32(host_output+j, vdivq_f32(vld1q_f32(host_output+j),denominator));
}
}


extern "C" void prime_head(int q, int times) {
    for (int i = 0; i < times; ++i) timed_gpu_control(q);
}

#include <sys/resource.h>
#include "cache.hpp"
extern "C" void check_notice();
extern "C" void* reply_ptr();
extern "C" void* doorbell_ptr();
extern "C" void* notice_ptr();
extern "C" unsigned char* codes_ptr();
extern "C" void ring(int,int,int,float);
extern "C" void* stream_handle(){return stream;}
static double wall_us(){return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static double cpu_us(){timespec ts;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts);return ts.tv_sec*1e6+ts.tv_nsec/1e3;}
static long voluntary(){struct rusage u;getrusage(RUSAGE_THREAD,&u);return u.ru_nvcsw;}
static void epilogue(const Returned* ret,const float* sw,const float* bias){
    for(int j=0;j<2048;j+=4){
        const auto total=vcvtq_f32_s32(vld1q_s32(ret->sums+j));
        const auto scale=vmulq_n_f32(vld1q_f32(sw+j),ret->hidden_scale);
        auto v=vaddq_f32(vmulq_f32(total,scale),vld1q_f32(bias+j));
        vst1q_f32(host_output+j,vaddq_f32(v,vld1q_f32(host_input+j)));
    }
    normalize_return();
}

extern "C" void row_submit(int);
extern "C" double row_head(int q,int bits,int prearm,int maintain,const float* sw,const float* bias,double* trace){
    const auto t0=std::chrono::steady_clock::now();
    check(cudaMemcpyAsync(host_input,device_input+q*2048,bytes,cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
    const float scale=prepare(host_input,2048,bits,codes_ptr());
    ring(q,bits,0,scale);
    if(maintain){
        pim_cache::clean(doorbell_ptr(),64+2048*bits/8);
        pim_cache::clean_invalidate(reply_ptr(),8196);pim_cache::clean_invalidate(notice_ptr(),64);pim_cache::finish();
    }
    double wall=0,cpu=0;long switches=0;
    if(trace){wall=wall_us();cpu=cpu_us();switches=voluntary();}
    row_submit(prearm);
    if(maintain){
        pim_cache::clean_invalidate(reply_ptr(),8196);pim_cache::clean_invalidate(notice_ptr(),64);pim_cache::finish();
    }
    check_notice();
    if(trace){trace[0]=wall_us()-wall;trace[1]=cpu_us()-cpu;trace[2]=voluntary()-switches;}
    epilogue(static_cast<Returned*>(reply_ptr()),sw,bias);
    check(cudaMemcpyAsync(device_output,host_output,bytes,cudaMemcpyHostToDevice,stream));check(cudaStreamSynchronize(stream));
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
}
