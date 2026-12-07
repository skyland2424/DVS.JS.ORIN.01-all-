#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr int words=2049;
struct alignas(64) Doorbell {
    uint32_t seq, query, bytes, scale_bits, ns, ready;
    uint8_t pad[40];
    uint8_t codes[2048];
};
struct alignas(64) Notice {
    uint32_t seq, mismatch, armed;
    uint64_t device_ns;
};
Doorbell *host_cmd,*gpu_cmd;
Notice *host_done,*gpu_done;
unsigned *host_reply,*gpu_reply;
cudaEvent_t event;
cudaStream_t prearmed_stream;
unsigned serial;
unsigned *bank[2],*scales[2];
uint8_t *inputs[2];
void ok(cudaError_t e){if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));abort();}}
template<class T> void mapped(T*& h,T*& d,size_t n){
    ok(cudaHostAlloc((void**)&h,n,cudaHostAllocMapped));ok(cudaHostGetDevicePointer((void**)&d,h,0));
}
template<class T> void upload(T*& d,const void* h,size_t n){ok(cudaMalloc((void**)&d,n));ok(cudaMemcpy(d,h,n,cudaMemcpyHostToDevice));}
__device__ __forceinline__ uint64_t global_ns(){uint64_t v;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));return v;}
__device__ __forceinline__ unsigned sys_load(const uint32_t* addr){
    unsigned out;asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(out) : "l"(addr) : "memory");return out;
}
__device__ __forceinline__ void sys_store(uint32_t* addr,unsigned val){
    asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(addr),"r"(val) : "memory");
}
}
extern "C" int controller_setup(int count,const void* r8,const void* x8,const void* s8,
                               const void* r4,const void* x4,const void* s4) {
    int dev;
    cudaDeviceProp prop;
    ok(cudaGetDevice(&dev));
    ok(cudaGetDeviceProperties(&prop, dev));
    if (prop.major != 8 || prop.minor != 7 || prop.multiProcessorCount < 8) {
        fprintf(stderr, "This prearmed eight-block experiment requires an Orin GPU with at least eight SMs.\n");
        std::abort();
    }
    mapped(host_cmd,gpu_cmd,sizeof(Doorbell));mapped(host_done,gpu_done,sizeof(Notice));mapped(host_reply,gpu_reply,8256);
    ok(cudaStreamCreateWithFlags(&prearmed_stream,cudaStreamNonBlocking));
    ok(cudaEventCreateWithFlags(&event,cudaEventBlockingSync|cudaEventDisableTiming));
    unsigned ctx_flags=0;ok(cudaGetDeviceFlags(&ctx_flags));
    for(int i=0;i<2;i++){
        upload(bank[i],i?r4:r8,size_t(count)*words*4);
        upload(inputs[i],i?x4:x8,size_t(count)*(i?1024:2048));
        upload(scales[i],i?s4:s8,size_t(count)*4);
    }
    return ctx_flags;
}
extern "C" void controller_finish(){
    for(int i=0;i<2;i++){ok(cudaFree(bank[i]));ok(cudaFree(inputs[i]));ok(cudaFree(scales[i]));}
    ok(cudaStreamDestroy(prearmed_stream));ok(cudaEventDestroy(event));ok(cudaFreeHost(host_cmd));ok(cudaFreeHost(host_reply));ok(cudaFreeHost(host_done));
}
extern "C" void controller_prep(int ack,const void* expected){
    if(ack)memcpy(host_reply,expected,words*4);else memset(host_reply,0xa5,words*4);
    host_done->seq=0;host_done->mismatch=0xffffffff;host_done->armed=0;
    __atomic_store_n(&host_cmd->ready,0,__ATOMIC_RELEASE);
}
extern "C" unsigned char* codes_ptr(){return host_cmd->codes;}
extern "C" void* doorbell_ptr(){return host_cmd;}
extern "C" void* reply_ptr(){return host_reply;}
extern "C" void* notice_ptr(){return host_done;}
extern "C" uint64_t on_device_ns(){return host_done->device_ns;}
extern "C" void ring(int q,int bits,int ns,float scale){
    host_cmd->seq=++serial;host_cmd->query=q;host_cmd->bytes=2048*bits/8;
    memcpy(&host_cmd->scale_bits,&scale,4);host_cmd->ns=ns;
}

extern "C" void check_notice(){
    if(host_done->seq!=serial||host_done->mismatch){fprintf(stderr,"invalid seq=%u/%u mismatch=%u\n",host_done->seq,serial,host_done->mismatch);abort();}
}

#include <array>
#include <algorithm>

namespace rowpub {
constexpr unsigned blocks=8, threads=256, rows=blocks*threads;
enum Method { ReadyRow, ReadyBurst, Held, ReferenceBarrier, Immediate, Masked, Count };
struct Plan {
    unsigned arithmetic[rows], issue[rows], completion, scale;
};
struct Coordinator {
    unsigned long long start;
    unsigned finished;
};
struct Trace {
    unsigned arithmetic[rows], issue[rows], finished[blocks], scale;
};
Plan *plans[2][Count];
int *lanes[2];
Coordinator *control;
Trace *audit;
unsigned *armed_host,*armed_device;
cudaGraphExec_t graphs[2][Count][2];
unsigned active_mode = 0, active_precision = 0;

__device__ __forceinline__ unsigned long long gpu_start(const unsigned long long* address) {
    unsigned long long t;
    asm volatile("ld.acquire.gpu.global.u64 %0,[%1];" : "=l"(t) : "l"(address) : "memory");
    return t;
}
__device__ __forceinline__ void await(unsigned long long t) {
    while(global_ns()<t) {}
}
__device__ __forceinline__ unsigned sum_lanes(int4 a,int4 b) {
    unsigned v;
    // Volatile arithmetic is sequenced after the availability check.
    asm volatile("{add.u32 %0,%1,%2; add.u32 %0,%0,%3; add.u32 %0,%0,%4; "
                 "add.u32 %0,%0,%5; add.u32 %0,%0,%6; add.u32 %0,%0,%7; add.u32 %0,%0,%8;}"
                 : "=&r"(v) : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),
                               "r"(b.x),"r"(b.y),"r"(b.z),"r"(b.w) : "memory");
    return v;
}
__device__ __forceinline__ void write_word(unsigned* dst,unsigned value) {
    asm volatile("st.global.u32 [%0],%1;" :: "l"(dst),"r"(value) : "memory");
}
template<bool tracing>
__global__ void publish(const Doorbell* request, Notice* done,const uint8_t* expected_codes,
                        const unsigned* expected_scale,const unsigned* previous_return,
                        const int* source,unsigned* output,const Plan* plan,Coordinator* state,
                        unsigned* armed,Trace* log,unsigned method,bool prearm) {
    const unsigned t=threadIdx.x, block=blockIdx.x, row=block*threads+t;
    __shared__ unsigned long long anchor;
    if(t==0) {
        if(prearm) sys_store(armed+block,1);
        if(block==0) {
            if(prearm) while(!sys_load(&request->ready)) __nanosleep(32);
            anchor=global_ns();
            asm volatile("st.release.gpu.global.u64 [%0],%1;" :: "l"(&state->start),"l"(anchor) : "memory");
        } else {
            unsigned long long seen;
            do { seen=gpu_start(&state->start); } while(!seen);
            anchor=seen;
        }
    }
    __syncthreads();
    const unsigned q=request->query,n=request->bytes;
    if(t<threads) {
        // Real lane data represents MAC results from the modeled device. GPU
        // row reductions are gated; the device never reads final golden sums.
        unsigned mismatch=0;
        if(row<n) mismatch=request->codes[row]^expected_codes[q*n+row];
        if(!row) mismatch|=request->scale_bits^expected_scale[q];
        if(mismatch) atomicOr_system(&done->mismatch,mismatch);
        const int4 *src=reinterpret_cast<const int4*>(source+(size_t(q)*rows+row)*8);
        const int4 a=src[0], b=src[1];
        const unsigned ready=plan->arithmetic[row],issue=plan->issue[row];
        await(anchor+ready);
        const unsigned sum=sum_lanes(a,b);
        if(tracing) log->arithmetic[row]=global_ns()-anchor;
        if(method!=ReadyRow && method!=Immediate) await(anchor+issue);
        if(tracing) log->issue[row]=global_ns()-anchor;
        write_word(output+row,sum);
    } else if(t==threads && !block) {
        // A separate warp handles the hidden scale without delaying any row.
        await(anchor+plan->scale);
        if(tracing) log->scale=global_ns()-anchor;
        write_word(output+rows,previous_return[q*(rows+1)+rows]);
    }
    // All stores retire to the system before the single completion/event. No
    // per-row or per-burst interrupts or host polling occur.
    __syncthreads();
    __threadfence_system();
    __syncthreads();
    if(!t) {
        if(tracing) log->finished[block]=global_ns()-anchor;
        const bool last=atomicAdd(&state->finished,1)==gridDim.x-1;
        if(last) {
            await(anchor+plan->completion);
            done->seq=request->seq;
            if(tracing) done->device_ns=global_ns()-anchor;
            __threadfence_system();
        }
    }
}
void create_graph(int p,int method,bool prearm,bool tracing) {
    cudaGraph_t g;
    ok(cudaStreamBeginCapture(prearmed_stream,cudaStreamCaptureModeThreadLocal));
    if(tracing) publish<true><<<blocks,threads+32,0,prearmed_stream>>>(gpu_cmd,gpu_done,inputs[p],scales[p],bank[p],
            lanes[p],gpu_reply,plans[p][method],control,armed_device,audit,method,prearm);
    else publish<false><<<blocks,threads+32,0,prearmed_stream>>>(gpu_cmd,gpu_done,inputs[p],scales[p],bank[p],
            lanes[p],gpu_reply,plans[p][method],control,armed_device,audit,method,prearm);
    ok(cudaGetLastError());ok(cudaEventRecordWithFlags(event,prearmed_stream,cudaEventRecordExternal));
    ok(cudaStreamEndCapture(prearmed_stream,&g));
    ok(cudaGraphInstantiate(&graphs[p][method][prearm],g,0));ok(cudaGraphDestroy(g));
}
}
extern "C" void row_setup(int n,const int* a,const int* b) {
    using namespace rowpub;
    upload(lanes[0],a,size_t(n)*rows*8*4);upload(lanes[1],b,size_t(n)*rows*8*4);
    ok(cudaMalloc((void**)&control,sizeof(Coordinator)));ok(cudaMalloc((void**)&audit,sizeof(Trace)));
    mapped(armed_host,armed_device,64);
}
extern "C" void row_plan(int bits,int mode,const rowpub::Plan* plan,int tracing) {
    using namespace rowpub;const int p=bits==4;
    upload(plans[p][mode],plan,sizeof(Plan));
    for(int pre=0;pre<2;pre++)create_graph(p,mode,pre,tracing);
}
extern "C" void row_prep(int bits,int method,int prearm) {
    using namespace rowpub;
    controller_prep(0,nullptr);
    host_done->mismatch=0;
    std::fill_n(armed_host,blocks,0);
    active_mode=method;active_precision=bits==4;
    ok(cudaMemsetAsync(control,0,sizeof(Coordinator),prearmed_stream));
    if(prearm) {
        ok(cudaGraphLaunch(graphs[active_precision][method][1],prearmed_stream));
        for(unsigned k=0;k<blocks;k++) {
            unsigned long long spins=0;
            while(!__atomic_load_n(armed_host+k,__ATOMIC_ACQUIRE))
                if(++spins>1000000000ull){std::fprintf(stderr,"standby block not ready\n");std::abort();}
        }
    } else ok(cudaStreamSynchronize(prearmed_stream));
}
extern "C" void row_submit(int prearm) {
    using namespace rowpub;
    if(prearm)__atomic_store_n(&host_cmd->ready,serial,__ATOMIC_RELEASE);
    else ok(cudaGraphLaunch(graphs[active_precision][active_mode][0],prearmed_stream));
    ok(cudaEventSynchronize(event));
}
extern "C" void row_trace(rowpub::Trace* log){ok(cudaMemcpy(log,rowpub::audit,sizeof(*log),cudaMemcpyDeviceToHost));}
extern "C" void row_finish() {
    using namespace rowpub;
    for(int p=0;p<2;p++){
        for(int m=0;m<Count;m++) {
            for(auto g:graphs[p][m]) if(g)ok(cudaGraphExecDestroy(g));
            if(plans[p][m])ok(cudaFree(plans[p][m]));
        }
        ok(cudaFree(lanes[p]));
    }
    ok(cudaFree(control));ok(cudaFree(audit));ok(cudaFreeHost(armed_host));
}
