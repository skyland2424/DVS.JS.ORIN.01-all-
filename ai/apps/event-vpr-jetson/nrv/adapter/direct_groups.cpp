// Direct SDK groups -> 10-plane NRV EventCV-compatible MCTS, fixed 50 ms contract.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <openssl/evp.h>
#include <stdexcept>
#include <vector>

namespace {
constexpr std::size_t width=320, height=240, pixels=width*height, channels=10;
constexpr std::size_t group_limit=250000, frame_limit=4096, row_batch=256;
using Clock=std::chrono::steady_clock;
uint64_t ns() {return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();}
struct Frame {
    const uint8_t *bytes;
    uint64_t size;
    int64_t time_us;
};
struct Pixel {
    uint32_t count=0;
    int32_t latest[2]={-1,-1};
};
struct Summary {
    uint64_t events, survivors, active, hot, active_polarities, retained_polarities, nonzero;
    int64_t anchor_us;
    double mean, variance, threshold;
    uint64_t init_ns, scan_ns, hash_ns, filter_ns, emit_ns, scratch_bytes, row_staging_bytes;
    uint8_t digest[32];
};
static_assert(sizeof(Pixel)==12 && std::endian::native==std::endian::little);

void generate(const Frame *frames,std::size_t n,float *tensor,Summary &s,int32_t *debug) {
    const auto begin=ns();
    std::vector<Pixel> state(pixels);
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> hash(EVP_MD_CTX_new(),&EVP_MD_CTX_free);
    if(!hash || !EVP_DigestInit_ex(hash.get(),EVP_sha256(),nullptr))throw std::runtime_error("SHA-256 initialization failed");
    std::array<std::array<int64_t,4>,row_batch> rows;
    std::size_t buffered=0;
    auto flush=[&](){
        if(!buffered)return;
        auto before=ns();
        if(!EVP_DigestUpdate(hash.get(),rows.data(),buffered*sizeof(rows[0])))throw std::runtime_error("SHA-256 update failed");
        s.hash_ns+=ns()-before;
        buffered=0;
    };
    const auto scan=ns();
    s.init_ns=scan-begin;
    std::size_t groups=0;
    for(std::size_t f=0;f<n;++f){
        const auto &frame=frames[f];
        if(frame.size%6 || frame.size/6>960*90*2 || (!frame.bytes && frame.size))
            throw std::invalid_argument("Malformed frame length");
        if(frame.time_us<0 || frame.time_us>=50000)
            throw std::invalid_argument("Frame timestamp outside the half-open 50 ms evidence interval");
        groups+=frame.size/6;
        if(groups>group_limit)throw std::invalid_argument("Window group bound exceeded");
        for(std::size_t i=0;i<frame.size;i+=6){
            const auto *g=frame.bytes+i;
            unsigned x=unsigned(g[0])|(unsigned(g[1])<<8);
            unsigned y=unsigned(g[2])|(unsigned(g[3])<<8);
            unsigned mask=g[4], pol=g[5];
            if(x>=960 || y>=720 || y%8 || pol>1)throw std::invalid_argument("Malformed NRV event coordinates or polarity");
            const unsigned rx=x/3, positive=pol==0;
            while(mask){
                const unsigned bit=std::countr_zero(mask);
                mask&=mask-1;
                const unsigned ry=(y+bit)/3;
                auto &p=state[ry*width+rx];
                if(!p.count)++s.active;
                ++p.count; ++s.events;
                auto &latest=p.latest[positive];
                if(latest<0)++s.active_polarities;
                latest=std::max(latest,static_cast<int32_t>(frame.time_us));
                // Stream the exact original XYTP digest in row order without allocating an event table.
                rows[buffered++]={rx,ry,frame.time_us,positive};
                if(buffered==rows.size())flush();
            }
        }
    }
    flush();
    unsigned digest_len=0;
    if(!EVP_DigestFinal_ex(hash.get(),s.digest,&digest_len) || digest_len!=sizeof(s.digest))
        throw std::runtime_error("SHA-256 finalization failed");
    const auto filter=ns();
    s.scan_ns=filter-scan;
    s.anchor_us=-1;
    if(s.active){
        s.mean=static_cast<double>(s.events)/s.active;
        double square_sum=0;
        // Row-major, binary64 population variance; use the reference accumulation order.
        for(const auto &p:state)if(p.count){
            const double delta=static_cast<double>(p.count)-s.mean;
            square_sum+=delta*delta;
        }
        s.variance=square_sum/s.active;
        s.threshold=s.mean+3.*std::sqrt(s.variance);
        for(const auto &p:state)if(p.count){
            if(p.count>s.threshold){++s.hot;continue;}
            s.survivors+=p.count;
            for(int32_t t:p.latest)if(t>=0){
                ++s.retained_polarities;
                s.anchor_us=std::max(s.anchor_us,static_cast<int64_t>(t));
            }
        }
    }
    if(debug){
        for(std::size_t j=0;j<pixels;++j){
            debug[j]=state[j].count;
            debug[pixels+j]=state[j].latest[0];
            debug[2*pixels+j]=state[j].latest[1];
            debug[3*pixels+j]=state[j].count>s.threshold;
        }
    }
    const auto emission=ns();
    s.filter_ns=emission-filter;
    std::fill_n(tensor,channels*pixels,0.f);
    // Match EventCV 1.0.3's f64 powf(1/4) and integer powers, f64 ages and division,
    // followed by a single f32 rounding. Each recency channel is monotone in latest t.
    const double r=std::pow(50.,1./4.),r2=r*r;
    const std::array<double,5> ms={1.,r,r2,r2*r,r2*r2};
    if(s.anchor_us>=0){
        for(std::size_t j=0;j<pixels;++j){
            const auto &p=state[j];
            if(!p.count || p.count>s.threshold)continue;
            for(unsigned pol=0;pol<2;++pol){
                if(p.latest[pol]<0)continue;
                const double age=static_cast<double>(s.anchor_us-p.latest[pol])*.001;
                for(std::size_t c=0;c<ms.size();++c)if(age<=ms[c]){
                    float v=static_cast<float>(1.-age/ms[c]);
                    tensor[(pol*5+c)*pixels+j]=v;
                    s.nonzero+=v!=0.f;
                }
            }
        }
    }
    s.emit_ns=ns()-emission;
    s.row_staging_bytes=sizeof(rows);
    s.scratch_bytes=state.size()*sizeof(Pixel)+sizeof(rows);
}
}
extern "C" unsigned direct_groups_abi(){return 1;}
extern "C" size_t direct_groups_summary_size(){return sizeof(Summary);}
extern "C" int direct_groups_mcts(const Frame *frames,size_t n,float *out,size_t floats,
                                 Summary *s,int32_t *debug,size_t debug_elems,char *error,size_t error_size) noexcept {
    try{
        if(!s || !out || floats!=channels*pixels || n>frame_limit || (n && !frames) || (debug ? debug_elems!=4*pixels : debug_elems!=0))throw std::invalid_argument("Invalid direct-group ABI bounds");
        *s={};
        generate(frames,n,out,*s,debug);
        return 0;
    }catch(const std::exception &e){
        if(error_size && error){std::strncpy(error,e.what(),error_size-1);error[error_size-1]='\0';}
        return 1;
    }
}
