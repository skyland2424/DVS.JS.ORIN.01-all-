// Intrusive, bounded glibc-only instrumentation for the standalone CPU replay.
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

extern void *__libc_malloc(size_t);
extern void *__libc_calloc(size_t,size_t);
extern void *__libc_realloc(void *,size_t);
extern void __libc_free(void *);
extern void *__libc_memalign(size_t,size_t);

enum { N = 1 << 16 };
typedef struct { uintptr_t ptr; size_t bytes; } Slot;
typedef struct { uint64_t requests, requested_bytes, live, peak, overflow; } Stats;
static Slot slots[N];
static Stats stats;
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int enabled;

static size_t hash(uintptr_t p) { return ((p >> 4) * UINT64_C(11400714819323198485)) >> 48; }
static void add(void *p, size_t n) {
    if (!p) return;
    uintptr_t key=(uintptr_t)p;
    size_t index=hash(key), first=N;
    for (size_t j=0;j<N;j++,index=(index+1)%N) {
        if (slots[index].ptr==1 && first==N) first=index;
        if (slots[index].ptr==0) { if (first==N) first=index; break; }
        if (slots[index].ptr==key) { stats.overflow++; return; }
    }
    if(first==N) { stats.overflow++; return; }
    slots[first]=(Slot){key,n};
    stats.requests++; stats.requested_bytes+=n; stats.live+=n;
    if(stats.live>stats.peak) stats.peak=stats.live;
}
static void drop(void *p) {
    if(!p) return;
    uintptr_t key=(uintptr_t)p; size_t index=hash(key);
    for(size_t j=0;j<N;j++,index=(index+1)%N) {
        if(!slots[index].ptr) return;
        if(slots[index].ptr==key) {
            stats.live-=slots[index].bytes; slots[index]=(Slot){1,0}; return;
        }
    }
}
static void report_alloc(void *p,size_t n) {
    if(!atomic_load_explicit(&enabled,memory_order_relaxed))return;
    pthread_mutex_lock(&mutex);
    if(enabled) add(p,n);
    pthread_mutex_unlock(&mutex);
}
void *malloc(size_t n) { void *p=__libc_malloc(n);report_alloc(p,n);return p; }
void *calloc(size_t n,size_t unit){ void *p=__libc_calloc(n,unit);report_alloc(p,n*unit);return p; }
void free(void *p) {
    if(atomic_load_explicit(&enabled,memory_order_relaxed)){
        pthread_mutex_lock(&mutex);if(enabled)drop(p);pthread_mutex_unlock(&mutex);
    }
    __libc_free(p);
}
void *realloc(void *old,size_t n) {
    if(!atomic_load_explicit(&enabled,memory_order_relaxed)) return __libc_realloc(old,n);
    pthread_mutex_lock(&mutex);
    void *p=__libc_realloc(old,n);
    if(enabled && (p || n==0)) { drop(old);add(p,n); }
    pthread_mutex_unlock(&mutex);return p;
}
void *memalign(size_t alignment,size_t size) {
    void *p=__libc_memalign(alignment,size);report_alloc(p,size);return p;
}
void *aligned_alloc(size_t alignment,size_t size) {
    if(!alignment || (alignment & (alignment-1))){errno=EINVAL;return NULL;}
    return memalign(alignment,size);
}
int posix_memalign(void **out,size_t alignment,size_t size) {
    if(alignment<sizeof(void*) || (alignment & (alignment-1)))return EINVAL;
    const int old_errno=errno;
    void *p=memalign(alignment,size);errno=old_errno;
    if(!p)return ENOMEM;
    *out=p;return 0;
}
void frontend_counter_begin(void){
    pthread_mutex_lock(&mutex);memset(slots,0,sizeof(slots));memset(&stats,0,sizeof(stats));
    enabled=1;pthread_mutex_unlock(&mutex);
}
void frontend_counter_end(Stats *dst){
    pthread_mutex_lock(&mutex);enabled=0;*dst=stats;pthread_mutex_unlock(&mutex);
}
int frontend_counter_selftest(void) {
    Stats out;
    frontend_counter_begin();
    void *a=malloc(1100), *b=calloc(10,250);
    free(a); b=realloc(b,3200);
    void *c=NULL;int rc=posix_memalign(&c,64,700);
    free(b);free(c);frontend_counter_end(&out);
    return rc==0 && out.requests==4 && out.requested_bytes==7500 && out.peak==3900 && out.live==0 && out.overflow==0;
}
