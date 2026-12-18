// guardalloc: a debugging allocator that catches out-of-bounds accesses and
// uses after free in the Mojo code of am3_mojo (macOS on Apple silicon).
//
// All heap memory of Mojo code goes through two functions of the Mojo runtime
// (libKGENCompilerRTShared.dylib): KGEN_CompilerRT_AlignedAlloc and
// KGEN_CompilerRT_AlignedFree. So it is enough that this library replaces
// these two (dyld interposing).
//
// Build:  make guardalloc   (build/guardalloc.dylib)
// Use:    DYLD_INSERT_LIBRARIES=build/guardalloc.dylib .venv/bin/python SCRIPT
// for example
//   DYLD_INSERT_LIBRARIES=build/guardalloc.dylib .venv/bin/python \
//       tests/support/reuse_runner.py --impl mojo --setup leptohadronic \
//       --mode no_clear --out /tmp/no_clear.npz
//
// Limits:
// * Start the Python of .venv directly. macOS removes the DYLD_* variables when
//   it starts a program of the system (/bin/sh, make, /usr/bin/python3). So
//   everything that such a program starts runs without this library. The
//   processes that Python itself starts keep the library.
// * Python's faulthandler (PYTHONFAULTHANDLER, -X faulthandler, and pytest in
//   its own process) replaces the signal handler of this library. Then the
//   library gets only the signal that faulthandler sends on. This signal has
//   no address, so the library cannot name the block.
// * A process runs several times slower, and each live block takes at least
//   two pages (32 KB).
// * The library sees only the memory of Mojo code, not that of Python or
//   NumPy. It does not catch a read before the start of a block.
//
// Settings (environment variables):
//   GUARDALLOC_QUARANTINE  the number of freed blocks kept inaccessible
//                          (default 65536)
//   GUARDALLOC_FILL=1      fill new blocks with the byte 0xFF (a NaN in every
//                          Float64) instead of zeros. A read of memory that
//                          the code never wrote then shows as NaN in the
//                          results.
#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ucontext.h>
#include <unistd.h>

void *KGEN_CompilerRT_AlignedAlloc(size_t align, size_t size);
void KGEN_CompilerRT_AlignedFree(void *p);

#define PATTERN 0xA5
// A block starts at a multiple of 8 bytes, so a Float64 array ends at the
// guard page.
#define MIN_ALIGN 8
#define BEFORE 32

typedef struct {
    char *base;
    size_t total;
    size_t size;
    char *user;
} block_t;

static size_t pg;
static size_t qcap = 65536;
static int fill;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;

#define HBITS 20
#define HSIZE ((size_t)1 << HBITS)
static block_t *live;
static size_t n_live, max_live, n_alloc, n_free, n_foreign;

static block_t *quar;
static size_t q_next, q_count;

static struct sigaction old_segv, old_bus;

static size_t home(const char *p) {
    return (size_t)(((uintptr_t)p >> 3) * 0x9E3779B97F4A7C15ULL >>
                    (64 - HBITS));
}

static void table_put(block_t b) {
    size_t i = home(b.user);
    while (live[i].user) i = (i + 1) & (HSIZE - 1);
    live[i] = b;
}

static long table_find(const char *p) {
    for (size_t i = home(p); live[i].user; i = (i + 1) & (HSIZE - 1))
        if (live[i].user == p) return (long)i;
    return -1;
}

// The table has no deleted markers, because they fill the table in a long run.
// So the blocks after slot i in its probe run move back where needed, and a
// search never stops at the emptied slot.
static void table_remove(size_t i) {
    for (size_t j = i;;) {
        j = (j + 1) & (HSIZE - 1);
        if (!live[j].user) break;
        size_t k = home(live[j].user);
        int stays = i <= j ? (i < k && k <= j) : (i < k || k <= j);
        if (!stays) {
            live[i] = live[j];
            i = j;
        }
    }
    live[i].user = NULL;
}

static void say(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n > 0)
        write(2, buf, (size_t)n < sizeof buf ? (size_t)n : sizeof buf - 1);
}

static void report_address(uintptr_t a) {
    for (size_t i = 0; i < HSIZE; i++) {
        block_t *b = &live[i];
        if (b->user && a >= (uintptr_t)b->base &&
            a < (uintptr_t)b->base + b->total) {
            long off = (long)(a - (uintptr_t)b->user);
            say("guardalloc: the address %#lx is in the LIVE block %p of %zu "
                "bytes, at byte %ld (%s)\n",
                (unsigned long)a, (void *)b->user, b->size, off,
                off >= (long)b->size ? "PAST ITS END"
                : off < 0            ? "BEFORE ITS START"
                                     : "inside it");
            return;
        }
    }
    for (size_t k = 0; k < q_count; k++) {
        block_t *b = &quar[(q_next + qcap - 1 - k) % qcap];
        if (a >= (uintptr_t)b->base && a < (uintptr_t)b->base + b->total) {
            say("guardalloc: the address %#lx is in the FREED block %p of %zu "
                "bytes, at byte %ld (use after free; %zu other blocks were "
                "freed since)\n",
                (unsigned long)a, (void *)b->user, b->size,
                (long)(a - (uintptr_t)b->user), k);
            return;
        }
    }
    say("guardalloc: the address %#lx is in no block of guardalloc\n",
        (unsigned long)a);
}

// Several threads can fault at once. With this lock, each prints its lines
// together.
static volatile int reporting;

static void on_fault(int sig, siginfo_t *si, void *ctx) {
    while (__atomic_exchange_n(&reporting, 1, __ATOMIC_ACQUIRE)) {
    }
    uintptr_t pc = (uintptr_t)((ucontext_t *)ctx)->uc_mcontext->__ss.__pc;
    Dl_info di;
    if (dladdr((void *)pc, &di) && di.dli_fbase)
        say("guardalloc: signal %d at pc %#lx = %s + %#lx "
            "(offset %#lx in %s)\n",
            sig, (unsigned long)pc, di.dli_sname ? di.dli_sname : "?",
            (unsigned long)(pc - (uintptr_t)(di.dli_saddr ? di.dli_saddr
                                                          : di.dli_fbase)),
            (unsigned long)(pc - (uintptr_t)di.dli_fbase), di.dli_fname);
    else
        say("guardalloc: signal %d at pc %#lx\n", sig, (unsigned long)pc);
    if (si->si_addr)
        report_address((uintptr_t)si->si_addr);
    else
        say("guardalloc: the signal has no address: a null pointer, or a "
            "signal that another handler (Python's faulthandler?) sent on "
            "after it took the fault\n");
    // The previous handler takes the signal when the instruction runs again.
    sigaction(sig, sig == SIGBUS ? &old_bus : &old_segv, NULL);
    __atomic_store_n(&reporting, 0, __ATOMIC_RELEASE);
}

__attribute__((constructor)) static void init(void) {
    pg = (size_t)getpagesize();
    const char *e = getenv("GUARDALLOC_QUARANTINE");
    if (e) qcap = (size_t)strtoull(e, NULL, 10);
    if (qcap < 1) qcap = 1;
    e = getenv("GUARDALLOC_FILL");
    fill = e && *e == '1';
    live = mmap(NULL, HSIZE * sizeof *live, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON, -1, 0);
    quar = mmap(NULL, qcap * sizeof *quar, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON, -1, 0);
    if (live == MAP_FAILED || quar == MAP_FAILED) {
        perror("guardalloc: mmap");
        abort();
    }
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, &old_segv);
    sigaction(SIGBUS, &sa, &old_bus);
    fprintf(stderr,
            "guardalloc: on (page %zu bytes, quarantine %zu blocks, new "
            "blocks filled with %s)\n",
            pg, qcap, fill ? "0xFF" : "zeros");
}

__attribute__((destructor)) static void fini(void) {
    fprintf(stderr,
            "guardalloc: %zu allocations, %zu frees (and %zu of memory it "
            "did not allocate), %zu blocks live at exit, at most %zu\n",
            n_alloc, n_free, n_foreign, n_live, max_live);
}

static void *g_alloc(size_t align, size_t size) {
    if (align == 0) align = 16;  // The Mojo runtime does the same.
    if (align < MIN_ALIGN) align = MIN_ALIGN;
    if (size == 0) size = 1;
    size_t data = (size + align - 1 + BEFORE + pg - 1) / pg * pg;
    size_t total = data + pg;
    char *base = mmap(NULL, total, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED) {
        perror("guardalloc: mmap");
        abort();
    }
    char *guard = base + data;
    if (mprotect(guard, pg, PROT_NONE)) {
        perror("guardalloc: mprotect");
        abort();
    }
    char *user = (char *)(((uintptr_t)guard - size) / align * align);
    memset(base, PATTERN, (size_t)(user - base));
    memset(user + size, PATTERN, (size_t)(guard - (user + size)));
    if (fill) memset(user, 0xFF, size);
    pthread_mutex_lock(&mu);
    if (n_live >= HSIZE / 2) {
        fprintf(stderr, "guardalloc: more than %zu live blocks\n", HSIZE / 2);
        abort();
    }
    table_put((block_t){base, total, size, user});
    n_alloc++;
    if (++n_live > max_live) max_live = n_live;
    pthread_mutex_unlock(&mu);
    return user;
}

static void g_free(void *p) {
    if (!p) return;
    pthread_mutex_lock(&mu);
    long i = table_find(p);
    if (i < 0) {
        n_foreign++;
        pthread_mutex_unlock(&mu);
        // dyld does not replace the calls from this library itself, so this
        // call goes to the original.
        KGEN_CompilerRT_AlignedFree(p);
        return;
    }
    block_t b = live[i];
    table_remove((size_t)i);
    n_live--;
    n_free++;
    pthread_mutex_unlock(&mu);
    for (char *c = b.base; c < b.user; c++)
        if ((unsigned char)*c != PATTERN) {
            fprintf(stderr,
                    "guardalloc: block %p of %zu bytes: written %ld bytes "
                    "BEFORE ITS START\n",
                    (void *)b.user, b.size, (long)(b.user - c));
            abort();
        }
    char *guard = b.base + b.total - pg;
    for (char *c = b.user + b.size; c < guard; c++)
        if ((unsigned char)*c != PATTERN) {
            fprintf(stderr,
                    "guardalloc: block %p of %zu bytes: written at byte %ld, "
                    "PAST ITS END\n",
                    (void *)b.user, b.size, (long)(c - b.user));
            abort();
        }
    // The freed block stays inaccessible, so a read or a write after the
    // free stops the process.
    if (mmap(b.base, b.total, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANON,
             -1, 0) == MAP_FAILED) {
        perror("guardalloc: mmap");
        abort();
    }
    pthread_mutex_lock(&mu);
    if (q_count == qcap) {
        munmap(quar[q_next].base, quar[q_next].total);
        q_count--;
    }
    quar[q_next] = b;
    q_next = (q_next + 1) % qcap;
    q_count++;
    pthread_mutex_unlock(&mu);
}

#define INTERPOSE(replacement, replacee)                                       \
    __attribute__((used)) static struct {                                      \
        const void *new_function;                                              \
        const void *old_function;                                              \
    } interpose_##replacee                                                     \
        __attribute__((section("__DATA,__interpose"))) = {                     \
            (const void *)&replacement, (const void *)&replacee};
INTERPOSE(g_alloc, KGEN_CompilerRT_AlignedAlloc)
INTERPOSE(g_free, KGEN_CompilerRT_AlignedFree)
