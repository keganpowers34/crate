// fastmem micro-costs on the runner: what a window's first touch is made of.
// cc -O2 -o fmbench fmbench.c && ./fmbench
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#define PAGE 4096UL
#define WIN (1UL << 39)
static int fd;
static char *win;
static volatile int mode; // 0: skip the load, 1: map the page and retry

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

static void reserve(char *at, size_t len) {
    if (mmap(at, len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) == MAP_FAILED) abort();
}

static void map(char *at, size_t off, int extra) {
    if (mmap(at, PAGE, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED | extra, fd, off) == MAP_FAILED) abort();
}

static void on_segv(int sig, siginfo_t *si, void *uc_) {
    ucontext_t *uc = uc_;
    if (mode == 0) {
        uc->uc_mcontext.pc += 4;
    } else {
        char *a = (char *)((uintptr_t)si->si_addr & ~(PAGE - 1));
        map(a, (a - win) % (64 << 20), 0);
    }
}

static uint64_t load(char *p) {
    uint64_t v;
    __asm__ volatile("ldr %0, [%1]" : "=r"(v) : "r"(p) : "memory");
    return v;
}

int main(void) {
    fd = memfd_create("ram", 0);
    ftruncate(fd, 64 << 20);
    char *ram = mmap(0, 64 << 20, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    memset(ram, 1, 64 << 20);
    win = mmap(0, WIN + (2 << 20), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    stack_t st = {.ss_sp = malloc(1 << 16), .ss_size = 1 << 16};
    sigaltstack(&st, 0);
    struct sigaction sa = {0};
    sa.sa_sigaction = on_segv;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigaction(SIGSEGV, &sa, 0);
    int n = 20000;
    double t;

    mode = 0;
    t = now();
    for (int i = 0; i < n; i++) load(win + 0x1000);
    printf("signal round trip (skip)        %7.0f ns\n", (now() - t) / n);

    // map + first touch, then unmap, 16384 distinct pages (spread like guest pages)
    for (int pop = 0; pop < 2; pop++) {
        double tm = 0, tt = 0, tu = 0;
        for (int i = 0; i < n; i++) {
            char *a = win + ((uint64_t)(i * 7919) % 100000) * PAGE;
            size_t off = ((size_t)(i * 104729) % 16384) * PAGE;
            t = now(); map(a, off, pop ? MAP_POPULATE : 0); tm += now() - t;
            t = now(); load(a); tt += now() - t;
            t = now(); reserve(a, PAGE); tu += now() - t;
        }
        printf("%s map %5.0f ns, first touch %5.0f ns, unmap %5.0f ns\n", pop ? "POPULATE" : "plain   ", tm / n, tt / n, tu / n);
    }

    // signal + map in the handler + retry (the fastmem first touch, minus the guest walk)
    mode = 1;
    double tf = 0, tu = 0;
    for (int i = 0; i < n; i++) {
        char *a = win + ((uint64_t)(i * 7919) % 100000) * PAGE;
        t = now(); load(a); tf += now() - t;
        t = now(); reserve(a, PAGE); tu += now() - t;
    }
    printf("fault -> map -> retry           %7.0f ns (unmap %5.0f)\n", tf / n, tu / n);

    // clearing a window holding k scattered pages: one reserve of the whole window
    for (int k = 16; k <= 4096; k *= 4) {
        int reps = 50;
        double tc = 0;
        for (int r = 0; r < reps; r++) {
            for (int i = 0; i < k; i++) map(win + ((uint64_t)(i * 7919 + r) % 1000000) * 2 * PAGE, (size_t)i % 16384 * PAGE, MAP_POPULATE);
            t = now(); reserve(win, WIN); tc += now() - t;
        }
        printf("clear window with %4d pages    %7.0f us  (%.0f ns/page)\n", k, tc / reps / 1000, tc / reps / k);
    }
    // per-page map cost with many mappings already present
    for (int i = 0; i < 30000; i++) map(win + (uint64_t)i * 2 * PAGE, (size_t)i % 16384 * PAGE, 0);
    t = now();
    for (int i = 0; i < n; i++) { char *a = win + (1UL << 36) + (uint64_t)i * 2 * PAGE; map(a, (size_t)i % 16384 * PAGE, 0); }
    printf("map with 30k mappings present   %7.0f ns\n", (now() - t) / n);
    reserve(win, WIN);
    // a window switch costs nothing; for comparison, a getpid syscall
    t = now();
    for (int i = 0; i < n; i++) getppid();
    printf("syscall (getppid)               %7.0f ns\n", (now() - t) / n);
    return 0;
}
