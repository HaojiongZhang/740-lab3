#define _GNU_SOURCE
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>

/* Observe the supplied benchmark's completed operations. The original library
 * performs all computation. Only direct calls from llama-bench are recorded.
 * Warmup is excluded because the measured trial starts at memory_clear().
 */
static uint64_t start_ns, prefill_end_ns, decode_start_ns;
static uint64_t token_end_ns[32768];
static unsigned phase, count;
static bool active, saved;
static unsigned completed;
static unsigned expected_tokens;
static void save_trace(void);

__attribute__((constructor))
static void observer_loaded(void) {
    const char *n = getenv("LLM_TRACE_TOKENS");
    expected_tokens = n ? (unsigned)strtoul(n, NULL, 10) : 0;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

static bool from_benchmark(void *caller) {
    Dl_info info;
    bool found = dladdr(caller, &info) && info.dli_fname;
    return found && strstr(info.dli_fname, "llama-bench-impl");
}

void llama_memory_clear(void *memory, bool data) {
    static void (*real_clear)(void *, bool);
    if (!real_clear) real_clear = dlsym(RTLD_NEXT, "llama_memory_clear");
    real_clear(memory, data);
    if (from_benchmark(__builtin_return_address(0))) {
        active = true;
        saved = false;
        phase = count = 0;
        start_ns = prefill_end_ns = decode_start_ns = 0;
    }
}

void llama_set_n_threads(void *ctx, int32_t threads, int32_t batch_threads) {
    static void (*real_set)(void *, int32_t, int32_t);
    if (!real_set) real_set = dlsym(RTLD_NEXT, "llama_set_n_threads");
    real_set(ctx, threads, batch_threads);
    if (active && from_benchmark(__builtin_return_address(0))) {
        ++phase;
        if (phase == 1) start_ns = now_ns();
        if (phase == 2) decode_start_ns = now_ns();
    }
}

void llama_synchronize(void *ctx) {
    static void (*real_sync)(void *);
    if (!real_sync) real_sync = dlsym(RTLD_NEXT, "llama_synchronize");
    real_sync(ctx);
    if (active && from_benchmark(__builtin_return_address(0))) {
        uint64_t ns = now_ns();
        if (phase == 1) prefill_end_ns = ns;
        if (phase == 2 && count < 32768) {
            token_end_ns[count++] = ns;
            if (count == expected_tokens) save_trace();
        }
    }
}

void llama_free(void *ctx) {
    static void (*real_free)(void *);
    if (!real_free) real_free = dlsym(RTLD_NEXT, "llama_free");
    if (active && from_benchmark(__builtin_return_address(0))) save_trace();
    real_free(ctx);
}

static void save_trace(void) {
    const char *path = getenv("LLM_TRACE_FILE");
    if (!path || saved || count != expected_tokens || phase != 2 || !start_ns || !decode_start_ns) return;
    FILE *f = fopen(path, "a");
    if (!f) {
        perror("LLM_TRACE fopen");
        return;
    }
    saved = true; completed++;
    fprintf(f, "{\"start_ns\":%llu,\"prefill_end_ns\":%llu,"
            "\"decode_start_ns\":%llu,\"token_end_ns\":[",
            (unsigned long long)start_ns,
            (unsigned long long)prefill_end_ns,
            (unsigned long long)decode_start_ns);
    for (unsigned i = 0; i < count; ++i)
        fprintf(f, "%s%llu", i ? "," : "", (unsigned long long)token_end_ns[i]);
    fprintf(f, "]}\n");
    fclose(f);
}
