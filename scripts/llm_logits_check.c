#define _GNU_SOURCE
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>

/* Record the first real-prompt next-token distribution before sampling.
 * Comparing later logits after divergent generations would compare different
 * contexts, so only this shared-context vector is retained for backend checks. */
static bool captured;
static unsigned depth;
typedef struct { int32_t id; float logit,p; } token_data;
typedef struct { token_data *data; size_t size; int64_t selected; bool sorted; } token_array;

static void capture(void *ctx,float *p) {
    if(!captured && p) {
        const void *(*model)(void*)=dlsym(RTLD_NEXT,"llama_get_model");
        const void *(*vocab)(const void*)=dlsym(RTLD_NEXT,"llama_model_get_vocab");
        int32_t (*tokens)(const void*)=dlsym(RTLD_NEXT,"llama_vocab_n_tokens");
        const char *path=getenv("LLM_LOGITS_FILE");
        if(model && vocab && tokens && path) {
            int32_t n=tokens(vocab(model(ctx)));
            if(n>0 && n<1000000 && p) {
                FILE *f=fopen(path,"wb");if(f){fwrite(p,sizeof(float),n,f);fclose(f);captured=true;}
            }
        }
    }
}

float *llama_get_logits_ith(void *ctx,int32_t idx) {
    static float *(*real)(void*,int32_t);
    if(!real)real=dlsym(RTLD_NEXT,"llama_get_logits_ith");
    float *p=real(ctx,idx);capture(ctx,p);return p;
}
float *llama_get_logits(void *ctx) {
    static float *(*real)(void*);
    if(!real)real=dlsym(RTLD_NEXT,"llama_get_logits");
    float *p=real(ctx);capture(ctx,p);return p;
}
void llama_sampler_apply(void *sampler,token_array *array) {
    static void (*real)(void*,token_array*);
    if(!real)real=dlsym(RTLD_NEXT,"llama_sampler_apply");
    depth++;real(sampler,array);depth--;
    if(!depth && captured && array->selected>=0 && (uint64_t)array->selected<array->size) {
        const char *path=getenv("LLM_TOKENS_FILE");
        if(path){FILE*f=fopen(path,"a");if(f){fprintf(f,"%d\n",array->data[array->selected].id);fclose(f);}}
    }
}
