// Drive bitnet.cpp (its libllama) with exact token ids, greedy argmax, and print token ids + timings.
//   bitnet_ids MODEL THREADS gen     IDS_FILE N      -> "OUT ids..." + "PREFILL ..." + "DECODE ..."
//   bitnet_ids MODEL THREADS teacher IDS_FILE        -> "ARGMAX a0 a1 ..." (argmax after every input token)
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static int argmax(const float *l, int n) { int b = 0; for (int i = 1; i < n; i++) if (l[i] > l[b]) b = i; return b; }

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage\n"); return 1; }
    const char *model_path = argv[1]; int threads = atoi(argv[2]); std::string mode = argv[3];
    FILE *f = fopen(argv[4], "r"); std::vector<llama_token> ids; int v;
    while (fscanf(f, " %d ,", &v) == 1) ids.push_back(v);
    fclose(f);
    int ngen = argc > 5 ? atoi(argv[5]) : 0;
    int chunk = argc > 6 ? atoi(argv[6]) : 1 << 30;   // prompt chunk size (bitnet.cpp ARM is only correct for 1, 2 or multiples of 8)
    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model *model = llama_load_model_from_file(model_path, mp);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 2048; cp.n_ubatch = 512; cp.n_threads = threads; cp.n_threads_batch = threads;
    llama_context *ctx = llama_new_context_with_model(model, cp);
    const int nv = llama_n_vocab(model);
    int n = (int)ids.size();
    if (mode == "teacher") {
        printf("ARGMAX");
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int a = 0; a < n; a += chunk) {
            int m = n - a < chunk ? n - a : chunk;
            for (int i = 0; i < m; i++) { b.token[i] = ids[a + i]; b.pos[i] = a + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
            b.n_tokens = m;
            if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
            for (int i = 0; i < m; i++) printf(" %d", argmax(llama_get_logits_ith(ctx, i), nv));
        }
        printf("\n");
        return 0;
    }
    // warm-up (not timed)
    {
        llama_batch b = llama_batch_get_one(&ids[0], 1, 0, 0);
        llama_decode(ctx, b); llama_kv_cache_clear(ctx);
    }
    llama_batch b = llama_batch_init(n, 0, 1);
    double t0 = now();
    int next = -1;
    for (int a = 0; a < n; a += chunk) {
        int m = n - a < chunk ? n - a : chunk;
        for (int i = 0; i < m; i++) { b.token[i] = ids[a + i]; b.pos[i] = a + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = (a + i == n - 1); }
        b.n_tokens = m;
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        if (a + m == n) next = argmax(llama_get_logits_ith(ctx, m - 1), nv);
    }
    double t_pre = now() - t0;
    std::vector<int> out; out.push_back(next);
    llama_batch one = llama_batch_init(1, 0, 1);
    double t1 = now();
    for (int k = 1; k < ngen; k++) {
        one.token[0] = next; one.pos[0] = n + k - 1; one.n_seq_id[0] = 1; one.seq_id[0][0] = 0; one.logits[0] = 1; one.n_tokens = 1;
        if (llama_decode(ctx, one)) { fprintf(stderr, "decode failed\n"); return 1; }
        next = argmax(llama_get_logits_ith(ctx, 0), nv);
        out.push_back(next);
    }
    double t_dec = now() - t1;
    printf("OUT"); for (int t : out) printf(" %d", t); printf("\n");
    int nd = ngen > 1 ? ngen - 1 : 1;
    printf("PREFILL %d tokens %.3f ms %.2f tok/s\n", n, t_pre * 1e3, n / t_pre);
    printf("DECODE %d tokens %.3f ms %.2f tok/s (%.3f ms/token)\n", nd, t_dec * 1e3, nd / t_dec, t_dec * 1e3 / nd);
    llama_free(ctx); llama_free_model(model);
    return 0;
}
