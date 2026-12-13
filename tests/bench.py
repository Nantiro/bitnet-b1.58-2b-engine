"""Speed benchmark: our engine vs bitnet.cpp, same Mac, same prompts, same thread count, runs alternated (ours, bitnet,
ours, bitnet, ...), median of N runs. Greedy decoding, 128 generated tokens (= 128 decode steps after the prompt).

Scenarios
  short : prompt text-1 (7 tokens), then 128 decode steps          -> decode tok/s
  long  : prompt long-1 (688 tokens), then 128 decode steps        -> prefill tok/s and decode tok/s
bitnet.cpp is driven through its own library (tools/bitnet_ids.cpp, greedy argmax, -ngl 0, n_ubatch 512).
On ARM bitnet.cpp gives NaN for prompt batches that are not 1, 2 or a multiple of 8, and crashes (segfault) for batches
of 32 or more, so the long prompt runs in chunks of 16 (its fastest working setting) and the 7-token prompt token by
token (as run_inference.py's -b 1). Engines: ours (exact), bitnet (official I2_S file, float16 head),
bitnet_q6k (bitnet.cpp's faster but lossy option: head/embedding quantised to Q6_K with its llama-quantize).

usage: python -I bench.py [--runs 5] [--threads 4] [--ours-extra "..."] [--out results/bench.json]
"""
import argparse, json, os, platform, statistics, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
BN = os.environ.get('BN_BIN', os.path.join(ROOT, 'mac', 'bitnet'))
NTB = os.environ.get('BN_MODEL', os.path.join(ROOT, 'model', 'bitnet2b.ntb'))
BIDS = os.path.join(ROOT, 'build', 'bitnet_ids')
GGUF = os.path.join(ROOT, 'models', 'gguf', 'ggml-model-i2_s-arm.gguf')
GGUF_Q6K = os.path.join(ROOT, 'models', 'gguf', 'ggml-model-i2_s-arm-embq6k.gguf')


def parse(out):
    r = {}
    for l in out.splitlines():
        if l.startswith('OUT'):
            r['tokens'] = [int(x) for x in l.split()[1:]]
        elif l.startswith('PREFILL ') and l.split()[1].isdigit():
            p = l.split(); r['prefill_ms'] = float(p[3]); r['prefill_tps'] = float(p[5])
        elif l.startswith('DECODE'):
            p = l.split(); r['decode_ms'] = float(p[3]); r['decode_tps'] = float(p[5])
    return r


def run_ours(ids_file, n, threads, extra):
    cmd = [BN, '--model', NTB, '--ids-file', ids_file, '-n', str(n + 1), '--ignore-eos', '--quiet', '--threads', str(threads), *extra]
    return parse(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


def run_bitnet(ids_file, n, threads, chunk, gguf=GGUF):
    cmd = [BIDS, gguf, str(threads), 'gen', ids_file, str(n + 1), str(chunk)]
    return parse(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--ours-extra', default='')
    ap.add_argument('--scenarios', default='short,long')
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'bench.json'))
    a = ap.parse_args()
    extra = a.ours_extra.split() if a.ours_extra else []
    sc = {'short': ('text-1', 1), 'long': ('long-1', 16)}
    res = {'machine': {'cpu': subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip(),
                       'macos': platform.mac_ver()[0], 'threads': a.threads, 'runs': a.runs, 'n_decode': a.n,
                       'date': time.strftime('%Y-%m-%d %H:%M')}, 'scenarios': {}}
    for s in a.scenarios.split(','):
        name, chunk = sc[s]
        f = os.path.join(HERE, 'prompts', name + '.ids')
        runs = {'ours': [], 'bitnet': [], 'bitnet_q6k': []}
        loads = []
        for i in range(a.runs):
            loads.append(os.getloadavg()[0])
            runs['ours'].append(run_ours(f, a.n, a.threads, extra))
            runs['bitnet'].append(run_bitnet(f, a.n, a.threads, chunk))
            runs['bitnet_q6k'].append(run_bitnet(f, a.n, a.threads, chunk, GGUF_Q6K))
            print(f"{s} run {i + 1} (load {loads[-1]:.2f}): " + ', '.join(
                f"{e} {runs[e][-1]['decode_tps']:.2f} tok/s (prefill {runs[e][-1]['prefill_tps']:.1f})" for e in runs), flush=True)
        ent = {}
        for e in runs:
            d = [r['decode_tps'] for r in runs[e]]; p = [r['prefill_tps'] for r in runs[e]]
            ent[e] = {'decode_tps_median': statistics.median(d), 'decode_tps_all': d,
                      'prefill_tps_median': statistics.median(p), 'prefill_tps_all': p,
                      'tokens': runs[e][0]['tokens']}
        ent['load_avg_1min'] = loads
        ent['decode_speedup'] = ent['ours']['decode_tps_median'] / ent['bitnet']['decode_tps_median']
        ent['prefill_speedup'] = ent['ours']['prefill_tps_median'] / ent['bitnet']['prefill_tps_median']
        ent['decode_speedup_vs_q6k'] = ent['ours']['decode_tps_median'] / ent['bitnet_q6k']['decode_tps_median']
        res['scenarios'][s] = ent
        print(f"{s}: decode median ours {ent['ours']['decode_tps_median']:.2f} vs bitnet.cpp {ent['bitnet']['decode_tps_median']:.2f} "
              f"-> {ent['decode_speedup']:.2f}x; prefill {ent['ours']['prefill_tps_median']:.1f} vs {ent['bitnet']['prefill_tps_median']:.1f} "
              f"-> {ent['prefill_speedup']:.2f}x; vs bitnet.cpp Q6_K head {ent['bitnet_q6k']['decode_tps_median']:.2f} -> {ent['decode_speedup_vs_q6k']:.2f}x", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
