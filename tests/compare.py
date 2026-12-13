"""Exactness check: every engine generates N greedy tokens per prompt; R64 (float64 exact maths) re-runs the
prompt + generated tokens teacher-forced and reports, for each engine, how many generated tokens equal the R64
argmax before the first difference, plus the R64 top1-top2 logit margin at that point (near-tie or not).

usage: python -I compare.py [--n 128] [--prompts a,b,...] [--engines ours,bitnet] [--out results.json]
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(ROOT, 'reference'))
from ref64 import R64  # noqa: E402

MODEL_HF = os.path.join(ROOT, 'models', 'hf')
NTB = os.environ.get('BN_MODEL', os.path.join(ROOT, 'model', 'bitnet2b.ntb'))
GGUF = os.path.join(ROOT, 'models', 'gguf', 'ggml-model-i2_s-arm.gguf')
BN = os.environ.get('BN_BIN', os.path.join(ROOT, 'mac', 'bitnet'))
BIDS = os.path.join(ROOT, 'build', 'bitnet_ids')


def run_ours(ids_file, n, extra=()):
    out = subprocess.run([BN, '--model', NTB, '--ids-file', ids_file, '-n', str(n), '--ignore-eos', '--quiet', *extra],
                         capture_output=True, text=True, check=True).stdout
    line = [l for l in out.splitlines() if l.startswith('OUT')][0]
    return [int(x) for x in line.split()[1:]]


def run_bitnet(ids_file, n):
    out = subprocess.run([BIDS, GGUF, '4', 'gen', ids_file, str(n), '1'], capture_output=True, text=True, check=True).stdout
    line = [l for l in out.splitlines() if l.startswith('OUT')][0]
    return [int(x) for x in line.split()[1:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=128)
    ap.add_argument('--prompts', default='')
    ap.add_argument('--engines', default='ours,bitnet')
    ap.add_argument('--ours-extra', default='')
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'compare.json'))
    a = ap.parse_args()
    meta = json.load(open(os.path.join(HERE, 'prompts', 'prompts.json')))
    names = a.prompts.split(',') if a.prompts else list(meta)
    engines = a.engines.split(',')
    ref = R64(MODEL_HF)
    res = {}
    for name in names:
        f = os.path.join(HERE, 'prompts', name + '.ids')
        prompt = [int(x) for x in open(f).read().split(',')]
        gens = {}
        for e in engines:
            t0 = time.time()
            gens[e] = run_ours(f, a.n, a.ours_extra.split() if a.ours_extra else ()) if e == 'ours' else run_bitnet(f, a.n)
            print(f'{name}: {e} generated {len(gens[e])} tokens in {time.time() - t0:.1f}s', flush=True)
        res[name] = {'prompt_len': len(prompt), 'engines': {}}
        checked = {}
        for e in engines:
            g = gens[e]
            key = tuple(g)
            if key not in checked:
                seq = prompt + g[:-1]
                t0 = time.time()
                h = ref.forward(seq)
                ids, vals, _ = ref.logits_top(h[len(prompt) - 1:])
                checked[key] = (ids[:, 0].tolist(), (vals[:, 0] - vals[:, 1]).tolist())
                print(f'{name}: R64 check of {e} took {time.time() - t0:.1f}s', flush=True)
            r_ids, margins = checked[key]
            k = 0
            while k < len(g) and g[k] == r_ids[k]:
                k += 1
            ent = {'tokens': g, 'match_prefix': k, 'n': len(g)}
            if k < len(g):
                ent['first_diff'] = {'step': k, 'engine_token': g[k], 'r64_token': r_ids[k], 'r64_margin': margins[k]}
            ent['min_margin_in_matched'] = float(min(margins[:k])) if k else None
            res[name]['engines'][e] = ent
            print(f'{name}: {e} matches R64 for {k}/{len(g)} tokens' + (f" (diff at {k}, R64 margin {margins[k]:.5f})" if k < len(g) else ''), flush=True)
        if len(engines) > 1:
            a0, a1 = gens[engines[0]], gens[engines[1]]
            same = 0
            while same < min(len(a0), len(a1)) and a0[same] == a1[same]:
                same += 1
            res[name]['engines_agree_prefix'] = same
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, 'w'), indent=1)
    print('\nSUMMARY (tokens matching R64 before first difference)')
    for name in names:
        print(name, {e: f"{res[name]['engines'][e]['match_prefix']}/{res[name]['engines'][e]['n']}" for e in engines},
              'ours==bitnet prefix:', res[name].get('engines_agree_prefix'))


if __name__ == '__main__':
    main()
