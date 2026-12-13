"""R64: float64 "exact maths" reference for microsoft/bitnet-b1.58-2B-4T.

Follows the official transformers BitNet code (modeling_bitnet.py + integrations/bitnet.py,
linear_class=autobitlinear, quantization_mode=offline):
  BitLinear(x) = Linear(ActQuant(x), T) * weight_scale
  ActQuant(x)  = round_half_even(x * 127/max|x|).clamp(-128,127) / (127/max|x|)   (per token)
  T            = ternary weights {-1,0,1} unpacked from the uint8 checkpoint
The integer products sum(T*q) are computed EXACTLY (float32 GEMM of integers whose partial sums
stay < 2^24, so every step is exact); everything else (norms, scales, RoPE, attention, softmax,
head) is float64. This is the "truth" both engines (ours and bitnet.cpp) are compared against.

API:
  m = R64(model_dir)
  logits_top = m.forward(tokens)  -> per position: (top1_id, top1, top2_id, top2) and optional full logits
"""
import json, math, os, sys
import numpy as np


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def load_safetensors_raw(path):
    """Minimal safetensors reader -> dict name -> (dtype_str, shape, np.ndarray raw view)."""
    with open(path, 'rb') as f:
        n = int.from_bytes(f.read(8), 'little')
        hdr = json.loads(f.read(n))
    data = np.memmap(path, dtype=np.uint8, mode='r', offset=8 + n)
    out = {}
    for k, v in hdr.items():
        if k == '__metadata__':
            continue
        a, b = v['data_offsets']
        raw = data[a:b]
        dt = v['dtype']
        if dt == 'BF16':
            arr = bf16_to_f32(raw.view(np.uint16)).reshape(v['shape'])
        elif dt == 'U8':
            arr = raw.view(np.uint8).reshape(v['shape'])
        elif dt == 'F32':
            arr = raw.view(np.float32).reshape(v['shape'])
        elif dt == 'F16':
            arr = raw.view(np.float16).astype(np.float32).reshape(v['shape'])
        else:
            raise ValueError(dt)
        out[k] = (dt, v['shape'], arr)
    return out


def unpack_ternary(packed):
    """Exactly transformers.integrations.bitnet.unpack_weights: rows i*R4..(i+1)*R4 come from bits 2i."""
    r4, k = packed.shape
    out = np.empty((r4 * 4, k), dtype=np.int8)
    for i in range(4):
        out[i * r4:(i + 1) * r4] = ((packed >> (2 * i)) & 3).astype(np.int8) - 1
    return out


class R64:
    def __init__(self, model_dir):
        cfg = json.load(open(os.path.join(model_dir, 'config.json')))
        self.cfg = cfg
        self.L = cfg['num_hidden_layers']
        self.D = cfg['hidden_size']
        self.F = cfg['intermediate_size']
        self.H = cfg['num_attention_heads']
        self.KVH = cfg['num_key_value_heads']
        self.HD = self.D // self.H
        self.eps = cfg['rms_norm_eps']
        self.theta = cfg['rope_theta']
        self.t = load_safetensors_raw(os.path.join(model_dir, 'model.safetensors'))
        self.emb = self.t['model.embed_tokens.weight'][2]          # float32 view of bf16 (exact)
        self.V = self.emb.shape[0]

    def w(self, name):
        return self.t[name][2]

    def ternary(self, prefix):
        T = unpack_ternary(np.asarray(self.w(prefix + '.weight')))
        ws = float(np.asarray(self.w(prefix + '.weight_scale')).reshape(-1)[0])
        return T, ws

    @staticmethod
    def actquant(x, z=None):
        """x: (T, K) float64 -> q (T,K) float32 (integer values), inv_s (T,1) float64 = max/127.
        If z (= input before the RMS factor, x = z * r) is given, the rounding decision uses the exact ratio
        127*z/max|z| (r cancels), so exact ties (layer-0 bf16 x bf16 inputs) are rounded half to even correctly."""
        mx = np.maximum(np.abs(x).max(axis=-1, keepdims=True), 1e-5)
        s = 127.0 / mx
        if z is None:
            q = np.clip(np.round(x * s), -128, 127)       # numpy round = half to even (= torch.round)
        else:
            q = np.clip(np.round((127.0 * z) / np.abs(z).max(axis=-1, keepdims=True)), -128, 127)
        return q.astype(np.float32), 1.0 / s

    def bitlinear(self, x, T, ws, z=None):
        q, inv_s = self.actquant(x, z)
        dots = (q @ T.astype(np.float32).T).astype(np.float64)    # exact integers
        return dots * inv_s * ws, q

    def rmsnorm(self, x, wname, with_z=False):
        g = self.w(wname).astype(np.float64)
        var = (x * x).mean(axis=-1, keepdims=True)
        y = x / np.sqrt(var + self.eps) * g
        return (y, x * g) if with_z else y

    def rope(self, n):
        inv = 1.0 / (self.theta ** (np.arange(0, self.HD, 2, dtype=np.float64) / self.HD))
        ang = np.arange(n, dtype=np.float64)[:, None] * inv[None, :]
        emb = np.concatenate([ang, ang], axis=-1)
        return np.cos(emb), np.sin(emb)

    @staticmethod
    def rot(x, cos, sin):
        h = x.shape[-1] // 2
        xr = np.concatenate([-x[..., h:], x[..., :h]], axis=-1)
        return x * cos + xr * sin

    def forward(self, tokens, want_hidden=False, stats=None):
        """Teacher-forced pass over the whole sequence. Returns final normed hidden (T,D) float64."""
        T = len(tokens)
        x = self.emb[np.asarray(tokens)].astype(np.float64)
        cos, sin = self.rope(T)
        cos = cos[:, None, :]
        sin = sin[:, None, :]
        mask = np.triu(np.full((T, T), -np.inf), 1)
        for l in range(self.L):
            p = f'model.layers.{l}.'
            h, hz = self.rmsnorm(x, p + 'input_layernorm.weight', True)
            Tq, wq = self.ternary(p + 'self_attn.q_proj')
            Tk, wk = self.ternary(p + 'self_attn.k_proj')
            Tv, wv = self.ternary(p + 'self_attn.v_proj')
            q, _ = self.bitlinear(h, Tq, wq, hz)
            k, _ = self.bitlinear(h, Tk, wk, hz)
            v, _ = self.bitlinear(h, Tv, wv, hz)
            q = self.rot(q.reshape(T, self.H, self.HD), cos, sin)
            k = self.rot(k.reshape(T, self.KVH, self.HD), cos, sin)
            v = v.reshape(T, self.KVH, self.HD)
            rep = self.H // self.KVH
            att = np.empty((T, self.H, self.HD))
            for hh in range(self.H):
                kv = hh // rep
                sc = (q[:, hh, :] @ k[:, kv, :].T) / math.sqrt(self.HD) + mask
                sc = sc - sc.max(axis=-1, keepdims=True)
                e = np.exp(sc)
                pr = e / e.sum(axis=-1, keepdims=True)
                att[:, hh, :] = pr @ v[:, kv, :]
            a, az = self.rmsnorm(att.reshape(T, self.D), p + 'self_attn.attn_sub_norm.weight', True)
            To, wo = self.ternary(p + 'self_attn.o_proj')
            o, _ = self.bitlinear(a, To, wo, az)
            x = x + o
            h, hz = self.rmsnorm(x, p + 'post_attention_layernorm.weight', True)
            Tg, wg = self.ternary(p + 'mlp.gate_proj')
            Tu, wu = self.ternary(p + 'mlp.up_proj')
            g, _ = self.bitlinear(h, Tg, wg, hz)
            u, _ = self.bitlinear(h, Tu, wu, hz)
            m = np.maximum(g, 0.0) ** 2 * u
            m, mz = self.rmsnorm(m, p + 'mlp.ffn_sub_norm.weight', True)
            Td, wd = self.ternary(p + 'mlp.down_proj')
            d, qd = self.bitlinear(m, Td, wd, mz)
            if stats is not None:
                stats.setdefault('gate_pos', []).append((g > 0).mean(axis=1))
                stats.setdefault('down_nz', []).append((qd != 0).mean(axis=1))
            x = x + d
            del Tq, Tk, Tv, To, Tg, Tu, Td
        return self.rmsnorm(x, 'model.norm.weight')

    def logits_top(self, hfin, k=2, chunk=16384, return_full=False):
        """Exact float64 logits h @ E^T in chunks; returns top-k ids and values per position."""
        T = hfin.shape[0]
        best_ids = np.zeros((T, 0), dtype=np.int64)
        best_vals = np.zeros((T, 0))
        full = np.empty((T, self.V)) if return_full else None
        for a in range(0, self.V, chunk):
            E = self.emb[a:a + chunk].astype(np.float64)
            lg = hfin @ E.T
            if return_full:
                full[:, a:a + chunk] = lg
            ids = np.argsort(-lg, axis=1)[:, :k]
            vals = np.take_along_axis(lg, ids, axis=1)
            best_ids = np.concatenate([best_ids, ids + a], axis=1)
            best_vals = np.concatenate([best_vals, vals], axis=1)
            o = np.argsort(-best_vals, axis=1)[:, :k]
            best_ids = np.take_along_axis(best_ids, o, axis=1)
            best_vals = np.take_along_axis(best_vals, o, axis=1)
        return best_ids, best_vals, full


if __name__ == '__main__':
    from tokenizers import Tokenizer
    md = sys.argv[1]
    tok = Tokenizer.from_file(os.path.join(md, 'tokenizer.json'))
    m = R64(md)
    text = sys.argv[2] if len(sys.argv) > 2 else 'The capital of France is'
    ids = tok.encode(text).ids
    print('ids', ids)
    out = list(ids)
    for step in range(int(sys.argv[3]) if len(sys.argv) > 3 else 8):
        h = m.forward(out)
        bi, bv, _ = m.logits_top(h[-1:])
        out.append(int(bi[0, 0]))
        print(step, int(bi[0, 0]), repr(tok.decode([int(bi[0, 0])])), 'margin %.4f' % (bv[0, 0] - bv[0, 1]))
    print(tok.decode(out))


def forward_layers(m, tokens):
    """Like R64.forward but returns the residual stream after every layer: (L, T, D)."""
    out = []
    orig = m.rmsnorm
    T = len(tokens)
    x = m.emb[np.asarray(tokens)].astype(np.float64)
    cos, sin = m.rope(T); cos = cos[:, None, :]; sin = sin[:, None, :]
    mask = np.triu(np.full((T, T), -np.inf), 1)
    for l in range(m.L):
        p = f'model.layers.{l}.'
        h, hz = m.rmsnorm(x, p + 'input_layernorm.weight', True)
        Tq, wq = m.ternary(p + 'self_attn.q_proj'); Tk, wk = m.ternary(p + 'self_attn.k_proj'); Tv, wv = m.ternary(p + 'self_attn.v_proj')
        q, _ = m.bitlinear(h, Tq, wq, hz); k, _ = m.bitlinear(h, Tk, wk, hz); v, _ = m.bitlinear(h, Tv, wv, hz)
        q = m.rot(q.reshape(T, m.H, m.HD), cos, sin); k = m.rot(k.reshape(T, m.KVH, m.HD), cos, sin); v = v.reshape(T, m.KVH, m.HD)
        rep = m.H // m.KVH
        att = np.empty((T, m.H, m.HD))
        for hh in range(m.H):
            kv = hh // rep
            sc = (q[:, hh, :] @ k[:, kv, :].T) / math.sqrt(m.HD) + mask
            sc = sc - sc.max(axis=-1, keepdims=True); e = np.exp(sc); pr = e / e.sum(axis=-1, keepdims=True)
            att[:, hh, :] = pr @ v[:, kv, :]
        a, az = m.rmsnorm(att.reshape(T, m.D), p + 'self_attn.attn_sub_norm.weight', True)
        To, wo = m.ternary(p + 'self_attn.o_proj'); o, _ = m.bitlinear(a, To, wo, az); x = x + o
        h, hz = m.rmsnorm(x, p + 'post_attention_layernorm.weight', True)
        Tg, wg = m.ternary(p + 'mlp.gate_proj'); Tu, wu = m.ternary(p + 'mlp.up_proj')
        g, _ = m.bitlinear(h, Tg, wg, hz); u, _ = m.bitlinear(h, Tu, wu, hz)
        mm, mz = m.rmsnorm(np.maximum(g, 0.0) ** 2 * u, p + 'mlp.ffn_sub_norm.weight', True)
        Td, wd = m.ternary(p + 'mlp.down_proj'); d, _ = m.bitlinear(mm, Td, wd, mz); x = x + d
        out.append(x.copy())
    return np.stack(out)
