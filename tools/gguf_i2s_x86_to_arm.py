"""Re-pack bitnet.cpp I2_S tensors from the x86 block layout (QK_I2_S=128) to the ARM layout (QK_I2_S=64).

Microsoft's ggml-model-i2_s.gguf (HF microsoft/bitnet-b1.58-2B-4T-gguf) is packed with the x86 layout, but
bitnet.cpp built for ARM (src/ggml-bitnet-mad.cpp: QK_I2_S 64 under __ARM_NEON) reads 64-element blocks, so the
file produces garbage on a Mac. This script only re-orders the 2-bit codes (values and the per-tensor scale are
copied unchanged), giving exactly the bytes bitnet.cpp's own ARM quantize_i2_s() would write for the same weights.

x86 : block of 128 elements -> 32 bytes; byte p holds element p+32*g at bit shift 6-2g (g=0..3)
ARM : block of  64 elements -> 16 bytes; byte p holds element p+16*g at bit shift 6-2g (g=0..3)

usage: python -I gguf_i2s_x86_to_arm.py in.gguf out.gguf
"""
import shutil, struct, sys
import numpy as np

GGUF_TYPES = {0: 'u8', 1: 'i8', 2: 'u16', 3: 'i16', 4: 'u32', 5: 'i32', 6: 'f32', 7: 'bool', 8: 'str', 9: 'arr',
              10: 'u64', 11: 'i64', 12: 'f64'}
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
I2_S = 36


class R:
    def __init__(self, b):
        self.b, self.o = b, 0

    def take(self, n):
        v = self.b[self.o:self.o + n]
        self.o += n
        return v

    def u32(self): return struct.unpack('<I', self.take(4))[0]
    def u64(self): return struct.unpack('<Q', self.take(8))[0]
    def s(self): return self.take(self.u64()).decode('utf-8', 'replace')

    def val(self, t):
        if t == 8:
            return self.s()
        if t == 9:
            et = self.u32(); n = self.u64()
            return [self.val(et) for _ in range(n)] if et in (8, 9) else self.take(SIZES[et] * n)
        raw = self.take(SIZES[t])
        return struct.unpack('<' + {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[t], raw)[0]


def parse(path):
    with open(path, 'rb') as f:
        head = f.read(64 << 20)          # metadata (tokenizer included) fits in 64 MB
    r = R(head)
    assert r.take(4) == b'GGUF'
    ver = r.u32(); nt = r.u64(); nkv = r.u64()
    kv = {}
    for _ in range(nkv):
        k = r.s(); t = r.u32(); kv[k] = r.val(t)
    tensors = []
    for _ in range(nt):
        name = r.s(); nd = r.u32(); dims = [r.u64() for _ in range(nd)]; typ = r.u32(); off = r.u64()
        tensors.append((name, dims, typ, off))
    align = kv.get('general.alignment', 32)
    data_start = (r.o + align - 1) // align * align
    return ver, kv, tensors, data_start


def x86_to_codes(buf, n):
    """buf: n/4 bytes in x86 layout -> codes (n,) uint8 in {0,1,2} in flat element order."""
    b = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 32)          # (n/128, 32)
    out = np.empty((b.shape[0], 4, 32), dtype=np.uint8)
    for g in range(4):
        out[:, g, :] = (b >> (6 - 2 * g)) & 3
    return out.reshape(-1)


def codes_to_arm(codes):
    c = codes.reshape(-1, 4, 16)                                     # (n/64, g, p)
    out = np.zeros((c.shape[0], 16), dtype=np.uint8)
    for g in range(4):
        out |= (c[:, g, :] << (6 - 2 * g)).astype(np.uint8)
    return out.reshape(-1)


def main(src, dst):
    ver, kv, tensors, data_start = parse(src)
    print('gguf v%d, %d tensors, arch=%s, data at %d' % (ver, len(tensors), kv.get('general.architecture'), data_start))
    shutil.copyfile(src, dst)
    n_done = 0
    with open(src, 'rb') as fi, open(dst, 'r+b') as fo:
        for name, dims, typ, off in tensors:
            if typ != I2_S:
                continue
            n = int(np.prod(dims))
            assert n % 128 == 0, name
            fi.seek(data_start + off)
            buf = fi.read(n // 4)
            codes = x86_to_codes(buf, n)
            assert codes.max() <= 2, name
            arm = codes_to_arm(codes)
            # round-trip check: decode ARM layout back
            back = np.empty((n // 64, 4, 16), dtype=np.uint8)
            a2 = arm.reshape(-1, 16)
            for g in range(4):
                back[:, g, :] = (a2 >> (6 - 2 * g)) & 3
            assert np.array_equal(back.reshape(-1), codes), name
            fo.seek(data_start + off)
            fo.write(arm.tobytes())
            n_done += 1
    print('re-packed %d I2_S tensors -> %s' % (n_done, dst))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
