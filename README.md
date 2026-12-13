# Microsoft BitNet b1.58 2B4T: 2.7× faster on a Mac, and exact

Microsoft's 1.58-bit model **[BitNet b1.58 2B4T](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T)**
(2.4B parameters, trained on 4 trillion tokens) running on the **Nantiro engine** on a Mac CPU:

- **2.7× faster than Microsoft's own engine, bitnet.cpp**, while writing an answer (82.2 vs 30.4 tokens/s on an Apple M2)
- **exact**: the same tokens as a float64 "exact maths" version of the official model, on **1,664 / 1,664** test
  tokens (bitnet.cpp: 645 / 1,664)

| | made by |
|---|---|
| **The model** (BitNet b1.58 2B4T, its weights and training) | **Microsoft Research** |
| **The engine, the launcher, and the tests in this repository** | **[Nantiro](https://nantiro.com)** |

Nantiro did not train this model. This is not an official Microsoft release.

![Tokens per second on an Apple M2: writing an answer 82.2 (ours) vs 30.4 (bitnet.cpp) vs 37.0 (bitnet.cpp Q6_K); writing after a 688-token text 59.4 vs 27.8 vs 33.0; reading a 688-token text 235 vs 187 vs 189](assets/speed-chart.png)

## Results

| Apple M2 (8 GB), CPU, 4 threads, 128 new tokens, median of 5 | **ours (exact)** | bitnet.cpp | bitnet.cpp, Q6_K head |
|---|---:|---:|---:|
| Writing an answer (short question) | **82.2** | 30.4 | 37.0 |
| Writing after reading a 688-token text | **59.4** | 27.8 | 33.0 |
| Reading a 688-token text (prefill) | **235** | 187 | 189 |
| Same tokens as the float64 reference (13 prompts × 128) | **1,664 / 1,664** | 645 / 1,664 | – |
| Prompts identical for all 128 tokens | **13 / 13** | 2 / 13 | – |

Tokens per second, greedy decoding, same Mac, same token ids in, runs alternated between the engines.
bitnet.cpp: Microsoft's version `01eb415` (the newest version has no fast ARM kernel), Microsoft's I2_S file,
its best thread count on this Mac (4; 6 and 8 threads are slower). "Q6_K head" is bitnet.cpp's faster option that
quantises the output layer and changes the answers slightly. Measured on 4 December 2026 with other apps open.
The raw data is in [`tests/results/`](tests/results).

## What is in this repository

The **engine itself is closed source**. It is free to use for noncommercial purposes (see Licence), and
everything you need to check our claims is open:

| path | what |
|---|---|
| `run.sh` | one command for everything below |
| `mac/chat.sh`, `mac/app/` | the launcher and the full-screen NANTIRO terminal chat app |
| `mac/speed.sh`, `mac/speed/` | exactness + speed test of our engine (13 reference prompts and their expected tokens) |
| `reference/ref64.py` | the float64 "exact maths" reference of the official model, in NumPy |
| `tests/compare.py` | exactness: both engines vs the reference, token by token |
| `tests/bench.py` | speed: ours vs bitnet.cpp, same Mac, runs alternated, median of N |
| `tests/prompts/`, `tests/results/` | the 13 test prompts as token ids, and our measured results |
| `tools/gguf_i2s_x86_to_arm.py` | makes Microsoft's official GGUF file work with bitnet.cpp on a Mac (see below) |
| `tools/bitnet_ids.cpp` | drives bitnet.cpp with exact token ids and prints timings |

The engine binary (`mac/bitnet`, 122 KB) and the model in our file format (1.65 GB) are downloaded from
[Hugging Face](https://huggingface.co/namanvr/bitnet-b1.58-2B-4T-nantiro-engine) by `run.sh setup`. The engine is
also attached to the [GitHub release](../../releases).

## Run it

Needs a Mac with **Apple M2 or newer** (M1 lacks the int8 matrix instructions) and macOS 13.3 or newer.
About 1.7 GB download, 3 GB of free memory.

```bash
git clone https://github.com/Nantiro/bitnet-b1.58-2b-engine
cd bitnet-b1.58-2b-engine
bash run.sh setup                          # download the engine + model (checks SHA-256)
bash run.sh chat                           # full-screen chat app (/help, /exit)
bash run.sh ask "Why is the sky blue?"     # one answer
bash run.sh speed                          # exactness + speed test on your Mac (about 2 minutes)
```

`bash run.sh speed` should print `13 / 13 prompts identical to the reference -> PASS`.

## Check the comparison yourself

```bash
bash run.sh baseline    # build Microsoft's bitnet.cpp (01eb415) + re-pack its official GGUF for ARM
bash run.sh bench       # speed table: ours vs bitnet.cpp vs bitnet.cpp Q6_K, median of 5
bash run.sh exact       # both engines vs the float64 reference (needs Python 3 with numpy + tokenizers)
```

`baseline` needs git, cmake and Apple's clang (`xcode-select --install`) and downloads about 1.2 GB.
`exact` downloads Microsoft's official weights (about 1.2 GB) for the reference. For fair speed numbers: plug in the
charger, close other apps, and keep this folder on the Mac's internal disk: run from a slow USB drive, our engine
measured less than half its speed in `bench`.

## Exact answers

The model rounds its activations to 8-bit integers in every one of its 30 layers. A tiny arithmetic difference
(1e-7) can move one value across a rounding boundary, and that difference grows layer by layer, so engines that
use float16 or float32 drift away from the true model after a few dozen tokens. Our engine computes every
ternary × int8 dot product exactly, does everything that feeds a rounding in float64 (norms, scales, attention,
an exact KV cache), resolves exact .5 ties as the official code does (round half to even), and picks the next
token by exact float64 logits.

The reference (`reference/ref64.py`) follows the official transformers BitNet code (`autobitlinear`, offline
quantisation) with every integer product exact and everything else in float64. `tests/compare.py` lets each engine
generate 128 tokens, then re-runs prompt + generated tokens through the reference and counts how many tokens match
before the first difference. The official bfloat16 transformers run is not a usable "truth": it rounds every
activation and every dot product to 8 mantissa bits.

## How it is fast

A 2.4B model on a CPU is limited by how fast weights come out of memory (about 64 GB/s on an M2).
Per token we read about **0.6 GB**, bitnet.cpp about **1.2 GB**:
- 2-bit ternary weights in an interleaved layout that streams at the memory limit;
- the 128k-word output layer is screened with a 6-bit copy and provable error bounds; only ~270 rows need more
  precision and ~3 get an exact float64 dot product;
- relu² makes many feed-forward values exactly zero: 60 % of `up` rows and 80 % of `down` columns are skipped
  (exact, integer sums);
- reading the prompt: 4×4 blocks of int8 dot products, attention on Apple's matrix unit in float64.

## bitnet.cpp on Apple silicon: problems we hit

All on Microsoft's official files and builds:

- Microsoft's `ggml-model-i2_s.gguf` ([microsoft/bitnet-b1.58-2B-4T-gguf](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf))
  is packed in the **x86 layout** (blocks of 128). bitnet.cpp built for ARM reads blocks of 64, so on a Mac it prints
  `!!!!` or random words. `tools/gguf_i2s_x86_to_arm.py` re-orders the 2-bit codes exactly (scales untouched),
  giving the bytes bitnet.cpp's own ARM quantiser would write.
- The newest bitnet.cpp (July 2026, `0b341e5`) has no fast ARM kernel for I2_S any more, so we use `01eb415`
  (March 2026), the last version with Microsoft's NEON kernels.
- On ARM, prompt batches that are not 1, 2 or a multiple of 8 give NaN (`!!!!`), and batches of 32 or more crash.
  We give bitnet.cpp its fastest working setting: prompts in chunks of 16 (the 7-token prompt one token at a time).

## Limits

- Measured on one Mac (Apple M2, 8 GB). Kernels need the int8 matrix instructions of the M2 or newer.
- The exact KV cache uses more memory at long context than bitnet.cpp's float16 cache.
- The chat app starts each question fresh (no conversation history yet).

## Intended use

From Microsoft's model card: the model "is intended for research and development purposes", and Microsoft does
not recommend using it "in commercial or real-world applications without further testing and development". It may
produce unexpected, biased or inaccurate output. Please use it responsibly.

## Licence and credits

| part | licence |
|---|---|
| **Model** (downloaded into `model/`): BitNet b1.58 2B4T weights and tokenizer, made by Microsoft Research | **MIT**, Copyright (c) Microsoft Corporation |
| **Nantiro engine, launcher, chat app, speed test and chart** (`mac/`, `assets/`, the engine binary) | **PolyForm Noncommercial 1.0.0** ([`mac/LICENSE-PolyForm-Noncommercial-1.0.0.md`](mac/LICENSE-PolyForm-Noncommercial-1.0.0.md)) |
| **Tests, reference and tools** (`run.sh`, `reference/`, `tests/`, `tools/`) | **MIT** ([`LICENSE-MIT`](LICENSE-MIT)) |

The Nantiro engine and launcher are free for personal use, research, education and other noncommercial purposes.
For commercial use, please contact Nantiro ([nantiro.com](https://nantiro.com)).

Please cite Microsoft's technical report ([arXiv 2504.12285](https://arxiv.org/abs/2504.12285)) when you use the
model. The tokenizer is the LLaMA 3 tokenizer that Microsoft ships with the model.
