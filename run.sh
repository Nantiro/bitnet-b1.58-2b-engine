#!/bin/bash
# Microsoft BitNet b1.58 2B4T on the Nantiro engine (Mac with Apple M2 or newer): run it, and re-check our claims.
#
#   bash run.sh setup           download the Nantiro engine and the model in its file format (~1.7 GB, Hugging Face)
#   bash run.sh speed           exactness + speed test of our engine (about 2 minutes)
#   bash run.sh chat            full-screen NANTIRO chat app        bash run.sh ask "question"   one answer
#   bash run.sh baseline        build Microsoft's bitnet.cpp the way this comparison uses it (git, cmake, clang)
#   bash run.sh bench           speed table: ours vs bitnet.cpp, same Mac, median of 5 (close other apps first)
#   bash run.sh exact           both engines vs the float64 reference (Python 3 + numpy + tokenizers; ~1.2 GB more)
set -e
here="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$here"
M="$here/models"
NANTIRO=namanvr/bitnet-b1.58-2B-4T-nantiro-engine

fetch() {   # repo file dest : resumable download from Hugging Face
  mkdir -p "$(dirname "$3")"
  [ -s "$3" ] && return 0
  for i in $(seq 1 60); do
    curl -L --fail -C - --connect-timeout 20 --speed-limit 20000 --speed-time 60 -o "$3.part" \
      "https://huggingface.co/$1/resolve/main/$2" && { mv "$3.part" "$3"; return 0; }
    echo "retry $i"; sleep 3
  done
  return 1
}

case "${1:-}" in
  setup)
    fetch $NANTIRO mac/bitnet mac/bitnet
    fetch $NANTIRO model/bitnet2b.ntb model/bitnet2b.ntb
    fetch $NANTIRO model/tokenizer.bin model/tokenizer.bin
    fetch $NANTIRO model/LICENSE model/LICENSE
    shasum -a 256 -c <<EOF
6a2ba0295a7261927d8ea44f7b2c1df45b3c9e75757e6bf43cc68c9c226ad5cf  mac/bitnet
bf8c3063e1b559f006a02bb1e62c9a8581d39761e468daa74d541a1d7dcb8d82  model/bitnet2b.ntb
6441d80f4b54cef0f617527f9ebe8787cc05456c0b55722f3a2bfabd54aa4a0f  model/tokenizer.bin
EOF
    chmod +x mac/bitnet; xattr -d com.apple.quarantine mac/bitnet 2>/dev/null || true
    echo "ready: bash run.sh speed   or   bash run.sh chat"
    ;;
  speed)
    shift; exec bash mac/speed.sh "$@"
    ;;
  chat)
    shift; exec bash mac/chat.sh "$@"
    ;;
  ask)
    shift; exec bash mac/chat.sh --prompt "$*"
    ;;
  baseline)
    # bitnet.cpp commit 01eb415 (2026-03-10, the last one with its ARM I2_S kernels) + its llama.cpp fork 1f86f05
    if [ ! -d bitnet-0310 ]; then
      git clone https://github.com/microsoft/BitNet.git bitnet-0310
      git -C bitnet-0310 checkout 01eb415
      rm -rf bitnet-0310/3rdparty/llama.cpp
      git clone --filter=blob:none --no-checkout https://github.com/Eddie-Wang1120/llama.cpp.git bitnet-0310/3rdparty/llama.cpp
      git -C bitnet-0310/3rdparty/llama.cpp checkout 1f86f058de0c3f4098dedae2ae8653c335c868a1
    fi
    (cd bitnet-0310 && mkdir -p logs && python3 utils/codegen_tl1.py --model bitnet_b1_58-3B --BM 160,320,320 --BK 64,128,64 --bm 32,64,32 > logs/codegen.log &&
     cmake -B build-cpu -DBITNET_ARM_TL1=OFF -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DGGML_METAL=OFF > logs/cmake-cpu.log &&
     cmake --build build-cpu --config Release -j 4 --target llama-cli llama-bench llama-quantize > logs/compile-cpu.log)
    G="$M/gguf"
    if [ ! -s "$G/ggml-model-i2_s-arm.gguf" ]; then
      fetch microsoft/bitnet-b1.58-2B-4T-gguf ggml-model-i2_s.gguf "$G/ggml-model-i2_s.gguf"
      echo "4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162  $G/ggml-model-i2_s.gguf" | shasum -a 256 -c
      python3 -I tools/gguf_i2s_x86_to_arm.py "$G/ggml-model-i2_s.gguf" "$G/ggml-model-i2_s-arm.gguf"
    fi
    [ -s "$G/ggml-model-i2_s-arm-embq6k.gguf" ] || bitnet-0310/build-cpu/bin/llama-quantize --allow-requantize \
      --token-embedding-type q6_k "$G/ggml-model-i2_s-arm.gguf" "$G/ggml-model-i2_s-arm-embq6k.gguf" I2_S 1 > /dev/null
    mkdir -p build
    L=bitnet-0310/3rdparty/llama.cpp; B="$here/bitnet-0310/build-cpu/3rdparty/llama.cpp"
    clang++ -O2 -std=c++17 "-I$L/include" "-I$L/ggml/include" tools/bitnet_ids.cpp "-L$B/src" "-L$B/ggml/src" -lllama -lggml \
      "-Wl,-rpath,$B/src" "-Wl,-rpath,$B/ggml/src" -o build/bitnet_ids
    echo "baseline ready: bash run.sh bench"
    ;;
  bench)
    shift; exec python3 -I tests/bench.py --runs 5 --threads 4 "$@"
    ;;
  exact)
    for f in config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors; do
      fetch microsoft/bitnet-b1.58-2B-4T "$f" "$M/hf/$f"
    done
    echo "8143ae115ed6babe5e5ada8fb8c5b769d8f417802b2db042ad98b4f7ed73975b  $M/hf/model.safetensors" | shasum -a 256 -c
    shift; exec python3 -I tests/compare.py --n 128 "$@"
    ;;
  *)
    sed -n '2,9p' "$0"; exit 1
    ;;
esac
