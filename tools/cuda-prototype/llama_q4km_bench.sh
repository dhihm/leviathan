#!/usr/bin/env bash
# Valid same-T4 llama.cpp Q4_K_M decode measurement for the cycle-7 report.
#
# The 6.6 tok/s Q4_K_M reading that circulated earlier was a CPU run (no GPU
# offload) and is invalid as a same-T4 rival. This script fails loudly unless
# the model is actually offloaded to the GPU, and records the commit, driver,
# GGUF SHA-256, prompt and token count next to the decode tok/s.
#
# Usage:
#   tools/cuda-prototype/llama_q4km_bench.sh /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf [commit]
#
# Environment:
#   LLAMA_CPP_COMMIT   commit or branch to build (default: master)
#   LLAMA_CPP_DIR      checkout/build directory (default: /tmp/llama.cpp)
#   LLAMA_BENCH_PROMPT prompt (default: "The capital of France is")
#   LLAMA_BENCH_TOKENS decode tokens (default: 64)
#   LLAMA_BENCH_REPS   llama-bench repetitions (default: 3)
set -euo pipefail

GGUF=${1:?usage: llama_q4km_bench.sh <model.gguf> [commit]}
COMMIT=${2:-${LLAMA_CPP_COMMIT:-master}}
PROMPT=${LLAMA_BENCH_PROMPT:-"The capital of France is"}
TOKENS=${LLAMA_BENCH_TOKENS:-64}
REPS=${LLAMA_BENCH_REPS:-3}
DIR=${LLAMA_CPP_DIR:-/tmp/llama.cpp}

echo "== GPU =="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvidia-smi -L | tee /tmp/llama_q4km_gpu.txt
if ! grep -qi 'T4' /tmp/llama_q4km_gpu.txt; then
  echo "ERROR: this benchmark is for a Tesla T4; got:" >&2
  cat /tmp/llama_q4km_gpu.txt >&2
  exit 1
fi
nvcc --version | tail -1 || true

echo "== GGUF =="
sha256sum "$GGUF"
ls -lh "$GGUF"

echo "== build llama.cpp @ $COMMIT =="
if [ ! -d "$DIR/.git" ]; then
  git clone https://github.com/ggml-org/llama.cpp "$DIR"
fi
cd "$DIR"
if ! git fetch --depth 1 origin "$COMMIT" 2>/dev/null; then
  git fetch --unshallow 2>/dev/null || git fetch origin
fi
git checkout --detach "$COMMIT" 2>/dev/null || git checkout --detach FETCH_HEAD
echo "commit: $(git rev-parse HEAD)"
# T4 is sm_75; building the default arch list is what timed out on Colab.
cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build build -j"$(nproc)" --config Release --target llama-bench llama-cli
BIN=build/bin
test -x "$BIN/llama-bench"
test -x "$BIN/llama-cli"

echo "== llama-bench decode (tg$TOKENS, $REPS reps) =="
"$BIN/llama-bench" -m "$GGUF" -p 0 -n "$TOKENS" -ngl 99 -r "$REPS" \
  2>&1 | tee /tmp/llama_q4km_bench.txt

echo "== llama-cli decode (GPU offload verified) =="
"$BIN/llama-cli" -m "$GGUF" -p "$PROMPT" -n "$TOKENS" -ngl 99 \
  --temp 0 --ignore-eos -no-cnv 2>&1 | tee /tmp/llama_q4km_cli.txt

if ! grep -Eq 'offloaded [0-9]+/[0-9]+ layers to GPU' /tmp/llama_q4km_cli.txt; then
  echo "ERROR: no 'offloaded N/N layers to GPU' line; refusing a CPU-only result" >&2
  exit 1
fi
if grep -Eq 'offloaded 0/[0-9]+ layers to GPU' /tmp/llama_q4km_cli.txt; then
  echo "ERROR: model was NOT offloaded to the GPU (CPU-only result is invalid)" >&2
  exit 1
fi

echo "== decode tok/s (same prompt/settings as the Leviathan run) =="
grep -E 'eval time.*tokens per second' /tmp/llama_q4km_cli.txt | tail -1
echo "prompt: $PROMPT"
echo "tokens: $TOKENS"
echo "gguf sha256: $(sha256sum "$GGUF" | cut -d' ' -f1)"
echo "llama.cpp commit: $(git rev-parse HEAD)"
echo "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader)"
