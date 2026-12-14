#!/bin/bash
# Untrained Qwen3.5-0.8B-Base: 1 pass vs layers 8-15 looped 2-3 passes with a fixed gate (no training).
# MCQ benches only (CyberMetric-500 + CTI-MCQ-250), scored by option log-likelihood: the base model
# cannot follow the answer formats of the generation sets.
#   docker run -d --name loop-base-eval --gpus all -v /root/loop_surgery_eval:/work -w /work \
#     --entrypoint bash vllm/vllm-openai:latest run_base_loop.sh [smoke]   (math: add -e SETS=gsm8k250 -e TAG=math)
set -eo pipefail
export PYTHONPATH=/work/pylib HF_HOME=/work/hf PYTHONUNBUFFERED=1
if [ ! -d /work/pylib/transformers ]; then
  pip install -q --no-deps --target /work/pylib transformers==5.24.0
  pip install -q --no-deps --target /work/pylib flash-linear-attention fla-core || echo "fla not installed: torch fallback"
fi
python3 -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '|', torch.cuda.get_device_name())"
python3 -c "import fla; print('fla', fla.__version__)" || true
python3 loopify.py
L=""; P=""
if [ "$1" = smoke ]; then L="--limit 20"; P="smoke_"; fi
python3 eval.py --tag ${P}${TAG:-base}_g1 --loop 3 --gate 1 --sets ${SETS:-bench_mcq} --passes 1 2 3 $L
python3 eval.py --tag ${P}${TAG:-base}_g05 --loop 3 --gate 0.5 --sets ${SETS:-bench_mcq} --passes 2 3 $L
python3 eval.py --tag ${P}${TAG:-base}_g025 --loop 3 --gate 0.25 --sets ${SETS:-bench_mcq} --passes 2 3 $L
echo "ALL DONE"
