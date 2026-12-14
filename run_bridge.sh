#!/bin/bash
# Looped-Qwen4-style bridge on Qwen3.5-0.8B-Base (no LoRA, base frozen) on GSM8K: train the loop arm (T in {2,3})
# and its twin (same modules, single pass), then GSM8K-250 4-shot at T=1 (= base), 2, 3 and the twin.
# Reruns skip finished training runs and resume evals from their .part files.
#   docker run -d --name loop-bridge --gpus all -v /root/loop_surgery_eval:/work -w /work \
#     --entrypoint bash vllm/vllm-openai:latest run_bridge.sh [smoke]
set -eo pipefail
export PYTHONPATH=/work/pylib HF_HOME=/work/hf PYTHONUNBUFFERED=1
python3 loopify.py
T=""; E=""; P=""
if [ "$1" = smoke ]; then T="--max_rows 64 --steps 4 --eval_every 2"; E="--limit 4"; P="smoke_"; fi
D="--data data/gsm8k_train.jsonl --eval_data data/gsm8k_dev200.jsonl"
[ -f runs/${P}br3/bridge.pt ] || python3 train.py --bridge --K 3 $D --out runs/${P}br3 $T
[ -f runs/${P}br_twin/bridge.pt ] || python3 train.py --bridge --twin --K 1 $D --out runs/${P}br_twin $T
python3 eval.py --check --adapter runs/${P}br3 --passes 1 2 3
python3 eval.py --tag ${P}br3 --adapter runs/${P}br3 --sets gsm8k250 --passes 1 2 3 $E
python3 eval.py --tag ${P}br_twin --adapter runs/${P}br_twin --sets gsm8k250 --passes 1 $E
echo "ALL DONE"
