#!/bin/bash
# Pointer-chasing probe (criteria fixed in advance: README "ทดลองเพิ่ม: pointer chasing"). Phase 1 recipe unchanged
# (LoRA r16 + zero-init gate, layers 8-15, K=3) vs its unlooped twin (K=1), seeds 0 1 2, all on the same GPU.
# Per seed: train both, then hop_eval (1,800 items) at loop 1/2/3 and the twin. Verdict: python3 hop_report.py
# Reruns skip finished training runs (run.json) and finished evals, and resume evals from their .part files.
#   docker run -d --name loop-hop --gpus all -v /root/loop_surgery_eval:/work -w /work \
#     --entrypoint bash vllm/vllm-openai:latest run_hop.sh [smoke]
set -eo pipefail
export PYTHONPATH=/work/pylib HF_HOME=/work/hf PYTHONUNBUFFERED=1
T=""; E=""; P=""; SEEDS="0 1 2"
if [ "$1" = smoke ]; then T="--max_rows 160 --steps 10 --eval_every 5"; E="--limit 8"; P="smoke_"; SEEDS="0"; fi
D="--data data/hop_train.jsonl --eval_data data/hop_dev.jsonl"
for s in $SEEDS; do
  tw=${P}hop_s${s}_twin; lp=${P}hop_s${s}_k3
  [ -f runs/$tw/run.json ] || python3 train.py --K 1 --seed $s $D --out runs/$tw $T
  [ -f runs/$lp/run.json ] || python3 train.py --K 3 --seed $s $D --out runs/$lp $T
  if [ "$s" = 0 ]; then python3 eval.py --check --adapter runs/$lp --passes 1 3; fi
  [ -f results/$tw/n1.json ] || python3 eval.py --tag $tw --adapter runs/$tw --sets hop_eval --passes 1 $E
  [ -f results/$lp/n3.json ] || python3 eval.py --tag $lp --adapter runs/$lp --sets hop_eval --passes 1 2 3 $E
done
python3 hop_report.py results $P
echo "ALL DONE"
