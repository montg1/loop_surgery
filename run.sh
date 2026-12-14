#!/bin/bash
# Phase 1 pod driver (0.8B): setup + downloads (online), then train/eval offline, then serve results on :8000.
# Start from /workspace/loop_surgery:  nohup bash run.sh > run.out 2>&1 &
exec > >(tee -a /workspace/run.log > /proc/1/fd/1) 2>&1
set -euo pipefail
cd /workspace/loop_surgery
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
step() { echo "[run] $(date -u +%T) $*"; }

if [ ! -f .setup_done ]; then
  step "install"
  pip install -q "transformers==5.24.0" "peft==0.22.0" accelerate flash-linear-attention
  python -c "import torch, transformers, peft, fla; print(torch.__version__, transformers.__version__, peft.__version__, fla.__version__, torch.cuda.get_device_name())"
  step "download model + benchmark files"
  python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3.5-0.8B-Base')"
  mkdir -p data/raw
  for f in CyberMetric-500-v1.json CyberMetric-10000-v1.json; do
    curl -sfL -o data/raw/$f https://raw.githubusercontent.com/cybermetric/CyberMetric/main/$f; done
  for f in cti-mcq.tsv cti-rcm.tsv; do
    curl -sfL -o data/raw/$f https://huggingface.co/datasets/AI4Sec/cti-bench/resolve/main/$f; done
  python tasks.py build
  sha256sum data/*.jsonl
  touch .setup_done
fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1   # no network from here on

step "selftests"; python loopify.py; python tasks.py test > /dev/null
for r in "a_noloop 1" "b_loop2 2" "c_loop3 3"; do
  set -- $r
  [ -f runs/$1/adapter_model.safetensors ] || { step "train $1 (K=$2)"; python train.py --K $2 --out runs/$1; }
done
step "cache checks (fp32)"
python eval.py --check --adapter runs/b_loop2 --passes 1 2
python eval.py --check --adapter runs/c_loop3 --passes 1 2 3
step "eval"
python eval.py --tag base
python eval.py --tag a_noloop --adapter runs/a_noloop
python eval.py --tag b_loop2 --adapter runs/b_loop2 --passes 1 2
python eval.py --tag c_loop3 --adapter runs/c_loop3 --passes 1 2 3
python eval.py report
step "ALL DONE"; touch DONE
tar czf /workspace/phase1_results.tgz results runs/*/train_log.jsonl runs/*/run.json runs/*/loop* runs/*/adapter_*
cd /workspace && exec python -m http.server 8000
