#!/bin/bash
# Follow-up queue (docs/FOLLOWUP_PROTOCOL_20261124.md): G (grid extension) -> D (2,000 per class) -> T2 (target seed 43).
# Each stage is summarized as soon as it finishes; a failed stage is logged and the queue continues.
set -u
cd "$(dirname "$0")/.."
PY=./.venv-gpu/Scripts/python.exe
export PYTHONPATH=src
LOG=runs/queue_followups_20261124.log

run() {  # config name
  echo "$(date -Iseconds) start $1" >> $LOG
  $PY scripts/run_transfer_screen.py --protocol configs/transfer/$1.json --device cuda --output runs/$1_20261124 \
      > runs/$1_20261124.log 2>&1 || echo "$(date -Iseconds) FAILED $1" >> $LOG
  echo "$(date -Iseconds) end $1" >> $LOG
}
summarize() {  # output name, runs...
  local out=$1; shift
  $PY scripts/summarize_e2b.py "$@" --output runs/$out > runs/$out.log 2>&1 || echo "$(date -Iseconds) FAILED summary $out" >> $LOG
  echo "$(date -Iseconds) summarized $out" >> $LOG
}

# G
for c in g_e2b_weak_relu g_e2b_strong_relu g_e2b_weak_leaky01 g_e2b_strong_leaky01 g_s_svhn_relu g_s_svhn_leaky01; do run $c; done
summarize g_e2b_summary_20261124 runs/e2b_weak_relu_20261123 runs/e2b_weak_leaky01_20261123 runs/e2b_strong_relu_20261123 \
    runs/e2b_strong_leaky01_20261123 runs/ctl_bp_fc3_strong_relu_20261124 runs/ctl_bp_fc3_strong_leaky01_20261124 \
    runs/g_e2b_weak_relu_20261124 runs/g_e2b_weak_leaky01_20261124 runs/g_e2b_strong_relu_20261124 runs/g_e2b_strong_leaky01_20261124
summarize g_s_summary_20261124 runs/s_svhn_relu_20261123 runs/s_svhn_leaky01_20261123 runs/g_s_svhn_relu_20261124 runs/g_s_svhn_leaky01_20261124
$PY scripts/evaluate_corruptions.py --summary runs/g_e2b_summary_20261124/e2b_summary.json --output runs/e3_g_corruptions_20261124 \
    > runs/e3_g_corruptions_20261124.log 2>&1 || echo "$(date -Iseconds) FAILED e3_g" >> $LOG

# D
for c in d2000_e2b_weak_relu d2000_e2b_strong_relu; do run $c; done
summarize d2000_summary_20261124 runs/d2000_e2b_weak_relu_20261124 runs/d2000_e2b_strong_relu_20261124

# T2
for c in t43_e2b_weak_relu t43_e2b_strong_relu t43_e2b_weak_leaky01 t43_e2b_strong_leaky01 t43_s_svhn_relu t43_s_svhn_leaky01; do run $c; done
summarize t43_e2b_summary_20261124 runs/t43_e2b_weak_relu_20261124 runs/t43_e2b_weak_leaky01_20261124 runs/t43_e2b_strong_relu_20261124 \
    runs/t43_e2b_strong_leaky01_20261124
summarize t43_s_summary_20261124 runs/t43_s_svhn_relu_20261124 runs/t43_s_svhn_leaky01_20261124
$PY scripts/pool_target_seeds.py runs/g_e2b_summary_20261124/e2b_summary.json runs/t43_e2b_summary_20261124/e2b_summary.json \
    --output runs/t2_pooled_cifar10_20261124 > runs/t2_pooled_cifar10_20261124.log 2>&1 || echo "$(date -Iseconds) FAILED pool cifar10" >> $LOG
$PY scripts/pool_target_seeds.py runs/g_s_summary_20261124/e2b_summary.json runs/t43_s_summary_20261124/e2b_summary.json \
    --output runs/t2_pooled_svhn_20261124 > runs/t2_pooled_svhn_20261124.log 2>&1 || echo "$(date -Iseconds) FAILED pool svhn" >> $LOG
echo "$(date -Iseconds) queue finished" >> $LOG
