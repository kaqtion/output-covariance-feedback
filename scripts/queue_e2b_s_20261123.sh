#!/bin/bash
# Queue for 23 Nov 2026 (PLAN.md Phase 1-2): wait for the KP check, apply its declared reading, regenerate the
# E2b and S configs (float32_stats64 amendment), then run E2b and S one after another and summarize each group.
set -u
cd "$(dirname "$0")/.."
PY=./.venv-gpu/Scripts/python.exe
export PYTHONPATH=src

until grep -q '"status": "completed"\|"status": "failed"' runs/kp_validity_check_20261123/manifest.json 2>/dev/null; do sleep 30; done
if $PY scripts/read_kp_check.py runs/kp_validity_check_20261123 > runs/kp_validity_check_20261123.reading.txt; then
  $PY scripts/make_e2b_configs.py --precision float32_stats64
else
  $PY scripts/make_e2b_configs.py --precision float32_stats64 --without-dkp
fi

for c in e2b_weak_relu e2b_strong_relu e2b_weak_leaky01 e2b_strong_leaky01 s_svhn_relu s_svhn_leaky01; do
  echo "$(date -Iseconds) start $c"
  $PY scripts/run_transfer_screen.py --protocol configs/transfer/$c.json --device cuda --output runs/${c}_20261123 \
      > runs/${c}_20261123.log 2>&1 || echo "$(date -Iseconds) FAILED $c"
  echo "$(date -Iseconds) end $c"
done

$PY scripts/summarize_e2b.py runs/e2b_weak_relu_20261123 runs/e2b_weak_leaky01_20261123 runs/e2b_strong_relu_20261123 \
    runs/e2b_strong_leaky01_20261123 --output runs/e2b_summary_20261123 > runs/e2b_summary_20261123.log 2>&1
$PY scripts/summarize_e2b.py runs/s_svhn_relu_20261123 runs/s_svhn_leaky01_20261123 --output runs/s_summary_20261123 \
    > runs/s_summary_20261123.log 2>&1
$PY scripts/evaluate_corruptions.py --summary runs/e2b_summary_20261123/e2b_summary.json --output runs/e3_corruptions_20261123 \
    > runs/e3_corruptions_20261123.log 2>&1
echo "$(date -Iseconds) queue finished"
