#!/usr/bin/env bash
# Repeat of #055 (rep2), then evaluate it next to #055.
R=flagship_shiftaug_scratch_500k_rep2
ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
cd "/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="D:\seisbench" PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH" PYTHONUNBUFFERED=1
"$ENV/python.exe" scripts/train.py --config config/$R.yaml > experiments/$R.log 2>&1 || { echo "TRAINING FAILED"; exit 1; }
L=experiments/eval_$R.log
"$ENV/python.exe" -u scripts/shift_robustness.py --students $R flagship_shiftaug_scratch_500k --out experiments/shift_robustness_$R.json >> $L 2>&1
"$ENV/python.exe" -u scripts/eval_crossdomain.py --students $R flagship_shiftaug_scratch_500k --out experiments/crossdomain_$R.json >> $L 2>&1
for s in eval_accuracy eqt_style_detection threshold_sweep; do
  "$ENV/python.exe" -u scripts/$s.py --student experiments/$R/student_model.h5 --config config/$R.yaml >> $L 2>&1
done
cp experiments/threshold_sweep.json experiments/threshold_sweep_$R.json
"$ENV/python.exe" -u scripts/eval_knet.py --student experiments/$R/student_model.h5 --config config/$R.yaml >> $L 2>&1
cp experiments/cross_domain_results.json experiments/knet_$R.json
echo "EVAL COMPLETE"
