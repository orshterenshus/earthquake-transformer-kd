#!/usr/bin/env bash
# Train one config, then run the held-out + EQT-rule + cross-domain evaluation on it.
#   bash scripts/train_and_eval.sh <experiment_name>      (config/<experiment_name>.yaml)
RUN=$1
ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
cd "/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
export PYTHONUNBUFFERED=1
"$ENV/python.exe" scripts/train.py --config config/$RUN.yaml > experiments/$RUN.log 2>&1 \
  || { echo "!!! training FAILED" | tee -a experiments/$RUN.log; exit 1; }
LOG=experiments/eval_$RUN.log
FILTER="pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|cuDNN kernels|ptxas|redzone|TensorFloat|Select TF|Flex|CreateProcess"
for s in eval_accuracy eqt_style_detection eval_multidomain threshold_sweep; do
  echo ">>> [$(date '+%H:%M:%S')] $s on $RUN" | tee -a $LOG
  "$ENV/python.exe" -u scripts/$s.py --student experiments/$RUN/student_model.h5 2>&1 \
    | grep -viE "$FILTER" >> $LOG || echo "!!! $s FAILED" | tee -a $LOG
done
echo "$RUN COMPLETE" | tee -a $LOG
