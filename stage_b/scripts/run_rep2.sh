#!/usr/bin/env bash
# Replicate of #046 (corrected teacher), then the same held-out + cross-domain evaluation.
ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
cd "/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
export PYTHONUNBUFFERED=1
RUN=flagship_v2_res2_fixedteacher_rep2
"$ENV/python.exe" scripts/train.py --config config/$RUN.yaml > experiments/$RUN.log 2>&1 \
  || { echo "!!! training FAILED" | tee -a experiments/$RUN.log; exit 1; }
LOG=experiments/eval_rep2.log
FILTER="pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|cuDNN kernels|ptxas|redzone|TensorFloat|Select TF|Flex|CreateProcess"
for s in eval_accuracy eqt_style_detection eval_multidomain; do
  echo ">>> [$(date '+%H:%M:%S')] $s on $RUN" | tee -a $LOG
  "$ENV/python.exe" -u scripts/$s.py --student experiments/$RUN/student_model.h5 2>&1 \
    | grep -viE "$FILTER" >> $LOG || echo "!!! $s FAILED" | tee -a $LOG
done
echo "REP2 COMPLETE" | tee -a $LOG
