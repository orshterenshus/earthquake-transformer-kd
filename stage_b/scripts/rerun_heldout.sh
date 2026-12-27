#!/usr/bin/env bash
# Re-run the four STEAD evaluations on the held-out pool (order[510000:]).
# Requires drives E: (STEAD) and F: (INSTANCE, for the multidomain table).
ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
cd "/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
M=experiments/flagship_final_500k/student_model.h5
LOG=experiments/heldout_rerun.log
FILTER="pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|cuDNN kernels|ptxas|redzone|TensorFloat|Select TF|Flex"
for s in eval_accuracy threshold_sweep quantize eval_multidomain; do
  echo ">>> [$(date '+%H:%M:%S')] $s" | tee -a $LOG
  "$ENV/python.exe" -u scripts/$s.py --student $M 2>&1 | grep -viE "$FILTER" >> $LOG \
    || echo "!!! $s FAILED" | tee -a $LOG
done
echo "HELDOUT RERUN COMPLETE" | tee -a $LOG
