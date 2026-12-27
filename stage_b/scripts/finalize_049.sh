#!/usr/bin/env bash
# Threshold sweep, quantization and a re-timed accuracy run for the new main model (#049).
ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
cd "/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
RUN=flagship_final_500k_fixedteacher
LOG=experiments/finalize_049.log
FILTER="pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|cuDNN kernels|ptxas|redzone|TensorFloat|Select TF|Flex|CreateProcess"
for s in threshold_sweep quantize eval_accuracy; do
  echo ">>> [$(date '+%H:%M:%S')] $s on $RUN" | tee -a $LOG
  "$ENV/python.exe" -u scripts/$s.py --student experiments/$RUN/student_model.h5 \
     --config config/$RUN.yaml 2>&1 | grep -viE "$FILTER" >> $LOG || echo "!!! $s FAILED" | tee -a $LOG
done
cp experiments/threshold_sweep.json experiments/threshold_sweep_$RUN.json
echo "FINALIZE COMPLETE" | tee -a $LOG
