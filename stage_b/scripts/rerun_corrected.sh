#!/usr/bin/env bash
# Re-run every evaluation with the corrected teacher (E,N,Z order, deterministic)
# on held-out STEAD data. Students are unchanged; K-NET now feeds them Z,N,E.
ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
cd "/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
LOG=experiments/corrected_rerun.log
FILTER="pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|cuDNN kernels|ptxas|redzone|TensorFloat|Select TF|Flex|CreateProcess"
run () {  # $1=script  $2=student run
  echo ">>> [$(date '+%H:%M:%S')] $1 on $2" | tee -a $LOG
  "$ENV/python.exe" -u scripts/$1.py --student experiments/$2/student_model.h5 2>&1 \
    | grep -viE "$FILTER" >> $LOG || echo "!!! $1 $2 FAILED" | tee -a $LOG
}
run eval_accuracy    flagship_final_500k
run threshold_sweep  flagship_final_500k
run eval_multidomain flagship_final_500k
run eval_multidomain flagship_v2_res2
run eval_multidomain flagship_v2_nokd
echo "CORRECTED RERUN COMPLETE" | tee -a $LOG
