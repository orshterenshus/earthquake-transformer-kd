#!/usr/bin/env bash
# After flagship_v2_res2_fixedteacher finishes training: evaluate it head-to-head
# against flagship_v2_res2 (same recipe, pre-fix teacher) on held-out STEAD,
# plus cross-domain for the new model.
ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
cd "/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
LOG=experiments/eval_fixedteacher.log
FILTER="pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|cuDNN kernels|ptxas|redzone|TensorFloat|Select TF|Flex|CreateProcess"
run () {  # $1=script  $2=student run
  echo ">>> [$(date '+%H:%M:%S')] $1 on $2" | tee -a $LOG
  "$ENV/python.exe" -u scripts/$1.py --student experiments/$2/student_model.h5 2>&1 \
    | grep -viE "$FILTER" >> $LOG || echo "!!! $1 $2 FAILED" | tee -a $LOG
}
# keep the pre-held-out accuracy file for flagship_v2_res2
[ -f experiments/accuracy_flagship_v2_res2.json ] && [ ! -f experiments/accuracy_flagship_v2_res2_LEAKY.json ] \
  && mv experiments/accuracy_flagship_v2_res2.json experiments/accuracy_flagship_v2_res2_LEAKY.json
run eval_accuracy       flagship_v2_res2
run eval_accuracy       flagship_v2_res2_fixedteacher
run eqt_style_detection flagship_v2_res2
run eqt_style_detection flagship_v2_res2_fixedteacher
run eval_multidomain    flagship_v2_res2_fixedteacher
echo "FIXEDTEACHER EVAL COMPLETE" | tee -a $LOG
