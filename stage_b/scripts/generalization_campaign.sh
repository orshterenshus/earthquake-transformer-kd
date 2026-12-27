#!/usr/bin/env bash
# Generalization campaign:
#   1. wait for flagship_v2 (running) + dataset downloads to finish
#   2. train flagship_v3 (enc3_res2, most-compressed candidate) at full scale
#   3. multi-domain generalization eval of all 3 flagship students + teacher
# All students are trained on STEAD only; other domains are held-out tests.
ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
PROJ="/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
cd "$PROJ"
MASTER="experiments/generalization.log"
DL_LOG="C:/Users/ORSHTE~1/AppData/Local/Temp/claude/C--Users-Or-Shterenshus-Desktop/977ed003-5e68-4690-adbf-036a0730c56c/tasks/bsf50nrqf.output"
FILTER="pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|Compiled the loaded|cuDNN kernels|ptxas|redzone|TensorFloat"

echo "==== GENERALIZATION CAMPAIGN: $(date '+%m-%d %H:%M:%S') ====" | tee -a "$MASTER"

# 1. wait for flagship_v2 to finish
echo ">>> waiting for flagship_v2_res2..." | tee -a "$MASTER"
until grep -q "logged as" experiments/flagship_v2_res2/train.log 2>/dev/null; do sleep 120; done
echo ">>> flagship_v2 done" | tee -a "$MASTER"

# 2. wait for downloads (INSTANCE is the long pole)
echo ">>> waiting for dataset downloads..." | tee -a "$MASTER"
until grep -q "ALL DATASET DOWNLOADS COMPLETE" "$DL_LOG" 2>/dev/null; do sleep 180; done
echo ">>> downloads done" | tee -a "$MASTER"

# 3. train flagship_v3 (enc3_res2, full scale)
NAME=flagship_v3_enc3res2
echo ">>> [$(date '+%H:%M:%S')] training $NAME" | tee -a "$MASTER"
mkdir -p "experiments/$NAME"
"$ENV/python.exe" -u scripts/train.py --config "config/$NAME.yaml" 2>&1 \
  | grep --line-buffered -viE "$FILTER" | tee "experiments/$NAME/train.log" \
  | grep --line-buffered -E "^epoch|logged as" >> "$MASTER" \
  || echo "!!! $NAME FAILED" | tee -a "$MASTER"

# 4. multi-domain eval of all three flagship students
for STU in flagship_full flagship_v2_res2 flagship_v3_enc3res2; do
  echo ">>> [$(date '+%H:%M:%S')] multi-domain eval: $STU" | tee -a "$MASTER"
  "$ENV/python.exe" -u scripts/eval_multidomain.py \
      --student "experiments/$STU/student_model.h5" 2>&1 \
    | grep --line-buffered -viE "$FILTER" | tee "experiments/$STU/multidomain.log" \
    | grep --line-buffered -E "===|recall|P_mae|S_mae|rate|COMBINED" >> "$MASTER" \
    || echo "!!! $STU eval FAILED" | tee -a "$MASTER"
done

echo "==== GENERALIZATION CAMPAIGN COMPLETE: $(date '+%H:%M:%S') ====" | tee -a "$MASTER"
