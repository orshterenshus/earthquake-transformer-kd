#!/usr/bin/env bash
# After the 500K run: full accuracy metrics on final models, then the
# teacher-scale-KD experiment (architecture-vs-learning question).
ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
PROJ="/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
cd "$PROJ"
MASTER="experiments/generalization.log"
FILTER="pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|Compiled the loaded|cuDNN kernels|ptxas|redzone|TensorFloat"
until grep -q "PROJECT TRAINING COMPLETE" "$MASTER" 2>/dev/null; do sleep 300; done

# 1. full accuracy metrics (precision/F1/pick-% + CPU) on the two key students
for STU in flagship_final_500k flagship_v2_res2; do
  echo ">>> [$(date '+%H:%M:%S')] accuracy metrics: $STU" | tee -a "$MASTER"
  "$ENV/python.exe" -u scripts/eval_accuracy.py --student "experiments/$STU/student_model.h5" 2>&1 \
    | grep --line-buffered -viE "$FILTER" | tee "experiments/$STU/accuracy.log" \
    | grep --line-buffered -E "precision|recall|f1|within|cpu_ms|false_alarm" >> "$MASTER" || true
done

# 2. teacher-scale KD experiment (architecture vs learning)
NAME=teacher_scale_kd
echo ">>> [$(date '+%H:%M:%S')] training $NAME" | tee -a "$MASTER"
mkdir -p "experiments/$NAME"
"$ENV/python.exe" -u scripts/train.py --config "config/$NAME.yaml" 2>&1 \
  | grep --line-buffered -viE "$FILTER" | tee "experiments/$NAME/train.log" \
  | grep --line-buffered -E "^epoch|logged as|student parameters" >> "$MASTER" \
  || echo "!!! $NAME FAILED" | tee -a "$MASTER"
echo "NIGHT-6 COMPLETE — ALL OPEN QUESTIONS ANSWERED" | tee -a "$MASTER"
