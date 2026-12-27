#!/usr/bin/env bash
ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
PROJ="/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
cd "$PROJ"
MASTER="experiments/day_queue.log"
QUEUE=(combo_att_res1 res_2_rerun alpha_03_rerun)
echo "DAY QUEUE STARTED: $(date '+%Y-%m-%d %H:%M:%S') — ${QUEUE[*]}" | tee -a "$MASTER"
for NAME in "${QUEUE[@]}"; do
    echo ">>> [$(date '+%H:%M:%S')] starting: $NAME" | tee -a "$MASTER"
    mkdir -p "experiments/$NAME"
    "$ENV/python.exe" -u scripts/train.py --config "config/$NAME.yaml" 2>&1 \
      | grep --line-buffered -viE "pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|Compiled the loaded|cuDNN kernels|ptxas|redzone|TensorFloat" \
      | tee "experiments/$NAME/train.log" \
      | grep --line-buffered -E "^epoch|logged as" >> "$MASTER" \
      || echo "!!! $NAME FAILED" | tee -a "$MASTER"
    echo "<<< [$(date '+%H:%M:%S')] finished: $NAME" | tee -a "$MASTER"
done
echo "DAY QUEUE COMPLETE: $(date '+%H:%M:%S')" | tee -a "$MASTER"
