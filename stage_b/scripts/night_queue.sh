#!/usr/bin/env bash
# Night experiment queue — runs all configs sequentially, one after another.
# Each run trains, evaluates, and auto-logs to EXPERIMENT_LOG.md.
# A crashed run does not stop the queue.

ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
PROJ="/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"

cd "$PROJ"
MASTER="experiments/night_queue.log"
mkdir -p experiments

QUEUE=(no_lstm res_2 encoder_4 tiny alpha_03 alpha_09 alpha_10 combo_light combo_full)

echo "=================================================" | tee -a "$MASTER"
echo "NIGHT QUEUE STARTED: $(date '+%Y-%m-%d %H:%M:%S')"   | tee -a "$MASTER"
echo "Queue: ${QUEUE[*]}"                                   | tee -a "$MASTER"
echo "=================================================" | tee -a "$MASTER"

for NAME in "${QUEUE[@]}"; do
    echo ""                                                          | tee -a "$MASTER"
    echo ">>> [$(date '+%H:%M:%S')] starting: $NAME"                 | tee -a "$MASTER"
    mkdir -p "experiments/$NAME"
    "$ENV/python.exe" -u scripts/train.py --config "config/$NAME.yaml" 2>&1 \
      | grep --line-buffered -viE "pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|Compiled the loaded|cuDNN kernels|ptxas|redzone|TensorFloat" \
      | tee "experiments/$NAME/train.log" \
      | grep --line-buffered -E "^epoch|RESULTS|logged as|compression|speedup" >> "$MASTER" \
      || echo "!!! $NAME FAILED — continuing to next" | tee -a "$MASTER"
    echo "<<< [$(date '+%H:%M:%S')] finished: $NAME"                 | tee -a "$MASTER"
done

echo ""                                                    | tee -a "$MASTER"
echo "=================================================" | tee -a "$MASTER"
echo "NIGHT QUEUE COMPLETE: $(date '+%Y-%m-%d %H:%M:%S')"  | tee -a "$MASTER"
echo "=================================================" | tee -a "$MASTER"
