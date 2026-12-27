#!/usr/bin/env bash
# Waits for the night queue to finish, then runs the extra experiment
# combo_light_att (#016) and appends it to the same master log.

ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
PROJ="/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"

cd "$PROJ"
MASTER="experiments/night_queue.log"

# wait until the night queue reports completion (check every 5 minutes)
until grep -q "NIGHT QUEUE COMPLETE" "$MASTER" 2>/dev/null; do
    sleep 300
done

NAME="combo_light_att"
echo ""                                              | tee -a "$MASTER"
echo ">>> [$(date '+%H:%M:%S')] starting extra run: $NAME" | tee -a "$MASTER"
mkdir -p "experiments/$NAME"
"$ENV/python.exe" -u scripts/train.py --config "config/$NAME.yaml" 2>&1 \
  | grep --line-buffered -viE "pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|Compiled the loaded|cuDNN kernels|ptxas|redzone|TensorFloat" \
  | tee "experiments/$NAME/train.log" \
  | grep --line-buffered -E "^epoch|RESULTS|logged as|compression|speedup" >> "$MASTER" \
  || echo "!!! $NAME FAILED" | tee -a "$MASTER"
echo "<<< [$(date '+%H:%M:%S')] finished extra run: $NAME"  | tee -a "$MASTER"
echo "ALL RUNS DONE (incl. extra)"                          | tee -a "$MASTER"
