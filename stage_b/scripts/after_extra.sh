#!/usr/bin/env bash
# Runs res_1 (#017) after the extra run (combo_light_att) has finished,
# i.e. after "ALL RUNS DONE (incl. extra)" appears in the master log.

ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
PROJ="/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"

cd "$PROJ"
MASTER="experiments/night_queue.log"

until grep -q "ALL RUNS DONE" "$MASTER" 2>/dev/null; do
    sleep 300
done

NAME="res_1"
echo ""                                                     | tee -a "$MASTER"
echo ">>> [$(date '+%H:%M:%S')] starting extra run 2: $NAME" | tee -a "$MASTER"
mkdir -p "experiments/$NAME"
"$ENV/python.exe" -u scripts/train.py --config "config/$NAME.yaml" 2>&1 \
  | grep --line-buffered -viE "pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|Compiled the loaded|cuDNN kernels|ptxas|redzone|TensorFloat" \
  | tee "experiments/$NAME/train.log" \
  | grep --line-buffered -E "^epoch|RESULTS|logged as|compression|speedup" >> "$MASTER" \
  || echo "!!! $NAME FAILED" | tee -a "$MASTER"
echo "<<< [$(date '+%H:%M:%S')] finished: $NAME"            | tee -a "$MASTER"
echo "NIGHT SESSION FULLY COMPLETE"                          | tee -a "$MASTER"
