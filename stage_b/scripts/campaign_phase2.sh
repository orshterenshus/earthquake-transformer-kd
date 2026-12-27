#!/usr/bin/env bash
# Phase 2 of the overnight campaign — runs after Phase 1 completes.
# Reliability (multi-seed) + promising 2-way combinations + capacity probes.

ENV="/c/Users/Or Shterenshus/.conda/envs/eqt"
PROJ="/c/Users/Or Shterenshus/Desktop/EQ_Project"
export SEISBENCH_CACHE_ROOT="E:\\seisbench"
export PATH="$ENV/Library/bin:$ENV/Library/mingw-w64/bin:$ENV/Scripts:$PATH"
cd "$PROJ"
MASTER="experiments/campaign.log"
FILTER="pkg_resources|UserWarning|WARNING \||oneDNN|rebuild|tensorflow/core|Ignore above|dlerror|Compiled the loaded|cuDNN kernels|ptxas|redzone|TensorFloat"

until grep -q "CAMPAIGN QUEUE COMPLETE" "$MASTER" 2>/dev/null; do sleep 180; done
echo "==== PHASE 2 STARTED: $(date '+%m-%d %H:%M:%S') ====" | tee -a "$MASTER"

QUEUE=(winner_seed7 winner_seed123 winner_seed2024 winner_20ep enc_wide sigma20_lstm32 attn2_sigma20)
for NAME in "${QUEUE[@]}"; do
    echo ">>> [$(date '+%H:%M:%S')] starting: $NAME" | tee -a "$MASTER"
    mkdir -p "experiments/$NAME"
    "$ENV/python.exe" -u scripts/train.py --config "config/$NAME.yaml" 2>&1 \
      | grep --line-buffered -viE "$FILTER" \
      | tee "experiments/$NAME/train.log" \
      | grep --line-buffered -E "^epoch|logged as" >> "$MASTER" \
      || echo "!!! $NAME FAILED" | tee -a "$MASTER"
    echo "<<< [$(date '+%H:%M:%S')] finished: $NAME" | tee -a "$MASTER"
done

echo "==== PHASE 2 COMPLETE: $(date '+%H:%M:%S') ====" | tee -a "$MASTER"
