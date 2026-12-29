#!/bin/bash
# sae_layers.sh TOKENS.bin FEATURES TRAIN_TOKENS BLOCK ...   one SAE per block, in turn: record, train, delete the recording. K=64: active features per token.
# Goes on where it stopped; a block that fails does not stop the others. STEERLAB_ACTS: where the recording lies (6,144 bytes a token; /dev/shm/x: RAM). `touch $STEERLAB_DATA/pause` lets it wait before the next block
H=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); D=${STEERLAB_DATA:-$H/work}; A=${STEERLAB_ACTS:-$D/acts}; PY=${PYTHON:-python3}; [ $# -ge 4 ] || { sed -n 2,3p "$0"; exit 1; }
X=$(readlink -f "$1"); F=$2; TT=$3; shift 3; mkdir -p "$D/saes" "$D/logs" "$A"; need=$(( $(stat -c %s "$X")*1536 ))
for b in "$@"; do
  while [ -e "$D/pause" ]; do sleep 3; done
  o=$D/saes/b${b}_$((F/1024))k.pt; [ -s "$o" ] && { echo "block $b: there already"; continue; }
  r=$A/layer$b; mkdir -p "$r"; have=$(df --output=avail -B1 "$A" | tail -1); [ "$have" -gt "$need" ] || { echo "block $b: $((have>>30)) GiB free, $((need>>30)) needed"; continue; }
  t=$(date +%s); bash "$H/tools/capture.sh" "$X" "$r" "$b" > "$D/logs/cap_b$b.log" 2>&1; t2=$(date +%s)
  [ "$(stat -c %s "$r/b$b.f16" 2>/dev/null || echo 0)" -ge $((need*99/100)) ] || { echo "block $b: the recording is not complete"; tail -2 "$D/logs/cap_b$b.log"; rm -f "$r/b$b.f16"; continue; }
  (cd "$H/tools" && $PY train.py "$r/b$b.f16" "$o" --n "$F" --k "${K:-64}" --tokens "$TT" --batch 8192) > "$D/logs/train_b$b.log" 2>&1; tail -1 "$D/logs/train_b$b.log"
  (cd "$H/tools" && $PY describe.py "$o" "$r/b$b.f16" "$X" "${o%.pt}.jsonl.gz") 2>&1 | tail -1; rm -f "$r/b$b.f16"
  echo "block $b: recorded in $((t2-t)) s, trained in $(( $(date +%s)-t2 )) s" | tee -a "$D/ledger.txt"
done
