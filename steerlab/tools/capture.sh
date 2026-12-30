#!/bin/bash
# capture.sh IDS.bin OUTDIR BLOCKS(29 or 19,29) [WINDOW]   what the mixer behind these blocks reads, fp16 [tokens][3072] in OUTDIR/b<block>.f16. Loads only the blocks it needs (ALL=1: all). The server has to be off
H=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd); E=${STEERLAB_ENGINE:-$(cd "$H/../../.." && pwd)}; M=${MODEL:-$E/models/Mistral-5-Nano}; BIN=${STEERLAB_BIN:-$E/build_mistral5/m5_run}; mkdir -p "$2"; W=${4:-8192}
[ -x "$BIN" ] || { echo "no $BIN: build the engine first (bash src/models/mistral5/build.sh)"; exit 1; }
# the last block loaded has to be one without experts (the engine's staging asks for it)
top=$(python3 - "$M" "$3" <<'P'
import json,sys
p=json.load(open(sys.argv[1]+'/params.json'))['hybrid_layer_pattern']; b=[p[i+1:i+2]=='E' for i,c in enumerate(p) if c in 'M*']; n=max(map(int,sys.argv[2].split(',')))+2
while n<len(b) and b[n-1]: n+=1
print(n)
P
) || exit 1
[ "${ALL:-0}" = 1 ] || export M5_TOP_BLOCKS=$top; echo "blocks loaded: ${M5_TOP_BLOCKS:-all}"
[ -n "$CUDA_VISIBLE_DEVICES" ] || export CUDA_VISIBLE_DEVICES=${QE_DEVICES:-0}   # m5_run takes every card it sees, and a recording needs exactly one
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} QE_DEVICES=0 M5_LANE_STEP=1 M5_LANE_WORKERS=${M5_LANE_WORKERS:-16} M5_LANE_SHARE=11 M5_SWAP_VALUE=1 M5_HOME_ANY=1; [ -n "$M5_HOME_NODES" ] && export M5_HOME_NODES
exec ${STEERLAB_CPUS:+taskset -c $STEERLAB_CPUS} "$BIN" --model "$M" --ctx $((W+64)) --kv ram --chunk 8192 --capture "$1" "$2" "$W" --cap-blocks "$3"
