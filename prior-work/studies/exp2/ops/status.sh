#!/usr/bin/env bash
# Instance side: one line of run status, for a person or a polling loop on the laptop.
#
#   bash ~/j-lens-bias-project/exp2/ops/status.sh <RUN_TAG>
#   ssh ubuntu@<ip> 'bash ~/j-lens-bias-project/exp2/ops/status.sh full'
#
# The line starts with one of:
#   RUNNING  the notebook is executing; cell, section, cache rows, minutes since the last row, GPU
#   DONE     papermill exited 0 and the results bundle exists
#   FAILED   papermill exited non-zero; the last error line from papermill.log follows
#   NONE     no run with this tag has started
# A long stage and a wedged one look the same in a log. Rows going stale while the GPU is
# busy is a slow stage. Stale rows with an idle GPU is the stall signature: dump the stack with
#   sudo ~/j-lens-bias-project/.venv/bin/py-spy dump --pid $(pgrep -f '[i]pykernel_launcher' | head -1)
set -uo pipefail
TAG=$1
PERSIST=$(cat ~/.exp2_persist 2>/dev/null || echo "$HOME/exp2-persist")
OUT="$PERSIST/runs/$TAG"
[ -d "$OUT" ] || { echo "NONE no run dir $OUT"; exit 0; }

STATE=$(systemctl --user show "exp2-$TAG" -p ActiveState --value 2>/dev/null)
RESULT=$(systemctl --user show "exp2-$TAG" -p Result --value 2>/dev/null)
CELLS=$(python3 - "$OUT/executed.ipynb" <<'EOF' 2>/dev/null
import json, sys
try:
    nb = json.load(open(sys.argv[1]))
except Exception:
    print("cell ?/? [starting]"); sys.exit()
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
done = sum(c.get("metadata", {}).get("papermill", {}).get("status") == "completed" for c in code)
section = "start"
for c in nb["cells"]:
    status = c.get("metadata", {}).get("papermill", {}).get("status")
    if c["cell_type"] == "markdown":
        for line in "".join(c["source"]).splitlines():
            if line.startswith("## "):
                section = line[3:].strip()[:40]
    if c["cell_type"] == "code" and status in ("running", "pending"):
        break
print(f"cell {done}/{len(code)} [{section}]")
EOF
)
ROWS=0; AGE="-"
if [ -f "$OUT/cache.jsonl" ]; then
  ROWS=$(wc -l < "$OUT/cache.jsonl" | tr -d ' ')
  AGE=$(( ($(date +%s) - $(stat -c %Y "$OUT/cache.jsonl")) / 60 ))
fi
GPU=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null \
      | awk -F', ' '{printf "gpu=%s%% mem=%sMiB", $1, $2}')

if [ "$STATE" = "active" ] || [ "$STATE" = "activating" ]; then
  echo "RUNNING $CELLS rows=$ROWS stale=${AGE}min $GPU"
elif [ -d "$OUT/bundle" ] && [ "$RESULT" != "exit-code" ]; then
  echo "DONE $CELLS rows=$ROWS bundle=$(ls "$OUT/bundle" | wc -l | tr -d ' ') files"
elif [ -n "$STATE" ] && [ "$STATE" != "inactive" ] || [ "$RESULT" = "exit-code" ]; then
  ERR=$(grep -E "Error|Exception" "$OUT/papermill.log" 2>/dev/null | tail -1 | cut -c1-200)
  echo "FAILED $CELLS rows=$ROWS state=$STATE/$RESULT ${ERR:-see $OUT/papermill.log}"
else
  echo "FAILED $CELLS rows=$ROWS no unit and no bundle; see $OUT/papermill.log"
fi
