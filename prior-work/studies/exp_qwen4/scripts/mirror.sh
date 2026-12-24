#!/usr/bin/env bash
# Keep restartable shards local. Run in a terminal on the workstation.
set -eu
cd "$(dirname "$0")/../.."
path=results/qwen4
until [[ -f "$path/manifests/complete.json" ]]; do
    if exp_qwen4/scripts/cloud.sh sync; then
        date -u
        if [[ -f "$path/logs/status.json" ]]; then
            cat "$path/logs/status.json"
        fi
        if [[ -f "$path/manifests/complete.json" ]]; then break; fi
        if grep -Eq 'ChildFailedError|Traceback \(most recent call last\)|OutOfMemoryError' "$path/logs/run.log"; then
            echo "Check the mirrored run.log and worker status" >&2
            exit 1
        fi
    else
        echo "Sync failed, retrying" >&2
    fi
    sleep 180
done
# One final pass covers files closed while rsync enumerated the last batch.
exp_qwen4/scripts/cloud.sh sync
