#!/bin/bash
# Guards the box while our run (process group $1) works. Every 10 s:
#  GPU >= 80 C -> pause our run (SIGSTOP) until it cools to <= 68 C, then resume (SIGCONT).
#  GPU >= 87 C, GPU mem > 11.6 GB, MemAvailable < 3 GB or load > 40 -> stop our run for good.
PG=$1; LOG=$2; PAUSED=0
while kill -0 -- -$PG 2>/dev/null; do
  T=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1)
  GM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  MA=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  LD=$(awk '{print int($1)}' /proc/loadavg)
  echo "$(date +%T) temp=${T}C gpu_mem=${GM}MiB mem_avail=${MA}MiB load=${LD} paused=$PAUSED" >> "$LOG"
  R=""
  [ "$T" -ge 87 ] && R="gpu temp $T"
  [ "$GM" -gt 11600 ] && R="gpu mem $GM"
  [ "$MA" -lt 3000 ] && R="ram avail $MA"
  [ "$LD" -gt 40 ] && R="load $LD"
  if [ -n "$R" ]; then echo "$(date +%T) WATCHDOG STOP: $R" | tee -a "$LOG"; kill -CONT -- -$PG; kill -TERM -- -$PG; sleep 20; kill -KILL -- -$PG 2>/dev/null; exit 1; fi
  if [ $PAUSED = 0 ] && [ "$T" -ge 80 ]; then kill -STOP -- -$PG; PAUSED=1; echo "$(date +%T) pause: temp $T" >> "$LOG"; fi
  if [ $PAUSED = 1 ] && [ "$T" -le 68 ]; then kill -CONT -- -$PG; PAUSED=0; echo "$(date +%T) resume: temp $T" >> "$LOG"; fi
  sleep 10
done
