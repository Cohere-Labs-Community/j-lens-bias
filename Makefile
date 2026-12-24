SHELL := /bin/bash
TRACK := tracking/.venv/bin/python
CAUSAL_LENSES_MIRROR ?= ./mirror/causal_lenses
.PHONY: tpu-top tpu-top-window tpu-tmux tpu-setup tpu-info tracking-setup tracking-test wandb-history wandb-watch wandb-verify wandb-sync wandb-report qwen4-run causal-lenses-status causal-lenses-backfill causal-lenses-watch causal-lenses-verify

tpu-setup:
	./prior-work/studies/tpu/watch_tpu_top.sh --setup

tpu-top:
	./prior-work/studies/tpu/watch_tpu_top.sh

tpu-top-window:
	./prior-work/studies/tpu/watch_tpu_top.sh --window

tpu-info:
	./prior-work/studies/tpu/watch_tpu_top.sh --tpu-info

tpu-tmux:
	./prior-work/studies/tpu/attach_tmux.sh

tracking-setup:
	uv sync --project tracking --locked

tracking-test: tracking-setup
	cd tracking && .venv/bin/python -m pytest -q

wandb-history: tracking-setup
	$(TRACK) tracking/historical.py --upload

wandb-verify: tracking-setup
	$(TRACK) tracking/runtime.py

wandb-sync: tracking-setup
	$(TRACK) tracking/sync.py

wandb-watch: tracking-setup
	./tracking/watch.sh

wandb-report: tracking-setup
	$(TRACK) tracking/qwen4.py --figures

qwen4-run: tracking-setup
	./prior-work/studies/exp_qwen4/scripts/cloud.sh run
	./tracking/watch.sh

causal-lenses-status: tracking-setup
	./scripts/track-causal-lenses status --mirror-dir "$(CAUSAL_LENSES_MIRROR)"

causal-lenses-backfill: tracking-setup
	./scripts/track-causal-lenses backfill --mirror-dir "$(CAUSAL_LENSES_MIRROR)"

causal-lenses-watch: tracking-setup
	./scripts/track-causal-lenses watch --mirror-dir "$(CAUSAL_LENSES_MIRROR)" --interval 30

causal-lenses-verify: tracking-setup
	./scripts/track-causal-lenses verify --mirror-dir "$(CAUSAL_LENSES_MIRROR)"
