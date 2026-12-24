# Four-chip operating guide

GCP project `<GCP_PROJECT>`, TPU host `<TPU_VM_NAME>`, zone `<GCP_ZONE>`, machine `ct6e-standard-4t`, model `FLEX_START`, duration 604800 s (168 hours). Checked RUNNING on 13 December 2026. Scheduled DELETE on **20 December 2026 at 07:01 IST** (01:31:12 UTC), including boot disk. Recheck before use. Experiment cap 48 hours.

```bash
gcloud compute instances describe "$TPU_VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE" --format='yaml(id,status,machineType,scheduling,resourceStatus.scheduling)'
gcloud compute ssh "$TPU_VM_NAME" --project="$GCP_PROJECT" --zone="$GCP_ZONE"
cd ~/j-lens-tpu
df -h .
pgrep -af '[t]orchrun' || true
uv --version
.venv/bin/python -V
# Only on idle chips
./run.sh check_tpu.py
./run.sh qwen_tpu.py "The capital of France is"
```

Environment uses uv 0.13.15, Python 3.12.16, torch-tpu 0.3.0, torch 2.15.0+cpu, libtpu 0.0.54 and transformers 5.27.1. Verified four-chip BF16 matmul and all-reduce. Earlier smoke test returned token 11751, “ Paris”, on all ranks. The launcher uses identical inputs, tensor-parallel routed experts and host-mapped n-grams.

## Pinned public snapshots under ~/.cache/huggingface/hub

- Qwen/Qwen4-35B-A3B at `c93e56b88723044caa5fb44d752795e41f7a0cc8`, 33 shards, 1,466 tensors. SHA-256 config.json `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`. SHA-256 model.safetensors.index.json `0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947`.
- [lyraaaa/qwen4-rs-lenses](https://huggingface.co/lyraaaa/qwen4-rs-lenses), CC BY 4.0, revision `0f135a32ebef0648c67e27a196bbfc778ae971ee`. File `qwen4-35b-a3b/r-lens/lens.pt`, SHA-256 `af29ca39cd51ef850c46226d44bf96f20beb51577dbf5d283328c022b76fe630`. Verified 39 FP32 maps, 2048 × 2048. Load weights only on CPU.

## Recovery

Use [runner commands](../../../exp_qwen4/README.md) to deploy into `~/j-lens-tpu/research`, check status, sync and resume. Keep the original runtime intact. Before restarting verify host identity, disk, workers, logs, deadline and local mirror. Relaunch missing units only with matching hashes. Keep incompatible manifests separate. After deletion regenerate tables and figures from the workstation mirror.

## Completed run and monitoring

The run completed on 13 December 2026 at 12:16 IST. The TPU was left running and idle with the `j-lens` tmux session active. Use `make tpu-tmux` for the split shell, `make tpu-top` for an inline dashboard or `make tpu-top-window` for a desktop terminal. See [monitoring commands and environment isolation](../../../../../tracking/README.md). The remote monitoring tools are tpu-top 0.2.0 and tpu-info 0.14.2. The display tool carries its own JAX and libtpu 0.0.53.3. The inference venv retained libtpu 0.0.54. No API keys or .env files were copied to the host by the monitoring setup.
