"""Cache a fixed, public snapshot and verify the Safetensors index and file sizes."""
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open

MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"

if __name__ == "__main__":
    meta = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True)
    assert meta.sha == REVISION
    expected = {f.rfilename: f.size for f in meta.siblings}
    print(f"Downloading {MODEL}@{REVISION}, {sum(expected.values())/1e9:.2f} GB")
    root = Path(snapshot_download(MODEL, revision=REVISION, max_workers=6))
    for filename, size in expected.items():
        if (root / filename).stat().st_size != size:
            raise ValueError(f"Incorrect file size for {filename}")
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    files = set(index.values())
    for filename in files:
        with safe_open(root / filename, framework="pt", device="cpu") as tensors:
            assert set(tensors.keys()) == {key for key, part in index.items() if part == filename}, filename
    print(f"Verified {len(files)} shards and {len(index)} indexed tensors in {root}")
