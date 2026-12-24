"""Check the pinned model files against Hub LFS digests and the R-out weights."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from common import CONFIG, INDEX, LENS, LFILE, LREV, LSHA, MAN, read, save, verify
from download import MODEL, REVISION


def paths(offline=True):
    model = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=offline))
    lens = Path(hf_hub_download(LENS, LFILE, revision=LREV, local_files_only=offline))
    verify(model / "config.json", CONFIG)
    verify(model / "model.safetensors.index.json", INDEX)
    verify(lens, LSHA)
    return model, lens


def main():
    model, lens = paths(False)
    metadata = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True)
    weights = read(model / "model.safetensors.index.json")["weight_map"]
    names = set(weights.values())
    sha = {f.rfilename: f.lfs.sha256 for f in metadata.siblings if f.rfilename in names}
    if metadata.sha != REVISION or set(sha) != names or len(names) != 33 or len(weights) != 1466:
        raise ValueError("Unexpected Qwen4 model index")
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda name: verify(model / name, sha[name]), sorted(names)))
    save(
        MAN / "assets.json",
        dict(
            model=MODEL,
            revision=REVISION,
            shards=sha,
            config=CONFIG,
            index=INDEX,
            lens=LENS,
            lens_file=LFILE,
            lens_revision=LREV,
            lens_sha256=LSHA,
        ),
        frozen=True,
    )
    print(f"Verified {len(sha)} model files and {lens.name}", flush=True)


if __name__ == "__main__":
    main()
