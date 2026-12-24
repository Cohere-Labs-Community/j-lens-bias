"""Package the verified workstation mirror without prompts, paths, weights or logs."""

import gzip
import tarfile
from io import BytesIO

from study import audit

from common import CACHE, MAN, RAW, digest, save
from shards import complete


def package():
    plan, protocol = audit()
    destination = CACHE / "qwen4-measurements.tar.gz"
    tmp = destination.with_suffix(".tmp")
    count = 0
    with (
        open(tmp, "wb") as out,
        gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as stream,
    ):
        with tarfile.open(fileobj=stream, mode="w|") as bundle:
            for task, spec in sorted(plan["tasks"].items()):
                for i, _ in enumerate(spec["units"]):
                    raw = RAW / f"{task}-{i:05}.npz"
                    if not complete(raw, protocol):
                        raise ValueError(raw.name)
                    for path in (raw, raw.with_suffix(".json")):
                        info = tarfile.TarInfo("results/qwen4/raw/" + path.name)
                        data = path.read_bytes()
                        info.size = len(data)
                        info.mode = 0o600
                        bundle.addfile(info, BytesIO(data))
                    count += 1
    save(
        MAN / "observations.json",
        dict(
            shards=count,
            protocol=protocol,
            archive=destination.name,
            sha256=digest(tmp),
            bytes=tmp.stat().st_size,
        ),
        frozen=True,
    )
    tmp.replace(destination)
    print(count, destination, digest(destination))


if __name__ == "__main__":
    package()
