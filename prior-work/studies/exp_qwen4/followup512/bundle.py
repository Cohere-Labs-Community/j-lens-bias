"""Deterministic reviewer archive. Only validated numeric shards and SHA-256 receipts."""

import gzip
import io
import json
import tarfile

from analyze import analyze, validate
from design import META, RUN, check

from common import digest, save


def expected(plan):
    names = []
    for label, units in [("occupation", plan["units"]), ("wiki", plan["wiki"])]:
        names.extend(f"clean-{label}-{i:03}.json" for i in range(len(units)))
    for group in ["observed", "wiki", *(f"control{i}" for i in range(1, 6))]:
        units = plan["wiki"] if group == "wiki" else plan["units"]
        names.extend(
            f"{group}-{i:03}.{ext}"
            for i in range(len(units))
            for ext in ("npz", "json")
        )
    return sorted(names)


def package():
    analyze(full=True)
    plan, runner = validate()
    members = expected(plan)
    check(len(members) == 372 and len(set(members)) == 372, "member count")
    tmp = RUN / "cache/rank512-measurements.tar.gz"
    tmp.parent.mkdir(exist_ok=True)
    with (
        tmp.open("wb") as handle,
        gzip.GzipFile(filename="", fileobj=handle, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w|") as tar,
    ):
        for name in members:
            path = RUN / "raw" / name
            data = path.read_bytes()
            if name.endswith(".json"):
                keys = (
                    {"sha256"} if name.startswith("clean-") else {"sha256", "protocol"}
                )
                check(set(json.loads(data)) == keys, "receipt keys")
            else:
                import numpy as np

                with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
                    check(
                        arrays.files == ["values"]
                        and arrays["values"].dtype == np.float32,
                        "one numeric array",
                    )
            info = tarfile.TarInfo(f"results/qwen4/rank512/raw/{name}")
            info.mode = 0o600
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    save(
        META / "observations.json",
        {
            "runner": runner,
            "archive": tmp.name,
            "sha256": digest(tmp),
            "bytes": tmp.stat().st_size,
            "shards": 164,
            "clean_digests": 44,
        },
        frozen=True,
    )
    print(tmp.name, digest(tmp), tmp.stat().st_size)


if __name__ == "__main__":
    package()
