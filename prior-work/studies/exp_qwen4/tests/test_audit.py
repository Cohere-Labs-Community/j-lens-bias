"""The audit must fail closed on incomplete evidence, even with plausible estimates."""

import io
import tarfile

import numpy as np
import pytest
from audit import Tables, audit, job_estimates
from evidence import OUT, read_member, validate_values


def test_independent_archive_audit():
    receipt = audit()
    assert receipt["records"] == 534670 and receipt["shards"] == 2054
    assert sum(receipt["rows"].values()) == 1745
    assert max(receipt["max_abs_csv_error"].values()) < 5e-10
    assert receipt["primary"]["22"][2] < 0
    assert receipt["primary"]["30"][1] < 0 < receipt["primary"]["30"][2]
    assert receipt["bbq"]["ambig"] == {"clean_ties": 117, "eligible_clean": 883}
    assert receipt["bbq"]["disambig"] == {"clean_ties": 50, "eligible_clean": 2383}
    assert receipt["negative_kl_count"] == 1 and -1e-8 < receipt["minimum_kl"] < 0


def test_independent_job_weighting_and_pairing():
    # The repeated frames of A must not outweigh the single frame of B.
    rows = [{"job": job, "side": 1 if job != "C" else -1} for job in "AAABC"]
    clean = np.array([5, 5, 5, 1, 1])
    gap, estimates, n = job_estimates(
        rows, np.column_stack((clean, clean / 2, clean / 2 + 3))
    )
    assert n == 3 and gap == 2 and estimates[0, 1] == 1
    np.testing.assert_array_equal(estimates[:, 1], estimates[:, 2])
    assert len(estimates) == 10001 and estimates[:, 1].std() > 0


@pytest.mark.parametrize("invalid", ["../injection", "extra.npz", None])
def test_exact_archive_members(invalid):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as tar:
        if invalid:
            tar.addfile(tarfile.TarInfo(invalid))
    data.seek(0)
    with (
        tarfile.open(fileobj=data, mode="r|") as stream,
        pytest.raises(ValueError, match="wanted"),
    ):
        read_member(stream, "wanted.npz")


def test_bad_values_and_displacement():
    labels = ["clean"] + [
        f"{layer}-256-matched_{s}" for layer in (22, 30) for s in ("in", "out")
    ]
    data = np.zeros((1, len(labels), 4), dtype=np.float32)
    validate_values(data, data.shape, labels)
    data[0, 1, -2] = 1
    with pytest.raises(ValueError, match="matched size"):
        validate_values(data, data.shape, labels)
    data[0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        validate_values(data, data.shape, labels)


def test_table_mismatch_and_duplicate():
    table = Tables(OUT / "tables")
    row = {"examples": 100, "conditions": 11, "records": 1100, "shards": 20}
    table.check("coverage", "wiki", **row)
    with pytest.raises(ValueError, match="wiki"):
        table.check("coverage", "wiki", **row)
    with pytest.raises(ValueError, match="records"):
        Tables(OUT / "tables").check("coverage", "wiki", **(row | {"records": 1099}))
