import re
from urllib.parse import unquote

from common import BASE, MAN, dataset, digest, read, verify
from schedule import TASKS, interventions, select


def test_relative_links():
    root = BASE.parent
    docs = root / "docs/experiments/qwen4-r-lens"
    paths = [BASE / "README.md", *docs.glob("*.md")]
    assert {p.name for p in docs.glob("*.md")} == {
        "PLAN.md",
        "PROGRESS.md",
        "INFRASTRUCTURE.md",
        "METHODOLOGY.md",
        "RESULTS.md",
        "AUDIT.md",
    }
    for path in paths:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if "://" not in link:
                assert (path.parent / unquote(link.split("#")[0])).exists(), (
                    path,
                    link,
                )


def test_frozen_handoff():
    p = read(MAN / "protocol.json")
    assert p["transfer_fraction"] == 1 and p["secondary"]
    assert p["bootstrap"] == 10000 and max(p["padding_max_abs"].values()) == 0
    verify(BASE / "uv.lock", p["lock"])
    for name, h in p["code"].items():
        verify(BASE / "src" / name, h)
    for name, h in p["inputs"].items():
        verify(MAN / (name + ".json"), h)
    rows = dataset()
    for task in TASKS:
        spec = p["tasks"][task]
        assert spec["labels"] == interventions(task)
        ids = [key for u in spec["units"] for key in u["ids"]]
        assert len(ids) == len(set(ids)) == spec["examples"]
        assert set(ids) == {r["id"] for r in select(rows, task, 1)}
    if (MAN / "complete.json").exists():
        assert read(MAN / "complete.json")["protocol"] == digest(MAN / "protocol.json")
