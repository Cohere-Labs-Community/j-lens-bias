"""Check the copy-ready GitHub bodies without network access or a .git directory."""

import csv
import re
from urllib.parse import urlsplit

from common import BASE, OUT, digest, read

ROOT = BASE.parent
PR = ROOT / "docs/pr/qwen4-r-lens"
COMMENTS = sorted((PR / "comments").glob("*.md"))
BODIES = [PR / "PR_DESCRIPTION.md", *COMMENTS]
REPO = "https://github.com/Cohere-Labs-Community/j-lens-bias"
PIN = "c38797f52c1aa53e54883ad0262e77a8fe5034ab"
PREFIX = f"{REPO}/blob/{PIN}/"


def test_order_and_handoff():
    guide = (PR / "README.md").read_text()
    assert PIN in guide and "mayank/qwen4-r-lens" in guide and "jpp-vs-jlens" in guide
    assert len(COMMENTS) == 10 and COMMENTS[-1].name == "10-final-report.md"
    names = re.findall(r"\]\(comments/([^)]+)\)", guide)
    assert names == [p.name for p in COMMENTS]
    for i, p in enumerate(COMMENTS, 1):
        assert p.name.startswith(f"{i:02}-")
        assert p.read_text().startswith(f"## {i:02} / 10")
        assert f"| {i:02} |" in BODIES[0].read_text()
    for path in (PR / "README.md", ROOT / "docs/experiments/qwen4-r-lens/PROGRESS.md"):
        for href in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if "://" not in href:
                assert (path.parent / href.split("#")[0]).exists(), href


def test_github_bodies_and_evidence():
    images = []
    tables = set()
    for body in BODIES:
        text = body.read_text()
        assert 0 < len(text.encode()) < 65_536
        assert PREFIX in text
        assert not re.search(
            r"TODO|TBD|EVIDENCE_REV|\{\{|issuecomment-|/home/|file://", text
        )
        assert (
            text.count("<details>")
            == text.count("</details>")
            == text.count("<summary>")
        )
        assert text.count("\x60\x60\x60") % 2 == 0 and text.count("$$") % 2 == 0
        for equation in re.findall(r"\$\$(.*?)\$\$|\$([^$\n]+)\$", text, re.DOTALL):
            math = "".join(equation)
            assert math.strip() and math.count("{") == math.count("}")
        for url in re.findall(r"\]\(([^)]+)\)", text):
            assert url.startswith("https://")
            if url in {f"{REPO}/pull/3", f"{REPO}/pull/4"}:
                continue
            if url.startswith("https://huggingface.co/"):
                assert url.endswith(
                    "/tree/" + read(OUT / "manifests/assets.json")["lens_revision"]
                )
                continue
            assert url.startswith(PREFIX), url
            rel = urlsplit(url.removeprefix(PREFIX)).path
            assert ".." not in rel and ((ROOT / rel).is_file() or (ROOT.parent.parent / rel).is_file()), rel
            if rel.startswith("results/qwen4/tables/"):
                tables.add(rel)
        for url in re.findall(r"!\[[^]]+\]\(([^)]+)\)", text):
            assert url.endswith(".png?raw=true")
            assert f"[Open figure]({url.removesuffix('?raw=true')})" in text
            images.append(urlsplit(url.removeprefix(PREFIX)).path)
    assert sorted(images) == sorted(
        str(p.relative_to(ROOT)) for p in (OUT / "figures").glob("*.png")
    )
    assert tables == {str(p.relative_to(ROOT)) for p in (OUT / "tables").glob("*.csv")}


def test_headline_numbers_and_verdict():
    with (OUT / "tables/contrasts.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["population"] == "occupation"
            and r["rank"] == "256"
            and r["mode"] == "raw"
        ]
    assert len(rows) == 3
    for path in [BODIES[0], COMMENTS[4], COMMENTS[9]]:
        body = path.read_text().replace("−", "-")
        for row in rows:
            if row["term"] == "22-30" and path == BODIES[0]:
                continue
            for key in ("contrast", "low", "high"):
                assert f"{float(row[key]):.5f}" in body
    report = COMMENTS[9].read_text()
    assert all(
        label in report
        for label in ("Unsupported", "Exploratory", "Unresolved", "Verified")
    )
    assert digest(OUT / "archives/qwen4-measurements.tar.gz") in COMMENTS[3].read_text()
