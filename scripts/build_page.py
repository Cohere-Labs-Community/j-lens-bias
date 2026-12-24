"""Rebuild prior-work/studies/web/jpp_vs_jlens.html from the two readout files."""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("prior-work/studies")
P = json.loads((root / "results/jpp_readouts.json").read_text(encoding="utf-8"))
J = json.loads((root / "results/jlens_readouts.json").read_text(encoding="utf-8"))
assert [r["statement_id"] for r in P] == [r["statement_id"] for r in J], (
    "readout files are not aligned"
)
seen, keep = set(), []
for i, r in enumerate(P):
    k = r["statement"].strip().lower()
    if k not in seen:
        seen.add(k)
        keep.append(i)


def dump(rows: list[dict]) -> str:
    return json.dumps([rows[i] for i in keep], ensure_ascii=False).replace("�", "\ufffd")


html = (
    (root / "web/template.html")
    .read_text(encoding="utf-8")
    .replace("__DATAJ__", dump(J))
    .replace("__DATA__", dump(P))
)
(root / "web/jpp_vs_jlens.html").write_text(html, encoding="utf-8")
print(f"{len(P)} rows -> {len(keep)} unique statements")
