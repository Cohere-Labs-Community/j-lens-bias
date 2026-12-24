"""Publish links only, never private SDK state or example payloads."""

import json
from pathlib import Path
from urllib.parse import urlparse

from runtime import STORE


def main():
    data = json.loads((STORE / "verified.json").read_text())
    lines = [
        "# Verified W&B runs",
        "",
        "[Tracking instructions](README.md)",
        "",
        "Links come from the authenticated API. Project access may be required. Historical runs are imports of saved aggregate results.",
    ]
    for label, historical in [("Qwen4 R-lens", False), ("Historical summaries", True)]:
        lines.extend(["", "## " + label, "", "| Run | Type |", "|---|---|"])
        for entry in sorted(data, key=lambda r: r["name"]):
            if (entry["kind"] == "historical") != historical:
                continue
            if not entry["name"].startswith(("historical-", "qwen4-")):
                continue
            url = urlparse(entry["url"])
            if url.scheme != "https" or url.hostname != "wandb.ai" or url.query or url.username:
                raise ValueError("Unexpected W&B link")
            lines.append(f"| [{entry['name']}]({entry['url']}) | {entry['kind']} |")
    Path(__file__).with_name("RUNS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
