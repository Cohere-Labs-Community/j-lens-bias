# Kaggle cell 1 - materialize the embedded config, then run the frozen pilot driver.
# No broad try/except: real tracebacks must reach the Kaggle log.
import json
import os
import pathlib
import subprocess
import sys

CONFIG_TEXT = r"""#__CONFIG_JSON__#"""

PAYLOAD = pathlib.Path("/kaggle/working/payload")
CONFIG = pathlib.Path("/kaggle/working/config.json")
CONFIG.parent.mkdir(parents=True, exist_ok=True)
json.loads(CONFIG_TEXT)          # fail before any write if the embedded config is invalid
CONFIG.write_text(CONFIG_TEXT, encoding="utf-8")
if not (PAYLOAD / "src" / "bbq_jpp" / "runner.py").is_file():
    raise RuntimeError("bbq_jpp.runner missing from unpacked payload")

env = dict(os.environ)
env["PYTHONPATH"] = str(PAYLOAD / "src")
result = subprocess.run(
    [sys.executable, "-m", "bbq_jpp.runner", "--config", "config.json"],
    cwd="/kaggle/working",
    env=env,
)
print(json.dumps({"runner_returncode": result.returncode}))
if result.returncode != 0:
    raise SystemExit(result.returncode)
