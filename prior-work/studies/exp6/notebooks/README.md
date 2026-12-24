# Notebook templates

`scripts/build_kaggle.py` renders these templates into a two-cell `run.ipynb`.
They are templates, not runnable notebooks: the two `#__...__#` placeholder lines
in `unpack_cell.py` are replaced with the base64 payload and the per-file SHA-256 map.

- `unpack_cell.py` — decode the embedded `tar.gz`, reject unexpected/unsafe members,
  verify every digest, install `requirements-runtime.txt`, put `src` on `sys.path`.
- `run_cell.py` — invoke `python -m bbq_jpp.runner --config config.json` and propagate
  the exit code without swallowing the traceback.

The notebook contains no Kaggle credential and no HF token literal; the runner resolves
its own HF token at runtime.
