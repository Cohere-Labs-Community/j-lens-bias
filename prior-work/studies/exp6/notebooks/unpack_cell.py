# Kaggle cell 0 - unpack and verify the embedded payload, then install pinned runtime.
# Template: scripts/build_kaggle.py replaces the two marked placeholder lines.
import base64
import hashlib
import io
import json
import pathlib
import subprocess
import sys
import tarfile

HARNESS_B64 = (
#__HARNESS_B64_LINES__#
)

FILE_HASHES = json.loads(r"""#__FILES_MAP__#""")

PAYLOAD = pathlib.Path("/kaggle/working/payload")
EXPECTED = set(FILE_HASHES)
blob = base64.b64decode("".join(HARNESS_B64), validate=True)
with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
    members = tar.getmembers()
    names = [m.name for m in members]
    if len(names) != len(set(names)):
        raise RuntimeError("duplicate harness member")
    if set(names) != EXPECTED:
        raise RuntimeError("unexpected harness member set: " + repr(sorted(set(names) ^ EXPECTED)))
    PAYLOAD.mkdir(parents=True, exist_ok=True)
    for member in members:
        if not member.isfile() or member.issym() or member.islnk():
            raise RuntimeError("non-regular harness member: " + member.name)
        rel = pathlib.PurePosixPath(member.name)
        if rel.is_absolute() or ".." in rel.parts:
            raise RuntimeError("unsafe harness member: " + member.name)
        data = tar.extractfile(member).read()
        if hashlib.sha256(data).hexdigest() != FILE_HASHES[member.name]:
            raise RuntimeError("harness digest mismatch: " + member.name)
        target = PAYLOAD / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

if not (PAYLOAD / "requirements-runtime.txt").is_file():
    raise RuntimeError("embedded runtime requirements missing")

subprocess.run(
    [sys.executable, "-m", "pip", "install", "--no-input", "--disable-pip-version-check",
     "-r", str(PAYLOAD / "requirements-runtime.txt")],
    check=True,
)

sys.path.insert(0, str(PAYLOAD / "src"))
import bbq_jpp  # noqa: E402

print(json.dumps({"harness_files": len(EXPECTED), "bbq_jpp": bbq_jpp.__version__}))
