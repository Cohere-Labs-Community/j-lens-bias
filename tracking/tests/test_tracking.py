import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import historical
import launch
import metrics
import pytest
import runtime


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    for k in [*runtime.ALLOWED, "RANK", "HF_TOKEN", "JLENS_METRICS_FILE"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    monkeypatch.setattr(runtime, "STORE", tmp_path / "state")


def test_dotenv(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "wandb_api_key='local-only'\nWANDB_PROJECT=test\nHF_TOKEN=omit\nWANDB_BASE_URL=https://invalid.example\n"
    )
    monkeypatch.setenv("WANDB_PROJECT", "override")
    before = os.getenv("WANDB_BASE_URL")
    assert runtime.settings() == ("online", "override", None)
    assert os.environ["WANDB_API_KEY"] == "local-only"
    assert "HF_TOKEN" not in os.environ
    assert os.getenv("WANDB_BASE_URL") == before


def test_modes(monkeypatch):
    assert runtime.settings()[0] == "offline"
    monkeypatch.setenv("WANDB_MODE", "online")
    with pytest.raises(RuntimeError):
        runtime.settings()
    for mode, rank in [("disabled", "0"), ("offline", "1")]:
        monkeypatch.setenv("WANDB_MODE", mode)
        monkeypatch.setenv("RANK", rank)
        with runtime.tracking("test", "test", "test", "ver", {}, []) as run:
            assert run is None


def test_single_writer_resume_and_secrets(monkeypatch):
    import wandb

    calls = []
    monkeypatch.setenv("WANDB_API_KEY", "secret-test-key")

    def fake_init(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            url="https://wandb.ai/test", summary={}, finish=lambda **kwargs: None
        )

    monkeypatch.setattr(wandb, "init", fake_init)
    for i in range(2):
        with runtime.tracking("study", "group", "validation", "frozen", {"n": 4}, []) as run:
            assert (run is None) == (i == 1)
    assert len(calls) == 1 and calls[0]["resume"] == "allow"
    assert calls[0]["settings"].console == "off"
    assert "secret-test-key" not in runtime.receipt("study", "frozen").read_text()


def test_interrupted_does_not_commit(monkeypatch):
    import wandb

    monkeypatch.setattr(
        wandb, "init", lambda **kw: SimpleNamespace(summary={}, finish=lambda **kw: None)
    )
    with pytest.raises(ValueError), runtime.tracking("test", "x", "validation", "ver", {}, []):
        raise ValueError("test")
    assert not runtime.receipt("test", "ver").exists()


def test_aggregate_only():
    jobs = historical.validated()
    assert len(jobs) == len({j[0] for j in jobs}) == 15
    grouped = {name: values for name, _, _, values, _ in jobs}
    assert grouped["exp6-das-bbq"]["gate/C_S"] == pytest.approx(0.5541497368377714)
    assert grouped["exp6-das-winogender"]["gate/C_S"] == pytest.approx(0.7762583025617578)
    assert all(
        grouped["exp6-das-" + k]["verdict/failed_control_match"] for k in ("bbq", "winogender")
    )
    assert all(len(v) == 64 for _, _, _, _, v in jobs)


def test_metrics(tmp_path, monkeypatch):
    dest = tmp_path / "events"
    monkeypatch.setenv("JLENS_METRICS_FILE", str(dest))
    monkeypatch.setenv("RANK", "1")
    metrics.log({"test/val": 0.1})
    assert not dest.exists()
    monkeypatch.setenv("RANK", "0")
    metrics.log({"test/val": 0.2})
    assert json.loads(dest.read_text()) == {"test/val": 0.2}
    for invalid in [{"data": "raw text"}, {"accuracy": float("nan")}, {"bad key": 1}]:
        with pytest.raises(ValueError):
            metrics.log(invalid)


def test_launcher(tmp_path, monkeypatch):
    dest = tmp_path / "events"
    dest.touch()
    monkeypatch.setenv("WANDB_API_KEY", "do-not-inherit")
    logs = []
    code = 'import os; assert "WANDB_API_KEY" not in os.environ; open(os.environ["JLENS_METRICS_FILE"],"w").write(\'{"score":1}\\n\')'
    launch.invoke([sys.executable, "-c", code], SimpleNamespace(log=logs.append), dest)
    assert logs[0] == {"score": 1} and logs[-1]["runtime/exit_code"] == 0
    with pytest.raises(SystemExit) as exc:
        launch.invoke([sys.executable, "-c", "raise SystemExit(7)"], None, dest)
    assert exc.value.code == 7


def test_monitor_options():
    root = Path(__file__).resolve().parents[2]
    for script in ["watch_tpu_top.sh", "attach_tmux.sh"]:
        path = root / "prior-work/studies/tpu" / script
        command = subprocess.check_output([path, "--dry-run"], text=True)
        assert (
            "tpu-v6e-4-host" in command
            and "us-central1-a" in command
            and "softwhere" not in command
        )
        assert (
            subprocess.run(
                [path, "--session", "evil;exit", "--dry-run"],
                check=False,
                capture_output=True,
            ).returncode
            != 0
        )
        assert ".env.example" not in command
