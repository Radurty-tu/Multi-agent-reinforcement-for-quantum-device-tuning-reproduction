"""End-to-end CLI regressions: train -> save -> standalone evaluate.py, for every trainer family."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[1]


def _run(args, tmp):
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    out = subprocess.run([sys.executable, *args], cwd=tmp, env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout


COMMON = ["--env", "stub", "--n-dots", "2", "--no-barriers", "--num-envs", "4", "--img-size", "16",
          "--eval-trials", "2", "--device", "cpu", "--out", "."]


@pytest.mark.parametrize("script,extra", [
    ("train_offpolicy.py", ["--algo", "maddpg", "--env-steps", "200", "--eval-every", "100"]),
    ("train_offpolicy.py", ["--algo", "facmac", "--env-steps", "200", "--eval-every", "100"]),
    ("train_dreamer.py", ["--env-steps", "200", "--eval-every", "100", "--buffer-steps", "400"]),
])
def test_train_then_standalone_evaluate(tmp_path, script, extra):
    run = f"r-{script[:-3]}-{extra[1] if extra[0] == '--algo' else 'dreamer'}"
    _run([str(REPO / "scripts" / script), *COMMON, *extra, "--run-id", run], tmp_path)
    assert (tmp_path / run / "best.pt").exists() and (tmp_path / run / "evals.jsonl").exists()
    out = _run([str(REPO / "scripts" / "evaluate.py"), str(tmp_path / run / "best.pt"), "--env", "stub",
                "--trials", "2", "--max-steps", "2", "--device", "cpu"], tmp_path)
    assert "2 dots" in out
    rec = json.loads((tmp_path / run / "eval_best.jsonl").read_text().splitlines()[-1])
    assert rec["trials"] == 2 and len(rec["score_curve"]) == 2 and rec["device"] == "cpu"


@pytest.mark.parametrize("extra", [
    ["--gamma", "0.9", "--gae-lambda", "0"],
    ["--critic", "centralized"],
    ["--recurrent"],
    ["--encoder", "transformer"],
])
def test_ppo_extensions_train_then_standalone_evaluate(tmp_path, extra):
    run = "r-ppo-extension"
    _run([str(REPO / "scripts/train.py"), *COMMON, *extra, "--tunnel-coupling",
          "--iterations", "2", "--rollout-steps", "2", "--minibatch-size", "8",
          "--update-epochs", "1", "--max-steps", "2", "--eval-every", "2", "--run-id", run], tmp_path)
    _run([str(REPO / "scripts/evaluate.py"), str(tmp_path / run / "best.pt"), "--env", "stub",
          "--trials", "2", "--max-steps", "3", "--device", "cpu"], tmp_path)
    result = json.loads((tmp_path / run / "eval_best.jsonl").read_text().splitlines()[-1])
    assert result["trials"] == 2 and result["tunnel_coupling"] is True and result["device"] == "cpu"
    meta = json.loads((tmp_path / run / "config.json").read_text())
    assert meta["env_config"]["autoreset"] == (extra[0] not in ("--gamma", "--recurrent"))
