"""Serial experiment queue with a source freeze (one heavy job at a time).

Reads a plan JSON {"name": ..., "commands": [{"id": ..., "argv": [...]}, ...], "extra_files": [...]}
and runs the commands in order from --cwd (a repo checkout). Before starting, it records
protocol.json with the git commit and SHA-256 of every runtime file (src/qadapt/**/*.py,
scripts/*.py, pyproject.toml, requirements.txt, plus "extra_files" such as estimator checkpoints),
keyed by repo-relative path. The hashes are re-checked before and after every command; any change
stops the queue ("stopped_needs_review"). status.json tracks progress (parent and child pid);
each command logs to its own file. Resuming requires the identical plan (commands, order, extra
files, thread settings) and source; completed ids are skipped. --dry-run is read-only.

    python scripts/run_queue.py plan.json --cwd ../qadapt-repro --out experiments/s5f-queue
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


THREADS = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}   # same as the stage-5 A protocol


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def source_hashes(root: Path, extra):
    files = sorted(list(root.glob("src/qadapt/**/*.py")) + list(root.glob("scripts/*.py"))
                   + [root / "pyproject.toml", root / "requirements.txt"] + [root / e for e in extra])
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan")
    ap.add_argument("--cwd", required=True, help="repo checkout the commands run in")
    ap.add_argument("--out", required=True, help="queue directory (relative to --cwd)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root = Path(args.cwd).resolve()
    plan = json.loads(Path(args.plan).read_text())
    ids = [c["id"] for c in plan["commands"]]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate command ids in plan")
    extra = plan.get("extra_files", [])
    for e in extra:
        if not (root / e).exists():
            raise SystemExit(f"missing extra file {e}")
    hashes = source_hashes(root, extra)
    if args.dry_run:                              # read-only: never creates or mutates queue state
        for cmd in plan["commands"]:
            print("DRY", cmd["id"], " ".join(cmd["argv"]))
        print(f"{len(hashes)} runtime files would be frozen; threads {THREADS}")
        return
    qdir = root / args.out
    qdir.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    proto_path = qdir / "protocol.json"
    manifest = {"commands": plan["commands"], "extra_files": extra, "threads": THREADS}
    if proto_path.exists():
        old = json.loads(proto_path.read_text())
        if old["source_sha256"] != hashes:
            raise SystemExit("source differs from the existing protocol.json; use a new --out for a new protocol")
        if {k: old.get(k) for k in manifest} != manifest:
            raise SystemExit("plan (commands / order / extra files / threads) differs from the existing protocol; "
                             "use a new --out for a new plan")
    else:
        proto_path.write_text(json.dumps({"name": plan.get("name"), "created_utc": now(), "git_commit_at_start": commit,
                                          "cwd": str(root), "source_sha256": hashes, **manifest,
                                          "notes": plan.get("notes")}, indent=2))
    status_path = qdir / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {"completed": []}
    done = {c["id"] for c in status["completed"]}
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONDONTWRITEBYTECODE="1", **THREADS)
    status["parent_pid"] = os.getpid()

    for i, cmd in enumerate(plan["commands"]):
        if cmd["id"] in done:
            continue
        if source_hashes(root, extra) != hashes:
            status.update(status="stopped_needs_review", error=f"source changed before {cmd['id']}")
            status_path.write_text(json.dumps(status, indent=2))
            raise SystemExit(status["error"])
        status.update(status="running", current={"index": i, "id": cmd["id"], "started_utc": now()})
        status_path.write_text(json.dumps(status, indent=2))
        log = qdir / f"{i:02d}-{cmd['id']}.log"
        with open(log, "w") as f:
            child = subprocess.Popen([sys.executable, *cmd["argv"]], cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT)
            status["current"]["child_pid"] = child.pid
            status_path.write_text(json.dumps(status, indent=2))
            rc = child.wait()
        if source_hashes(root, extra) != hashes:
            status.update(status="stopped_needs_review", error=f"source changed during {cmd['id']}")
            status_path.write_text(json.dumps(status, indent=2))
            raise SystemExit(status["error"])
        if rc != 0:
            status.update(status="failed", error=f"{cmd['id']} exited {rc}; see {log.name}")
            status_path.write_text(json.dumps(status, indent=2))
            raise SystemExit(status["error"])
        status["completed"].append({"id": cmd["id"], "finished_utc": now()})
        status_path.write_text(json.dumps(status, indent=2))
        print(f"done {cmd['id']}", flush=True)
    status.update(status="complete", current=None)
    status_path.write_text(json.dumps(status, indent=2))
    print("queue complete", flush=True)


if __name__ == "__main__":
    main()
