#!/usr/bin/env python3
"""Execute one experiment and append a provenance-rich JSONL ledger record."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(command: list[str]) -> str:
    result = subprocess.run(["git", *command], cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--ledger", default="experiments/ledger.jsonl")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command:
        parser.error("an experiment command is required after --")

    config_path = (ROOT / args.config).resolve()
    output_path = (ROOT / args.output).resolve()
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    git_sha_before = git(["rev-parse", "HEAD"])
    git_dirty_before = bool(git(["status", "--porcelain"] ))
    start_utc = utc_now()
    start = time.perf_counter()
    environment = os.environ.copy()
    environment["EXPERIMENT_RUN_ID"] = run_id
    process = subprocess.run(command, cwd=ROOT, env=environment, check=False)
    runtime = time.perf_counter() - start
    end_utc = utc_now()

    status = "success" if process.returncode == 0 and output_path.exists() else "failed"
    artifact_hashes = {str(output_path.relative_to(ROOT)): sha256(output_path)} if output_path.exists() else {}
    record = {
        "run_id": run_id,
        "command": shlex.join(command),
        "config_path": str(config_path.relative_to(ROOT)),
        "config_sha256": sha256(config_path),
        "seed": args.seed,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "runtime_seconds": runtime,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": sys.version,
        },
        "git_sha": git_sha_before,
        "git_dirty": git_dirty_before,
        "git_dirty_after": bool(git(["status", "--porcelain"])),
        "exit_code": process.returncode,
        "output_path": str(output_path.relative_to(ROOT)),
        "artifact_sha256": artifact_hashes,
        "status": status,
        "notes": "",
    }
    ledger_path = (ROOT / args.ledger).resolve()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps(record, indent=2, sort_keys=True))
    raise SystemExit(process.returncode if status == "success" else 1)


if __name__ == "__main__":
    main()
