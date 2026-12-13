"""Run directories: runs/<timestamp>-<name>/ with config.json and copied artifacts."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def environment() -> dict:
    import mlx_lm
    return {"python": sys.version.split()[0], "mlx_lm": mlx_lm.__version__,
            "platform": platform.platform(), "git_commit": git_commit()}


def new_run(name: str, config: dict) -> Path:
    run = RUNS / f"{datetime.now():%Y%m%d-%H%M%S}-{name}"
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "config.json", {"name": name, "created": datetime.now().isoformat(),
                                     "env": environment(), **config})
    return run


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def copy_data(run: Path, data_dir: Path) -> None:
    dst = run / "data"
    dst.mkdir(exist_ok=True)
    for p in data_dir.glob("*.jsonl"):
        shutil.copy(p, dst / p.name)
