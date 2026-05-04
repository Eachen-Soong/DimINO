from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import ensure_project_imports, resolve_project_path

ensure_project_imports()

from train import train_one_task


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resume training from an existing experiment run directory."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Experiment run directory such as runs/task/model/method/20260504-123456",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional config path override. Defaults to <run-dir>/config.snapshot.yaml",
    )
    args = parser.parse_args()

    run_dir = resolve_project_path(args.run_dir)
    config_path = resolve_project_path(args.config) if args.config is not None else run_dir / "config.snapshot.yaml"
    latest_checkpoint = run_dir / "latest.pt"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config snapshot: {config_path}")
    if not latest_checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint to resume from: {latest_checkpoint}")

    train_one_task(config_path, resume=run_dir)


if __name__ == "__main__":
    main()
