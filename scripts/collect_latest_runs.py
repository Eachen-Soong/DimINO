from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def iter_latest_run_links(runs_root: Path):
    for path in runs_root.rglob("latest"):
        if path == runs_root / "latest":
            continue
        if path.is_symlink() or path.is_dir():
            yield path


def make_link_name(runs_root: Path, latest_path: Path) -> str:
    relative_parent = latest_path.parent.relative_to(runs_root)
    return "__".join(relative_parent.parts) + "__latest"


def collect_latest_runs(runs_root: Path, output_dir: Path, *, clear: bool) -> int:
    if clear and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for latest_path in sorted(iter_latest_run_links(runs_root)):
        link_name = make_link_name(runs_root, latest_path)
        link_path = output_dir / link_name
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        link_path.symlink_to(latest_path.resolve())
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect all latest run directories under runs/ into runs/latest/ as symlinks."
    )
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-clear", action="store_true", help="Do not clear the output directory before linking.")
    args = parser.parse_args()

    runs_root = args.runs_root.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir is not None else (runs_root / "latest")
    count = collect_latest_runs(runs_root, output_dir, clear=not args.no_clear)
    print(f"Collected {count} latest run links into {output_dir}")


if __name__ == "__main__":
    main()
