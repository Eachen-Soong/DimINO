from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
DIMINO_ROOT = REPO_ROOT / "DimINO"


def ensure_project_imports() -> None:
    desired_order = [PROJECT_ROOT, REPO_ROOT]
    if DIMINO_ROOT.exists():
        desired_order.append(DIMINO_ROOT)
    for path in reversed(desired_order):
        if not path.exists():
            continue
        raw = str(path)
        if raw in sys.path:
            sys.path.remove(raw)
        sys.path.insert(0, raw)


def resolve_project_path(path: str | Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    if raw.parts and raw.parts[0] == PROJECT_ROOT.name:
        return REPO_ROOT / raw
    if raw.exists():
        return raw.resolve()
    return PROJECT_ROOT / raw


def load_yaml(path: str | Path) -> Any:
    resolved = resolve_project_path(path)
    with resolved.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp) or {}


def write_yaml(path: str | Path, payload: Any) -> None:
    resolved = resolve_project_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as fp:
        yaml.safe_dump(payload, fp, sort_keys=False)
