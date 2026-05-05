from __future__ import annotations

from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import yaml

PACKAGE_ROOT = __package__ or "models"

MODEL_SPECS = {
    "FNO": {"module": f"{PACKAGE_ROOT}.configs.fno", "config_cls": "FNOConfig", "builder": "build_model"},
    "FFNO": {"module": f"{PACKAGE_ROOT}.configs.ffno", "config_cls": "FFNOConfig", "builder": "build_model"},
    "LSM_2D": {"module": f"{PACKAGE_ROOT}.configs.lsm_2d", "config_cls": "LSM2DConfig", "builder": "build_model"},
    "CRNO2d": {"module": f"{PACKAGE_ROOT}.configs.crno2d", "config_cls": "CRNO2dConfig", "builder": "build_model"},
    "WNO2d": {"module": f"{PACKAGE_ROOT}.configs.wno2d", "config_cls": "WNO2dConfig", "builder": "build_model"},
    "WNO_old2d": {"module": f"{PACKAGE_ROOT}.configs.wno_old2d", "config_cls": "WNOOld2dConfig", "builder": "build_model"},
}

MODEL_ALIASES = {
    "FNO": "FNO",
    "DIMFNO": "FNO",
    "FFNO": "FFNO",
    "F_FNO": "FFNO",
    "F-FFNO": "FFNO",
    "LSM": "LSM_2D",
    "LSM_2D": "LSM_2D",
    "CROP": "CRNO2d",
    "CRNO2D": "CRNO2d",
    "CRNO2d": "CRNO2d",
    "WNO": "WNO2d",
    "WNO2D": "WNO2d",
    "WNO2d": "WNO2d",
    "WNO_OLD": "WNO_old2d",
    "WNO_OLD2D": "WNO_old2d",
    "WNO_old": "WNO_old2d",
    "WNO_old2d": "WNO_old2d",
}


def _load_spec(name: str):
    canonical = canonical_model_name(name)
    spec = MODEL_SPECS[canonical]
    module = import_module(spec["module"])
    config_cls = getattr(module, spec["config_cls"])
    build_fn = getattr(module, spec["builder"])
    return canonical, config_cls, build_fn


def canonical_model_name(name: str) -> str:
    key = (name or "").strip()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    key_up = key.upper()
    if key_up in MODEL_ALIASES:
        return MODEL_ALIASES[key_up]
    raise ValueError(f"Unsupported model '{name}'. Available: {', '.join(sorted(MODEL_SPECS))}")


def available_models() -> list[str]:
    return sorted(MODEL_SPECS.keys())


def default_model_config(name: str) -> Dict[str, Any]:
    _, config_cls, _ = _load_spec(name)
    return asdict(config_cls())


def _from_mapping(name: str, payload: Mapping[str, Any] | None):
    canonical, config_cls, _ = _load_spec(name)
    return canonical, config_cls.from_mapping(dict(payload or {}))


def build_model(name: str, payload: Mapping[str, Any] | None = None):
    canonical, cfg = _from_mapping(name, payload)
    _, _, build_fn = _load_spec(canonical)
    return build_fn(cfg)


def parse_model_section(model_section: Any, default_name: str = "FNO") -> Tuple[str, Dict[str, Any]]:
    if isinstance(model_section, str):
        return canonical_model_name(model_section), {}

    if isinstance(model_section, dict):
        name = model_section.get("name", default_name)
        cfg = model_section.get("config")
        if cfg is None:
            cfg = model_section.get("params")
        if cfg is None:
            cfg = model_section.get("args")
        if cfg is None:
            cfg = {}
        if not isinstance(cfg, dict):
            raise ValueError("model.config (or model.params) must be a mapping.")
        return canonical_model_name(str(name)), cfg

    return canonical_model_name(default_name), {}


def load_model_yaml(path: str | Path) -> Tuple[str, Dict[str, Any]]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as fp:
        raw = yaml.safe_load(fp) or {}
    if not isinstance(raw, dict):
        raise ValueError("Model yaml must be a mapping")
    if "model" in raw:
        return parse_model_section(raw["model"])
    return parse_model_section(raw)


def extract_model_config_from_hparams(hparams: Mapping[str, Any], model_name: str) -> Dict[str, Any]:
    canonical = canonical_model_name(model_name)

    raw_model = hparams.get("model") if isinstance(hparams, Mapping) else None
    if isinstance(raw_model, dict):
        nested_name, nested_cfg = parse_model_section(raw_model, default_name=canonical)
        if nested_name == canonical:
            return nested_cfg

    default_keys = set(default_model_config(canonical).keys())
    out: Dict[str, Any] = {}
    for key, value in hparams.items():
        if key in default_keys:
            out[key] = value
    return out
