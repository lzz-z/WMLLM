import asyncio
import json
import logging
import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml
from rdkit import Chem
from tdc import Oracle

PROJECT_ROOT = Path("/home/lzz")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tdc_util import brics_decompose_mol, ifg_detect_mol_brics  # noqa: E402

logger = logging.getLogger(__name__)

ORACLE_CACHE_DIR = Path(__file__).resolve().parents[1] / "oracle"
ORACLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TDC_ORACLE_CKPT_DIR", str(ORACLE_CACHE_DIR))

ORACLE_FILE_MAP = {
    "SA": ORACLE_CACHE_DIR / "fpscores.pkl",
    "DRD2": ORACLE_CACHE_DIR / "drd2_current.pkl",
    "GSK3B": ORACLE_CACHE_DIR / "gsk3b_current.pkl",
    "JNK3": ORACLE_CACHE_DIR / "jnk3_current.pkl",
}

MOLLM_ROOT = Path("/home/lzz/MOLLM")
if str(MOLLM_ROOT) not in sys.path:
    sys.path.insert(0, str(MOLLM_ROOT))
MOLLM_CONFIG_PATH = MOLLM_ROOT / "problem" / "molecules" / "config.yaml"
MOLLM_ORACLE_DIR = MOLLM_ROOT / "oracle"

DEFAULT_OBJECTIVES = [
    {"name": "sa", "direction": "min"},
    {"name": "drd2", "direction": "min"},
    {"name": "qed", "direction": "max"},
    {"name": "gsk3b", "direction": "min"},
    {"name": "jnk3", "direction": "max"},
]


tools = [
    {
        "type": "function",
        "function": {
            "name": "analyzer",
            "description": "Analyze BRICS/IFG fragment information for the given SMILES, mirroring run_brics_demo.py.",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of SMILES to analyze.",
                    },
                    "addition_rule": {
                        "type": "boolean",
                        "description": "Whether to enable the BRICS addition_rule for finer-grained fragments.",
                        "default": False,
                    },
                    "focus": {
                        "type": "string",
                        "description": "Optional note highlighting properties or targets of interest.",
                    },
                },
                "required": ["smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluater",
            "description": "Call TDC Oracles to compute multi-objective metrics such as SA, DRD2, QED, GSK3B, and JNK3, and report threshold attainment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of SMILES to evaluate.",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional labels used to record molecule provenance or strategy.",
                    },
                },
                "required": ["smiles"],
            },
        },
    },
]


@lru_cache(maxsize=None)
def _get_oracle(name: str) -> Oracle:
    logger.info("Initialising TDC Oracle: %s", name)
    return Oracle(name=name)


def _format_float(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    return value


def _build_metadata(tool_name: str, stdout: str, status: str = "success") -> Dict[str, Any]:
    return {
        "tool_name": tool_name,
        "status": status,
        "stdout": stdout,
        "stderr": "",
        "run_status": "Finished",
        "api_status": "Success" if status == "success" else "Failed",
        "duration": 0.0,
        "compile_status": "Finished",
        "exit_code": 0,
    }


def _mol_from_smiles(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot be parsed into a valid molecule: {smiles}")
    return mol


def _maybe_delete_corrupted_file(path: Path) -> None:
    if not path or not path.exists():
        return
    try:
        if path.stat().st_size == 0:
            path.unlink()
            return
        with path.open("rb") as fh:
            header = fh.read(512).lower()
        if b"<html" in header or b"<!doctype html" in header:
            path.unlink()
    except OSError:
        return


def _ensure_oracle_file(key: str) -> Path | None:
    path = ORACLE_FILE_MAP.get(key.upper())
    if not path:
        return None

    fallback = MOLLM_ORACLE_DIR / path.name

    if path.exists():
        replace = False
        try:
            size = path.stat().st_size
            with path.open("rb") as fh:
                header = fh.read(512).lower()
            if b"<html" in header or b"<!doctype html" in header or size < 1024:
                replace = True
        except OSError:
            replace = True
        if replace:
            path.unlink(missing_ok=True)

    if fallback.exists() and (not path.exists() or path.stat().st_size < fallback.stat().st_size):
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fallback, path)

    return path


def _labels_to_fragments(mol, labels: List[int]) -> List[Dict[str, Any]]:
    grouped: Dict[int, List[int]] = {}
    for atom_idx, label in enumerate(labels):
        grouped.setdefault(label, []).append(atom_idx)

    fragments: List[Dict[str, Any]] = []
    for atoms in grouped.values():
        frag_smiles = Chem.MolFragmentToSmiles(mol, atoms, kekuleSmiles=True)
        fragments.append({"atoms": atoms, "smiles": frag_smiles})
    return fragments


async def analyzer(
    smiles: List[str],
    stdin_data: Dict[str, Any],
    addition_rule: bool = False,
    focus: str = "",
    **_: Any,
) -> Tuple[str, Dict[str, Any]]:
    def compute() -> Dict[str, Any]:
        results = []
        for item in smiles:
            try:
                mol = _mol_from_smiles(item)
                brics_labels = brics_decompose_mol(mol, addition_rule=addition_rule)
                ifg_labels = ifg_detect_mol_brics(mol, addition_rule=addition_rule)
                results.append(
                    {
                        "input_smiles": item,
                        "addition_rule": addition_rule,
                        "brics": {
                            "labels": brics_labels,
                            "fragments": _labels_to_fragments(mol, brics_labels),
                        },
                        "ifg_brics": {
                            "labels": ifg_labels,
                            "fragments": _labels_to_fragments(mol, ifg_labels),
                        },
                        "focus": focus,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    {
                        "input_smiles": item,
                        "error": f"Failed to parse: {exc}",
                    }
                )
        return {"analysis": results}

    payload = await asyncio.get_running_loop().run_in_executor(None, compute)
    stdout = json.dumps(payload, ensure_ascii=False, indent=2)
    metadata = _build_metadata("analyzer", stdout)
    return stdout, metadata


@lru_cache(maxsize=1)
def _load_mollm_goals() -> Tuple[List[str], List[str]]:
    if not MOLLM_CONFIG_PATH.exists():
        default_names = [entry["name"] for entry in DEFAULT_OBJECTIVES]
        default_dirs = [entry["direction"] for entry in DEFAULT_OBJECTIVES]
        return default_names, default_dirs
    with open(MOLLM_CONFIG_PATH, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f) or {}
    goals = config_data.get("goals") or [entry["name"] for entry in DEFAULT_OBJECTIVES]
    directions = config_data.get("optimization_direction") or [
        entry["direction"] for entry in DEFAULT_OBJECTIVES
    ]
    return goals, directions


def _objective_list(stdin_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    goals, directions = _load_mollm_goals()
    provided: Dict[str, Dict[str, Any]] = {}
    for obj in stdin_data.get("objectives", []):
        if isinstance(obj, dict) and obj.get("name"):
            provided[obj["name"].lower()] = obj

    normalized: List[Dict[str, Any]] = []
    for idx, name in enumerate(goals):
        lower = name.lower()
        provided_entry = provided.get(lower, {})
        direction = directions[idx] if idx < len(directions) else provided_entry.get("direction", "min")
        if not direction:
            direction = "min"
        normalized.append(
            {
                "name": lower,
                "direction": direction,
                "threshold": provided_entry.get("threshold"),
                "description": provided_entry.get("description"),
            }
        )
    return normalized


def _oracle_name(obj_name: str) -> str:
    mapping = {
        "sa": "SA",
        "drd2": "DRD2",
        "qed": "QED",
        "gsk3b": "GSK3B",
        "jnk3": "JNK3",
    }
    key = obj_name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported objective: {obj_name}")
    return mapping[key]


def _normalize_value(obj_name: str, value: float) -> float:
    key = obj_name.lower()
    if key == "sa":
        norm = (value - 1.0) / 9.0
    elif key == "logs":
        norm = (value + 8.0) / 9.0
    else:
        norm = value
    return norm


def _adjust_direction(direction: str, value: float) -> float:
    direction = (direction or "min").lower()
    if direction == "max":
        return 1.0 - value
    return value


def _sanitize_smiles(smiles_list: List[str]) -> Tuple[List[str], Dict[str, str], Dict[str, str], List[str]]:
    canonical_map: Dict[str, str] = {}
    duplicate_of: Dict[str, str] = {}
    invalid: List[str] = []
    unique: List[str] = []

    for original in smiles_list:
        mol = Chem.MolFromSmiles(original)
        if mol is None:
            invalid.append(original)
            continue
        canonical = Chem.MolToSmiles(mol, canonical=True)
        if canonical not in canonical_map:
            canonical_map[canonical] = original
            unique.append(canonical)
        else:
            duplicate_of[original] = canonical_map[canonical]
    return unique, canonical_map, duplicate_of, invalid


async def evaluater(
    smiles: List[str],
    stdin_data: Dict[str, Any],
    **_: Any,
) -> Tuple[str, Dict[str, Any]]:
    objectives = _objective_list(stdin_data)
    num_objectives = len(objectives)

    def compute() -> Tuple[str, Dict[str, Any]]:
        unique_smiles, _, duplicate_of, invalid_list = _sanitize_smiles(smiles)
        invalid_count = len(invalid_list)
        repeated_count = len(duplicate_of)

        if not unique_smiles:
            lines = ["Evaluation finished:"]
            if invalid_count:
                lines.append(f"  Warning: {invalid_count} invalid SMILES were filtered out")
            if repeated_count:
                lines.append(f"  Note: {repeated_count} duplicate molecules were skipped")
            lines.append("(No valid molecules were obtained)")
            stdout_text = "\n".join(lines)
            payload = {
                "objectives": objectives,
                "results": [],
                "log": {
                    "invalid_num": invalid_count,
                    "repeated_num": repeated_count,
                },
                "original_count": len(smiles),
            }
            return stdout_text, payload

        raw_by_canonical: Dict[str, Dict[str, float]] = {sm: {} for sm in unique_smiles}
        transformed_by_canonical: Dict[str, Dict[str, float]] = {sm: {} for sm in unique_smiles}

        for obj in objectives:
            oracle_name = _oracle_name(obj["name"])
            cache_path = _ensure_oracle_file(oracle_name)
            if cache_path:
                _maybe_delete_corrupted_file(cache_path)
                cache_path = _ensure_oracle_file(oracle_name)
            try:
                oracle_values = _get_oracle(oracle_name)(unique_smiles)
            except Exception as exc:  # noqa: BLE001
                if "invalid load key" in str(exc).lower():
                    if cache_path:
                        _maybe_delete_corrupted_file(cache_path)
                    _get_oracle.cache_clear()
                    oracle_values = _get_oracle(oracle_name)(unique_smiles)
                else:
                    raise
            processed_values = [float(val) for val in oracle_values]
            normalized_values = [_normalize_value(obj["name"], val) for val in processed_values]
            transformed_values = [_adjust_direction(obj.get("direction"), val) for val in normalized_values]
            for idx, canonical in enumerate(unique_smiles):
                raw_by_canonical[canonical][obj["name"]] = processed_values[idx]
                transformed_by_canonical[canonical][obj["name"]] = transformed_values[idx]

        results: List[Dict[str, Any]] = []
        for canonical in unique_smiles:
            overall = num_objectives - sum(
                transformed_by_canonical[canonical][obj["name"]] for obj in objectives
            )
            results.append(
                {
                    "smiles": canonical,
                    "raw_scores": raw_by_canonical[canonical],
                    "normalized_scores": transformed_by_canonical[canonical],
                    "overall": overall,
                }
            )

        lines = ["Evaluation finished:"]
        if invalid_count:
            lines.append(f"  Warning: {invalid_count} invalid SMILES were filtered out")
        if repeated_count:
            lines.append(f"  Note: {repeated_count} duplicate molecules were skipped")
        if results:
            for entry in results:
                lines.append("-" * 60)
                lines.append(f"Input SMILES: {entry['smiles']}")
                lines.append("Raw scores:")
                for obj in objectives:
                    value = entry["raw_scores"][obj["name"]]
                    lines.append(f"  {obj['name']}: {value:.6f}")
                lines.append("Normalized scores (used for the overall score; smaller is better):")
                for obj in objectives:
                    value = entry["normalized_scores"][obj["name"]]
                    lines.append(f"  {obj['name']}: {value:.6f}")
                lines.append(f"Overall score: {entry['overall']:.6f}")
        else:
            lines.append("(No valid molecules were obtained)")

        stdout_text = "\n".join(lines)
        payload = {
            "objectives": objectives,
            "results": results,
            "log": {
                "invalid_num": invalid_count,
                "repeated_num": repeated_count,
            },
            "original_count": len(smiles),
        }
        return stdout_text, payload

    stdout, payload = await asyncio.get_running_loop().run_in_executor(None, compute)
    metadata = _build_metadata("evaluater", stdout, status="success")
    metadata["details"] = payload
    return stdout, metadata


def get_function_by_name(name: str):
    if name == "analyzer":
        return analyzer
    if name == "evaluater":
        return evaluater
    raise KeyError(f"Unknown tool requested: {name}")



