import math
from typing import Iterable, List, Sequence, Tuple

import numpy as np

try:
    from pymoo.indicators.hv import HV
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
except ImportError:  # pragma: no cover - fallback when optional deps missing
    HV = None
    NonDominatedSorting = None

try:
    import pygmo as pg
except ImportError:  # pragma: no cover - fallback when optional deps missing
    pg = None


def to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    return obj


def top_auc(
    buffer: Sequence[Tuple[object, int]],
    top_n: int,
    finish: bool,
    freq_log: int,
    max_oracle_calls: int,
) -> float:
    if not buffer:
        return 0.0
    ordered_results = sorted(buffer, key=lambda kv: kv[1])
    generated_count = len(ordered_results)
    running_sum = 0.0
    prev = 0.0
    called = 0
    for idx in range(freq_log, min(generated_count, max_oracle_calls), freq_log):
        temp_result = ordered_results[:idx]
        temp_result = sorted(
            temp_result, key=lambda kv: (kv[0].total if kv[0].total is not None else -math.inf), reverse=True
        )[:top_n]
        if not temp_result:
            continue
        top_n_now = float(np.mean([item[0].total for item in temp_result if item[0].total is not None]))
        running_sum += freq_log * (top_n_now + prev) / 2
        prev = top_n_now
        called = idx
    temp_result = sorted(
        ordered_results, key=lambda kv: (kv[0].total if kv[0].total is not None else -math.inf), reverse=True
    )[:top_n]
    if temp_result:
        top_n_now = float(np.mean([item[0].total for item in temp_result if item[0].total is not None]))
    else:
        top_n_now = 0.0
    running_sum += (generated_count - called) * (top_n_now + prev) / 2
    if finish and generated_count < max_oracle_calls:
        running_sum += (max_oracle_calls - generated_count) * top_n_now
    return running_sum / max_oracle_calls if max_oracle_calls else 0.0


def compute_hypervolume(scores: np.ndarray) -> float:
    if scores.size == 0:
        return 0.0
    if scores.ndim != 2:
        scores = np.atleast_2d(scores)
    hv_value = 0.0
    if HV is not None and NonDominatedSorting is not None:
        ref_point = np.array([1.1] * scores.shape[1])
        hv = HV(ref_point=ref_point)
        nds = NonDominatedSorting().do(scores, only_non_dominated_front=True)
        hv_value = float(hv(scores[nds]))
    elif pg is not None:
        hv_calc = pg.hypervolume(scores)
        ref_point = np.array([1.1] * scores.shape[1])
        hv_value = float(hv_calc.compute(ref_point))
    return hv_value


def compute_diversity(smiles_list: Iterable[str]) -> float:
    try:
        from tdc import Evaluator  # type: ignore
    except Exception:  # pragma: no cover - optional dependency
        return 0.0
    smiles = list(smiles_list)
    if not smiles:
        return 0.0
    try:
        evaluator = Evaluator(name="Diversity")
    except Exception:  # pragma: no cover - evaluator creation failure
        return 0.0
    try:
        return float(evaluator(smiles))
    except Exception:  # pragma: no cover - evaluator execution failure
        return 0.0

