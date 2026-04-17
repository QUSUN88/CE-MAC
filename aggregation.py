from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import torch
import torch.nn as nn


def _minmax(values: List[float]) -> List[float]:
    if not values:
        return []
    vmin = min(values)
    vmax = max(values)
    if vmax - vmin < 1e-12:
        return [1.0 for _ in values]
    return [(v - vmin) / (vmax - vmin) for v in values]


def aggregate_edge_models(
    cloud_model: nn.Module,
    edge_models: Dict[str, nn.Module],
    eval_reports: Dict[str, Dict[str, float]],
    lr: float = 1e-3,
    coeffs: Dict[str, float] | None = None,
) -> Dict[str, object]:
    """Simplified class-aware aggregation extracted from CE-MAC.

    Weight rule:
        score = a * accuracy_norm + b * (1 - latency_norm) + c * (1 - params_norm)
    """
    coeffs = coeffs or {"a": 0.6, "b": 0.3, "c": 0.1}
    keys = [k for k, v in edge_models.items() if isinstance(v, nn.Module)]
    if not keys:
        return {"success": False, "error": "no edge models"}

    metrics = []
    for key in keys:
        rep = eval_reports.get(key, {})
        metrics.append({
            "key": key,
            "accuracy": float(rep.get("accuracy", 0.0)),
            "latency_ms": float(rep.get("latency_ms", 0.0)),
            "est_params_million": float(rep.get("est_params_million", 0.0)),
        })

    acc_norm = _minmax([m["accuracy"] for m in metrics])
    lat_norm = _minmax([m["latency_ms"] for m in metrics])
    par_norm = _minmax([m["est_params_million"] for m in metrics])

    scores = []
    for idx in range(len(metrics)):
        score = (
            coeffs["a"] * acc_norm[idx]
            + coeffs["b"] * (1.0 - lat_norm[idx])
            + coeffs["c"] * (1.0 - par_norm[idx])
        )
        scores.append(max(0.0, float(score)))

    score_sum = sum(scores)
    weights = [1.0 / len(scores) for _ in scores] if score_sum < 1e-12 else [s / score_sum for s in scores]

    base_sd = {k: v.detach().clone() for k, v in cloud_model.state_dict().items()}
    aggregated_sd = {}
    for name, base_param in base_sd.items():
        if not torch.is_floating_point(base_param):
            aggregated_sd[name] = base_param
            continue
        delta = torch.zeros_like(base_param)
        valid = False
        for weight, key in zip(weights, keys):
            child_param = edge_models[key].state_dict().get(name)
            if child_param is None or child_param.shape != base_param.shape or not torch.is_floating_point(child_param):
                continue
            delta = delta + weight * (child_param.detach() - base_param)
            valid = True
        aggregated_sd[name] = base_param + lr * delta if valid else base_param

    missing, unexpected = cloud_model.load_state_dict(aggregated_sd, strict=False)
    return {
        "success": True,
        "weights": [{"key": k, "weight": float(w)} for k, w in zip(keys, weights)],
        "missing": list(missing),
        "unexpected": list(unexpected),
    }
