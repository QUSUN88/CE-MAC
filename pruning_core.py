from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn


@dataclass
class SparsityReport:
    total_sparsity: float
    nm_sparsity: float
    grad_sparsity: float
    true_zero_sparsity: float
    zero_params: int
    total_params: int


def _to_bool_mask_like(weight: torch.Tensor, maybe_mask: torch.Tensor | None) -> torch.Tensor:
    if maybe_mask is None:
        return torch.zeros_like(weight, dtype=torch.bool, device=weight.device)
    mask = maybe_mask.to(weight.device)
    if mask.dtype != torch.bool:
        mask = mask != 0
    if mask.shape != weight.shape:
        mask = mask.view(weight.shape)
    return mask


def _gather_masks_for_param(model: nn.Module, name: str, weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    nm_mask = None
    grad_mask = None
    if hasattr(model, "nm_masks") and isinstance(model.nm_masks, dict):
        nm_mask = model.nm_masks.get(name)
    if hasattr(model, "grad_masks") and isinstance(model.grad_masks, dict):
        grad_mask = model.grad_masks.get(name)
    nm_mask_b = _to_bool_mask_like(weight, nm_mask) if nm_mask is not None else torch.zeros_like(weight, dtype=torch.bool)
    grad_mask_b = _to_bool_mask_like(weight, grad_mask) if grad_mask is not None else torch.zeros_like(weight, dtype=torch.bool)
    return nm_mask_b, grad_mask_b


def calculate_model_sparsity(model: nn.Module) -> SparsityReport:
    """Unified sparsity accounting used by CE-MAC.

    total_sparsity = union(nm_zero_mask, grad_zero_mask, true_zero)
    """
    total = 0
    nm_zero = 0
    grad_zero = 0
    union_zero = 0
    true_zero = 0

    for name, param in model.named_parameters():
        if param is None or param.data is None or param.dim() == 0:
            continue
        weight = param.data
        n = weight.numel()
        total += n

        tz = int((weight == 0).sum().item())
        true_zero += tz

        nm_mask_b, grad_mask_b = _gather_masks_for_param(model, name, weight)
        has_nm = hasattr(model, "nm_masks") and isinstance(getattr(model, "nm_masks"), dict) and (name in model.nm_masks)
        has_grad = hasattr(model, "grad_masks") and isinstance(getattr(model, "grad_masks"), dict) and (name in model.grad_masks)

        nm_zero_b = (~nm_mask_b) if has_nm else torch.zeros_like(weight, dtype=torch.bool)
        grad_zero_b = (~grad_mask_b) if has_grad else torch.zeros_like(weight, dtype=torch.bool)
        union_b = nm_zero_b | grad_zero_b | (weight == 0)

        nm_zero += int(nm_zero_b.sum().item())
        grad_zero += int(grad_zero_b.sum().item())
        union_zero += int(union_b.sum().item())

    if total == 0:
        return SparsityReport(0.0, 0.0, 0.0, 0.0, 0, 0)

    return SparsityReport(
        total_sparsity=union_zero / total,
        nm_sparsity=nm_zero / total,
        grad_sparsity=grad_zero / total,
        true_zero_sparsity=true_zero / total,
        zero_params=union_zero,
        total_params=total,
    )


def apply_gentle_nm_pruning(model: nn.Module, N: int, M: int, layer_selection_ratio: float) -> int:
    """Apply N:M pruning only to a suffix subset of Conv layers."""
    if not hasattr(model, "nm_masks"):
        model.nm_masks = {}
    conv_layers = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d)) and "fc" not in name:
            conv_layers.append((name, module))

    num_layers_to_prune = max(1, int(len(conv_layers) * layer_selection_ratio))
    layers_to_prune = conv_layers[-num_layers_to_prune:]

    pruned_layers = 0
    for name, module in layers_to_prune:
        weight = module.weight.detach()
        flat = weight.abs().reshape(-1)
        numel = int(flat.numel())
        if numel <= 0 or M <= 0:
            continue

        full = (numel // M) * M
        remainder = numel - full
        weight_mask_flat = torch.ones_like(flat)
        if full > 0:
            temp = flat[:full].view(-1, M)
            prune_k = max(0, M - N)
            if prune_k > 0:
                idx = torch.argsort(temp, dim=1)[:, :prune_k]
                mask = torch.ones_like(temp)
                mask.scatter_(1, idx, 0)
                weight_mask_flat[:full] = mask.view(-1)
        if remainder > 0 and N < remainder:
            tail = flat[full:]
            tail_prune_k = int(remainder - N)
            idx = torch.argsort(tail)[:tail_prune_k]
            tail_mask = torch.ones_like(tail)
            tail_mask[idx] = 0
            weight_mask_flat[full:] = tail_mask

        weight_mask = weight_mask_flat.view(weight.shape)
        module.weight.data.mul_(weight_mask)
        model.nm_masks[f"{name}.weight"] = weight_mask.clone()
        pruned_layers += 1
    return pruned_layers


def apply_standard_nm_pruning(model: nn.Module, N: int, M: int) -> int:
    """Apply N:M pruning to all Conv/Linear layers."""
    if not hasattr(model, "nm_masks"):
        model.nm_masks = {}
    pruned_layers = 0
    for name, module in model.named_modules():
        if not isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            continue
        weight = module.weight.detach()
        flat = weight.abs().reshape(-1)
        numel = int(flat.numel())
        if numel <= 0 or M <= 0:
            continue
        full = (numel // M) * M
        remainder = numel - full
        weight_mask_flat = torch.ones_like(flat)
        if full > 0:
            temp = flat[:full].view(-1, M)
            prune_k = max(0, M - N)
            if prune_k > 0:
                idx = torch.argsort(temp, dim=1)[:, :prune_k]
                mask = torch.ones_like(temp)
                mask.scatter_(1, idx, 0)
                weight_mask_flat[:full] = mask.view(-1)
        if remainder > 0 and N < remainder:
            tail = flat[full:]
            tail_prune_k = int(remainder - N)
            idx = torch.argsort(tail)[:tail_prune_k]
            tail_mask = torch.ones_like(tail)
            tail_mask[idx] = 0
            weight_mask_flat[full:] = tail_mask
        weight_mask = weight_mask_flat.view(weight.shape)
        module.weight.data.mul_(weight_mask)
        model.nm_masks[f"{name}.weight"] = weight_mask.clone()
        pruned_layers += 1
    return pruned_layers


def allocate_grad_budget(
    layer_scores: Dict[str, float],
    layer_ratios: Dict[str, float],
    target_prune_ratio: float,
    power: float,
) -> Dict[str, float]:
    """Core CE-MAC grad-allocation rule.

    The `power` term is the non-linear shaping factor: larger values make the
    pruning budget concentrate on fewer layers; smaller values flatten the
    allocation and spread the budget more uniformly.
    """
    total_base = sum(layer_ratios[name] for name in layer_scores.keys())
    if total_base <= 0:
        return {name: 0.0 for name in layer_scores}

    scaled_list = [
        (target_prune_ratio * (layer_ratios[name] / total_base)) ** power
        for name in layer_scores.keys()
    ]
    sum_scaled = sum(scaled_list) + 1e-12
    out: Dict[str, float] = {}
    for name, scaled in zip(layer_scores.keys(), scaled_list):
        out[name] = float(scaled / sum_scaled)
    return out
