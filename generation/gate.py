"""Pre-LLM retrieval gate on top1_dense_cosine (UNCALIBRATED placeholder floors, see config)."""
from __future__ import annotations

from dataclasses import dataclass

from .config import GenConfig


@dataclass
class GateDecision:
    passed: bool
    top1: float | None
    floor: float
    reason: str


def check(top1_dense_cosine: float | None, lang: str, cfg: GenConfig) -> GateDecision:
    floor = cfg.gate_floor[lang]
    if top1_dense_cosine is None:
        return GateDecision(False, None, floor, "no candidates")
    if top1_dense_cosine < floor:
        return GateDecision(False, top1_dense_cosine, floor, f"top1 {top1_dense_cosine:.3f} < floor {floor:.2f}")
    return GateDecision(True, top1_dense_cosine, floor, "ok")
