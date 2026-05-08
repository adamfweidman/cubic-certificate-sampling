from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor


def hoeffding_lcb(p_hat: float, n: int, delta: float, *, lo: float = 0.0, hi: float = 1.0) -> float:
    R = hi - lo
    return float(p_hat - R * math.sqrt(math.log(1.0 / delta) / (2 * n)))


def hoeffding_ucb(p_hat: float, n: int, delta: float, *, lo: float = 0.0, hi: float = 1.0) -> float:
    R = hi - lo
    return float(p_hat + R * math.sqrt(math.log(1.0 / delta) / (2 * n)))


def empirical_bernstein_lcb(samples: Tensor, delta: float, *, lo: float = 0.0, hi: float = 1.0) -> float:
    """Maurer & Pontil (2009) empirical-Bernstein LCB.

    For Z_i in [lo, hi], with sample variance V_n = (1/(n-1)) Σ (Z_i - Z̄)^2:
        P( Z̄ - μ <= sqrt(2 V_n log(2/δ) / n) + 7 (hi-lo) log(2/δ) / (3(n-1)) ) >= 1 - δ.
    Returns Z̄ minus that slack, so a one-sided LCB at level δ.
    """
    if samples.dtype != torch.float64:
        s = samples.double()
    else:
        s = samples
    n = int(s.numel())
    if n < 2:
        return float("nan")
    R = hi - lo
    mean = s.mean().item()
    var = s.var(unbiased=True).item()
    log_term = math.log(2.0 / delta)
    slack = math.sqrt(2.0 * var * log_term / n) + 7.0 * R * log_term / (3.0 * (n - 1))
    return float(mean - slack)


def empirical_bernstein_ucb(samples: Tensor, delta: float, *, lo: float = 0.0, hi: float = 1.0) -> float:
    if samples.dtype != torch.float64:
        s = samples.double()
    else:
        s = samples
    n = int(s.numel())
    if n < 2:
        return float("nan")
    R = hi - lo
    mean = s.mean().item()
    var = s.var(unbiased=True).item()
    log_term = math.log(2.0 / delta)
    slack = math.sqrt(2.0 * var * log_term / n) + 7.0 * R * log_term / (3.0 * (n - 1))
    return float(mean + slack)


@dataclass
class StratumStat:
    samples: Tensor
    N_h: int


def stratified_lcb(strata: list[StratumStat], delta: float, method: str = "eb", *, lo: float = 0.0, hi: float = 1.0) -> float:
    """Stratified LCB with δ/H union bound. method ∈ {"hoeffding", "eb"}."""
    H = len(strata)
    N = sum(s.N_h for s in strata)
    delta_h = delta / H
    total = 0.0
    for s in strata:
        n = int(s.samples.numel())
        if n == 0:
            p_h_lo = 0.0
        elif method == "hoeffding":
            p_hat = float(s.samples.double().mean().item())
            p_h_lo = hoeffding_lcb(p_hat, n, delta_h, lo=lo, hi=hi)
        elif method == "eb":
            p_h_lo = empirical_bernstein_lcb(s.samples, delta_h, lo=lo, hi=hi)
        else:
            raise ValueError(method)
        p_h_lo = max(p_h_lo, lo)
        total += (s.N_h / N) * p_h_lo
    return float(total)
