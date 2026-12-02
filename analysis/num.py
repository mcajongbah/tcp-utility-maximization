"""α-fair network utility maximisation (NUM) on a single bottleneck link.

Flow i has utility U_i(x) = w_i · x^(1-α_i) / (1-α_i)  (w_i · log x when α_i = 1).
Maximising Σ U_i(x_i) subject to Σ x_i <= C gives the KKT condition

    U_i'(x_i) = w_i · x_i^(-α_i) = p    =>    x_i = (w_i / p)^(1/α_i)

with one shared link price p chosen so that Σ x_i = C. This is also Low's (2003)
duality model of TCP: the price is the congestion signal (loss rate, or queueing delay),
and each algorithm's rate as a function of p is its demand curve.

    equal α (one algorithm):   x_i = C · w_i^(1/α) / Σ_j w_j^(1/α)    (closed form)
    mixed α (mixed algorithms): solve Σ_i (w_i/p)^(1/α_i) = C for p      (1-D root)

With RTT-dependent weights w_i = A · RTT_i^(-k), the equal-α split is x_i ∝ RTT_i^(-k/α),
so an RTT experiment alone identifies only γ = k/α. Separating α from k needs the
price lever (analysis/fit.py).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def utility(x, w, alpha):
    """Weighted α-fair utility, elementwise."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    if np.isclose(alpha, 1.0):
        return w * np.log(x)
    return w * x ** (1 - alpha) / (1 - alpha)


def single_link_allocation(w, alpha: float, capacity: float) -> np.ndarray:
    """Closed-form α-fair allocation when every flow has the same α (α = inf: max-min)."""
    w = np.asarray(w, float)
    if np.isinf(alpha):
        return np.full(len(w), capacity / len(w))
    z = w ** (1.0 / alpha)
    return capacity * z / z.sum()


def demand(w, alpha, price: float) -> np.ndarray:
    """Each source's rate at link price p: x_i = (w_i / p)^(1/α_i)."""
    w, alpha = np.broadcast_arrays(np.asarray(w, float), np.asarray(alpha, float))
    return (w / price) ** (1.0 / alpha)


def clearing_price(w, alpha, capacity: float) -> float:
    """The shared price p at which total demand equals capacity (mixed α allowed)."""
    w, alpha = np.broadcast_arrays(np.asarray(w, float), np.asarray(alpha, float))
    if np.any(w <= 0) or np.any(alpha <= 0) or capacity <= 0:
        raise ValueError("weights, alphas and capacity must be positive")
    log_w = np.log(w)
    n = len(w)

    def excess(log_p: float) -> float:  # log(total demand / C), strictly decreasing in log p
        return float(np.log(np.exp((log_w - log_p) / alpha).sum()) - np.log(capacity))

    lo = float(np.min(log_w - alpha * np.log(capacity))) - 1.0      # every x_i > C there
    hi = float(np.max(log_w - alpha * np.log(capacity / n))) + 1.0  # every x_i < C/n there
    return float(np.exp(brentq(excess, lo, hi, xtol=1e-12)))


def shared_price_allocation(w, alpha, capacity: float) -> tuple[np.ndarray, float]:
    """α-fair allocation for flows with possibly different α_i on one link: (x, p)."""
    p = clearing_price(w, alpha, capacity)
    x = demand(w, alpha, p)
    return x * capacity / x.sum(), p    # remove root-finding residue so Σx = C exactly
