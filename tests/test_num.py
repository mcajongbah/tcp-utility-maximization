import numpy as np
import pytest
from scipy.optimize import minimize

from analysis.num import clearing_price, demand, shared_price_allocation, single_link_allocation, utility

C = 100.0


def _marginal(x, w, alpha):
    return np.asarray(w) * np.asarray(x) ** -np.asarray(alpha, float)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 4 / 3, 2.0, 4.0])
def test_closed_form_satisfies_kkt(alpha):
    w = np.array([1.0, 0.5, 0.2, 0.05])
    x = single_link_allocation(w, alpha, C)
    assert x.sum() == pytest.approx(C)
    m = _marginal(x, w, alpha)
    assert m == pytest.approx(np.full(4, m[0]), rel=1e-9)   # equal marginal utility = price


def test_closed_form_is_the_numerical_argmax():
    w, alpha = np.array([3.0, 1.0, 0.25]), 2.0
    x_star = single_link_allocation(w, alpha, C)

    def neg_u(z):  # x = C · softmax(z) keeps the iterate on the capacity simplex
        x = C * np.exp(z - z.max()) / np.exp(z - z.max()).sum()
        return -utility(x, w, alpha).sum()

    res = minimize(neg_u, np.zeros(3), method="BFGS", options={"gtol": 1e-12})
    x_num = C * np.exp(res.x) / np.exp(res.x).sum()
    assert x_num == pytest.approx(x_star, rel=1e-4)


def test_rtt_weights_give_power_law_split():
    rtt = np.array([10.0, 20.0, 50.0, 100.0, 200.0])
    k, alpha = 2.0, 2.0                       # Reno: w = RTT^-2, α = 2  =>  x ∝ 1/RTT
    x = single_link_allocation(rtt ** -k, alpha, C)
    assert x * rtt == pytest.approx(np.full(5, x[0] * rtt[0]))


def test_max_min_limit():
    assert single_link_allocation([5.0, 1.0], np.inf, C) == pytest.approx([50, 50])


def test_shared_price_matches_closed_form_for_equal_alpha():
    w = np.array([2.0, 1.0, 0.1])
    x, p = shared_price_allocation(w, 4 / 3, C)
    assert x == pytest.approx(single_link_allocation(w, 4 / 3, C), rel=1e-9)
    assert p == pytest.approx(_marginal(x, w, 4 / 3)[0], rel=1e-6)


def test_mixed_alpha_clears_market_with_one_price():
    w, alpha = np.array([5.0, 0.8, 30.0]), np.array([2.0, 4 / 3, 1.0])
    x, p = shared_price_allocation(w, alpha, C)
    assert x.sum() == pytest.approx(C)
    assert _marginal(x, w, alpha) == pytest.approx(np.full(3, p), rel=1e-6)
    assert demand(w, alpha, clearing_price(w, alpha, C)).sum() == pytest.approx(C, rel=1e-9)


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        clearing_price([1.0, -1.0], 2.0, C)
