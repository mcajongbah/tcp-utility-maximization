"""The fits must recover known demand curves from synthetic data before we trust them on real data."""
import numpy as np
import pandas as pd
import pytest

from analysis.fit import PriceFit, fit_price_response, fit_rtt_exponent, num_prediction_error, predict_run

MSS_BITS = 1448 * 8
RTTS = (10.0, 20.0, 50.0, 100.0, 200.0)


def _reno(rtt_ms, p):            # Mathis et al.: x = sqrt(3/2) · MSS / (RTT · sqrt(p))
    return np.sqrt(1.5) * MSS_BITS / (rtt_ms / 1e3 * np.sqrt(p)) / 1e6


def _cubic(rtt_ms, p):           # Ha, Rhee & Xu: x ∝ RTT^-1/4 · p^-3/4
    return 1.17 * MSS_BITS * (rtt_ms / 1e3) ** -0.25 * p ** -0.75 / 1e6 / 40


def _synthetic(cc, rate_fn, n_runs=40, noise=0.05, seed=0, loss_insensitive=False) -> pd.DataFrame:
    """Runs of 2-5 flows: each run draws a congestion level, each flow an RTT."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_runs):
        p_run = 10 ** rng.uniform(-4.5, -2)
        n = int(rng.integers(2, 6))
        rtts = rng.choice(RTTS, size=n, replace=n > len(RTTS))
        for i, rtt in enumerate(rtts):
            p = p_run * np.exp(rng.normal(0, 0.1))
            x = (20.0 * (50 / rtt) ** 0.3 if loss_insensitive else rate_fn(rtt, p)) * np.exp(rng.normal(0, noise))
            rows.append({"run_id": f"{cc}-{r}", "exp": "e3_price", "name": f"{cc}-{r}", "buffer_bdp": 1,
                         "flow": i, "cc": cc, "rtt_ms": rtt, "srtt_ms": rtt, "loss_rate": p,
                         "queue_delay_ms": 1.0, "x_mbps": x})
    df = pd.DataFrame(rows)
    df["share"] = df["x_mbps"] / df.groupby("run_id")["x_mbps"].transform("sum")
    return df


def test_recovers_reno_alpha_2_gamma_1():
    f = fit_price_response(_synthetic("reno", _reno), "reno", n_boot=300)
    assert f.valid
    assert f.alpha == pytest.approx(2.0, abs=0.1)
    assert f.gamma == pytest.approx(1.0, abs=0.05)
    assert f.k == pytest.approx(2.0, abs=0.2)
    assert f.alpha_ci[0] < 2.0 < f.alpha_ci[1]
    assert f.r2 > 0.95


def test_recovers_cubic_alpha_4_3_gamma_quarter():
    f = fit_price_response(_synthetic("cubic", _cubic, seed=1), "cubic", n_boot=300)
    assert f.alpha == pytest.approx(4 / 3, abs=0.07)
    assert f.gamma == pytest.approx(0.25, abs=0.05)


def test_loss_insensitive_source_has_no_finite_alpha():
    f = fit_price_response(_synthetic("bbr", None, seed=2, loss_insensitive=True), "bbr", n_boot=300)
    assert not f.valid


def test_zero_price_flows_are_dropped_and_counted():
    df = _synthetic("reno", _reno, seed=3)
    df.loc[df.index[:7], "loss_rate"] = 0.0
    f = fit_price_response(df, "reno", n_boot=50)
    assert f.n_zero_price == 7 and f.n_obs == len(df) - 7


def test_rtt_exponent_with_run_fixed_effects():
    rng = np.random.default_rng(4)
    rows = []
    for r in range(30):
        scale = 10 ** rng.uniform(0, 2)               # run-level level shifts must not matter
        for i, rtt in enumerate((10.0, 50.0, 100.0, 200.0)):
            rows.append({"run_id": str(r), "cc": "cubic", "flow": i, "rtt_ms": rtt, "srtt_ms": rtt + 50,
                         "x_mbps": scale * rtt ** -0.25 * np.exp(rng.normal(0, 0.03))})
    f = fit_rtt_exponent(pd.DataFrame(rows), "cubic", "rtt_ms", n_boot=200)
    assert f.gamma == pytest.approx(0.25, abs=0.03)
    assert f.gamma_ci[0] < 0.25 < f.gamma_ci[1]
    assert f.n_runs == 30


def _exact_fit(cc, alpha, gamma, intercept) -> PriceFit:
    return PriceFit(cc, "rtt_ms", "loss_rate", intercept=intercept, beta_price=1 / alpha, gamma=gamma,
                    beta_price_ci=(0.9 / alpha, 1.1 / alpha))


def test_num_predicts_a_mixed_run_generated_at_one_shared_price():
    reno = _exact_fit("reno", 2.0, 1.0, np.log(np.sqrt(1.5) * MSS_BITS / 1e3))   # log x = c − ½ log p − log RTT(ms)
    cubic = _exact_fit("cubic", 4 / 3, 0.25, 2.0)
    p, rtts = 3e-4, (20.0, 100.0)
    x = [np.exp(f.intercept) * p ** -f.beta_price * rtt ** -f.gamma for f, rtt in zip((reno, cubic), rtts)]
    run = pd.DataFrame({"run_id": "m", "exp": "e2_pairings", "name": "m", "buffer_bdp": 1, "flow": [0, 1],
                        "cc": ["reno", "cubic"], "rtt_ms": rtts, "x_mbps": x, "loss_rate": p})
    run["share"] = run["x_mbps"] / run["x_mbps"].sum()
    x_hat, p_hat = predict_run(run, {"reno": reno, "cubic": cubic}, "rtt_ms")
    assert x_hat == pytest.approx(x, rel=1e-6)
    assert p_hat == pytest.approx(p, rel=1e-6)
    err = num_prediction_error(run, {"reno": reno, "cubic": cubic}, "rtt_ms")
    assert err["share_mae"].iat[0] == pytest.approx(0, abs=1e-9)
    assert bool(err["mixed"].iat[0])


def test_runs_with_an_invalid_fit_are_skipped_not_predicted():
    bad = PriceFit("bbr", "rtt_ms", "loss_rate", intercept=1.0, beta_price=0.01, gamma=0.0,
                   beta_price_ci=(-0.2, 0.2))
    run = pd.DataFrame({"run_id": "b", "exp": "e2_pairings", "name": "b", "buffer_bdp": 1, "flow": [0, 1],
                        "cc": ["bbr", "bbr"], "rtt_ms": [50.0, 50.0], "x_mbps": [40.0, 50.0],
                        "loss_rate": 1e-3, "share": [0.444, 0.556]})
    assert predict_run(run, {"bbr": bad}, "rtt_ms") is None
    assert not num_prediction_error(run, {"bbr": bad}, "rtt_ms")["predicted"].iat[0]
