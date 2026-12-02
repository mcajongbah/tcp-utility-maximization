"""Fit the α-fair utility each algorithm behaves as if it maximised, and test NUM's predictions.

Three estimates, per algorithm, from results/processed/flows.csv + runs.csv:

1. RTT exponent γ (RTT split only). Within each run that mixes RTTs, regress the
   run-demeaned log rate on the run-demeaned log RTT (run fixed effects):
       log x_i = a_run − γ · log RTT_i
   Model: x ∝ RTT^-γ with γ = k/α. Theory: Reno γ = 1, CUBIC γ ≈ 1/4.

2. Price response (Low's duality model). Pool every same-algorithm run and regress
       log x_i = c − β · log p_i − γ · log RTT_i,      α = 1/β,  k = γ·α
   where p_i is the flow's price: its loss rate (or its queueing delay). Theory: Reno
   α = 2, γ = 1 (Mathis: x ∝ 1/(RTT·√p)); CUBIC α = 4/3, γ = 1/4 (x ∝ RTT^-¼ · p^-¾).
   The fitted utility is U(x) = w · x^(1-α)/(1-α) with w = e^(α·c) · RTT^-k.

3. NUM prediction error. Plug each algorithm's fit into the shared-price NUM solver and
   predict every run's split (capacity = the run's measured Σx, so only the split is
   predicted). Same-algorithm runs are in-sample; mixed-algorithm runs (E2 pairings) are a
   genuine out-of-sample test of "one shared price, each algorithm on its demand curve".

RTT is either the configured propagation RTT (`rtt_ms`, a true prediction input) or the
measured smoothed RTT including queueing (`srtt_ms`, which is what the congestion
controller actually reacts to). Both are reported. CIs are percentile bootstraps that
resample whole runs, since flows in one run share a queue and aren't independent.

    python -m analysis.fit [--processed results/processed] [--boot 1000]
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.num import shared_price_allocation
from analysis.qa import LOSS_BASED, MIN_LOSS_EPISODES

NAN = float("nan")
FIT_EXPS = ("e1_rtt", "e2_pairings", "e3_price")


# ---------------------------------------------------------------- helpers

def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, float]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else NAN
    return beta, float(r2)


def _cluster_boot(groups: list[tuple[np.ndarray, np.ndarray]], fit, n_boot: int, seed: int) -> np.ndarray:
    """Resample whole runs with replacement; `fit(y, X)` returns a coefficient vector."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(groups), len(groups))
        y = np.concatenate([groups[i][0] for i in idx])
        X = np.concatenate([groups[i][1] for i in idx])
        try:
            out.append(fit(y, X))
        except np.linalg.LinAlgError:
            continue
    return np.array(out)


def _ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    samples = samples[np.isfinite(samples)]
    if len(samples) < 10:
        return (NAN, NAN)
    q = (1 - level) / 2 * 100
    return (float(np.percentile(samples, q)), float(np.percentile(samples, 100 - q)))


def same_algorithm(flows: pd.DataFrame) -> pd.DataFrame:
    """Rows of runs in which every flow uses the same algorithm."""
    n_cc = flows.groupby("run_id")["cc"].transform("nunique")
    return flows[n_cc == 1]


# ---------------------------------------------------------------- 1. RTT exponent

@dataclass
class RttFit:
    cc: str
    rtt_col: str
    gamma: float
    gamma_ci: tuple[float, float]
    n_runs: int
    n_obs: int
    r2: float

    def row(self) -> dict:
        return {"cc": self.cc, "rtt_col": self.rtt_col, "gamma": self.gamma,
                "gamma_lo": self.gamma_ci[0], "gamma_hi": self.gamma_ci[1],
                "n_runs": self.n_runs, "n_obs": self.n_obs, "r2": self.r2}


def fit_rtt_exponent(flows: pd.DataFrame, cc: str, rtt_col: str = "rtt_ms",
                     n_boot: int = 1000, seed: int = 0) -> RttFit:
    d = flows[(flows["cc"] == cc) & (flows["x_mbps"] > 0) & (flows[rtt_col] > 0)]
    # only runs whose configured RTTs differ: equal-RTT runs carry no RTT signal
    d = d[d.groupby("run_id")["rtt_ms"].transform("nunique") > 1]
    groups = []
    for _, g in d.groupby("run_id"):
        ly, lr = np.log(g["x_mbps"].to_numpy()), np.log(g[rtt_col].to_numpy(dtype=float))
        groups.append((ly - ly.mean(), (lr - lr.mean())[:, None]))
    if not groups:
        return RttFit(cc, rtt_col, NAN, (NAN, NAN), 0, 0, NAN)
    y = np.concatenate([g[0] for g in groups])
    X = np.concatenate([g[1] for g in groups])
    beta, r2 = _ols(y, X)
    boots = _cluster_boot(groups, lambda yy, XX: _ols(yy, XX)[0], n_boot, seed)
    lo, hi = _ci(-boots[:, 0]) if len(boots) else (NAN, NAN)
    return RttFit(cc, rtt_col, float(-beta[0]), (lo, hi), len(groups), len(y), r2)


# ---------------------------------------------------------------- 2. price response

@dataclass
class PriceFit:
    cc: str
    rtt_col: str
    price_col: str
    n_obs: int = 0
    n_runs: int = 0
    n_zero_price: int = 0           # flows dropped because their price was 0 (no loss / no queue)
    intercept: float = NAN
    beta_price: float = NAN         # 1/α
    gamma: float = NAN
    r2: float = NAN
    beta_price_ci: tuple[float, float] = field(default=(NAN, NAN))
    gamma_ci: tuple[float, float] = field(default=(NAN, NAN))
    k_ci: tuple[float, float] = field(default=(NAN, NAN))

    @property
    def valid(self) -> bool:
        """A finite α is supported: rate falls with price, and the CI excludes no response."""
        return bool(self.beta_price > 0 and self.beta_price_ci[0] > 0)

    @property
    def alpha(self) -> float:
        return 1 / self.beta_price if self.beta_price > 0 else NAN

    @property
    def alpha_ci(self) -> tuple[float, float]:
        lo, hi = self.beta_price_ci
        if not hi > 0:
            return (NAN, NAN)
        return (1 / hi, 1 / lo if lo > 0 else math.inf)

    @property
    def k(self) -> float:
        return self.gamma * self.alpha

    def weight(self, rtt) -> np.ndarray:
        """w = e^(α·c) · RTT^-k, in the units the fit used (Mbps, ms)."""
        return np.exp(self.alpha * self.intercept) * np.asarray(rtt, float) ** (-self.k)

    def row(self) -> dict:
        return {"cc": self.cc, "rtt_col": self.rtt_col, "price_col": self.price_col,
                "alpha": self.alpha, "alpha_lo": self.alpha_ci[0], "alpha_hi": self.alpha_ci[1],
                "gamma": self.gamma, "gamma_lo": self.gamma_ci[0], "gamma_hi": self.gamma_ci[1],
                "k": self.k, "k_lo": self.k_ci[0], "k_hi": self.k_ci[1],
                "intercept": self.intercept, "r2": self.r2, "valid": self.valid,
                "n_obs": self.n_obs, "n_runs": self.n_runs, "n_zero_price": self.n_zero_price}


def fit_price_response(flows: pd.DataFrame, cc: str, rtt_col: str = "srtt_ms",
                       price_col: str = "loss_rate", n_boot: int = 1000, seed: int = 0) -> PriceFit:
    d = flows[(flows["cc"] == cc) & (flows["x_mbps"] > 0) & (flows[rtt_col] > 0)]
    fit = PriceFit(cc, rtt_col, price_col)
    fit.n_zero_price = int((~(d[price_col] > 0)).sum())
    d = d[d[price_col] > 0]
    groups = []
    for _, g in d.groupby("run_id"):
        X = np.column_stack([np.ones(len(g)), np.log(g[price_col].to_numpy(dtype=float)),
                             np.log(g[rtt_col].to_numpy(dtype=float))])
        groups.append((np.log(g["x_mbps"].to_numpy(dtype=float)), X))
    fit.n_runs, fit.n_obs = len(groups), sum(len(g[0]) for g in groups)
    if fit.n_runs < 3:
        return fit
    y = np.concatenate([g[0] for g in groups])
    X = np.concatenate([g[1] for g in groups])
    if np.linalg.matrix_rank(X) < 3:
        return fit
    beta, fit.r2 = _ols(y, X)
    fit.intercept, fit.beta_price, fit.gamma = float(beta[0]), float(-beta[1]), float(-beta[2])
    boots = _cluster_boot(groups, lambda yy, XX: _ols(yy, XX)[0], n_boot, seed)
    if len(boots):
        bp, g = -boots[:, 1], -boots[:, 2]
        fit.beta_price_ci, fit.gamma_ci = _ci(bp), _ci(g)
        fit.k_ci = _ci(np.where(bp > 0, g / np.where(bp > 0, bp, 1), np.nan))
    return fit


# ---------------------------------------------------------------- 3. NUM prediction

def predict_run(run_flows: pd.DataFrame, fits: dict[str, PriceFit], rtt_col: str) -> tuple[np.ndarray, float] | None:
    """Predicted rates and clearing price for one run, or None if an algorithm has no finite α."""
    if not all(cc in fits and fits[cc].valid for cc in run_flows["cc"]):
        return None
    w = np.array([fits[cc].weight(r) for cc, r in zip(run_flows["cc"], run_flows[rtt_col])], float)
    a = np.array([fits[cc].alpha for cc in run_flows["cc"]], float)
    return shared_price_allocation(w, a, float(run_flows["x_mbps"].sum()))


def num_prediction_error(flows: pd.DataFrame, fits: dict[str, PriceFit], rtt_col: str) -> pd.DataFrame:
    rows = []
    for run_id, g in flows.groupby("run_id", sort=False):
        g = g.sort_values("flow")
        base = {"run_id": run_id, "exp": g["exp"].iat[0], "name": g["name"].iat[0],
                "buffer_bdp": g["buffer_bdp"].iat[0], "n_flows": len(g), "rtt_col": rtt_col,
                "ccs": "+".join(g["cc"]), "mixed": g["cc"].nunique() > 1}
        if len(g) < 2:
            continue
        pred = predict_run(g, fits, rtt_col)
        if pred is None:
            rows.append({**base, "predicted": False})
            continue
        x_hat, p_hat = pred
        s, s_hat = g["share"].to_numpy(float), x_hat / x_hat.sum()
        rows.append({**base, "predicted": True,
                     "share_mae": float(np.abs(s - s_hat).mean()),
                     "share_max_err": float(np.abs(s - s_hat).max()),
                     "shares": "/".join(f"{v:.3f}" for v in s),
                     "shares_hat": "/".join(f"{v:.3f}" for v in s_hat),
                     "price_hat": p_hat,
                     "price_measured": float(g["loss_rate"].mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- CLI

def load_processed(processed: Path, exps=FIT_EXPS, qa_only: bool = True) -> pd.DataFrame:
    flows = pd.read_csv(processed / "flows.csv")
    runs = pd.read_csv(processed / "runs.csv")
    flows = flows[flows["exp"].isin(exps)]
    flows = flows.merge(runs[["run_id", "loss_episodes"]], on="run_id", how="left")
    if qa_only:
        flows = flows[flows["run_id"].isin(runs.loc[runs["qa_ok"].astype(bool), "run_id"])]
    return flows


def _fmt_ci(v: float, ci: tuple[float, float]) -> str:
    return f"{v:6.3f} [{ci[0]:6.3f}, {ci[1]:6.3f}]" if np.isfinite(v) else "   n/a"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default="results/processed")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args(argv)
    processed = Path(args.processed)
    flows = load_processed(processed)
    if flows.empty:
        print("no E1-E3 flows that pass QA; run `python -m analysis.parse` first")
        return 1
    homo = same_algorithm(flows)
    ccs = sorted(homo["cc"].unique())

    rtt_rows = []
    # loss-based runs without several loss events are still in their slow-start transient
    transient = homo["cc"].isin(LOSS_BASED) & (homo["loss_episodes"] < MIN_LOSS_EPISODES)
    rtt_base = homo[~transient]
    print(f"RTT exponent γ  (x ∝ RTT^-γ, run fixed effects, multi-RTT runs; excludes "
          f"{homo.loc[transient, 'run_id'].nunique()} loss-based runs with < {MIN_LOSS_EPISODES} loss episodes)")
    for cc in ccs:
        for col in ("rtt_ms", "srtt_ms"):
            for buf, sub in [("all", rtt_base)] + list(rtt_base.groupby("buffer_bdp")):
                f = fit_rtt_exponent(sub, cc, col, args.boot)
                if f.n_runs:
                    rtt_rows.append({**f.row(), "buffer_bdp": buf})
                    print(f"  {cc:6s} {col:8s} buf {str(buf):5s} γ = {_fmt_ci(f.gamma, f.gamma_ci)}"
                          f"  runs {f.n_runs:3d}  R² {f.r2:.2f}")
    pd.DataFrame(rtt_rows).to_csv(processed / "fit_rtt.csv", index=False)

    price_rows, fits = [], {}
    # a loss price needs several congestion events in the window to be an equilibrium value
    in_eq = homo[homo["loss_episodes"] >= MIN_LOSS_EPISODES]
    n_out = homo["run_id"].nunique() - in_eq["run_id"].nunique()
    print(f"\nPrice response  log x = c − (1/α)·log p − γ·log RTT  (same-algorithm runs; "
          f"loss price excludes {n_out} runs with < {MIN_LOSS_EPISODES} loss episodes)")
    for cc in ccs:
        for rtt_col, price_col in (("srtt_ms", "loss_rate"), ("rtt_ms", "loss_rate"), ("rtt_ms", "queue_delay_ms")):
            f = fit_price_response(in_eq if price_col == "loss_rate" else homo, cc, rtt_col, price_col, args.boot)
            fits[(cc, rtt_col, price_col)] = f
            price_rows.append(f.row())
            print(f"  {cc:6s} p={price_col:14s} rtt={rtt_col:8s} α = {_fmt_ci(f.alpha, f.alpha_ci)}  "
                  f"γ = {_fmt_ci(f.gamma, f.gamma_ci)}  R² {f.r2:5.2f}  n {f.n_obs:4d} "
                  f"(dropped {f.n_zero_price} at p=0){'' if f.valid else '  no finite α'}")
    pd.DataFrame(price_rows).to_csv(processed / "fit_price.csv", index=False)

    err = []
    for rtt_col in ("srtt_ms", "rtt_ms"):
        by_cc = {cc: fits[(cc, rtt_col, "loss_rate")] for cc in ccs}
        err.append(num_prediction_error(flows, by_cc, rtt_col))
    err = pd.concat(err, ignore_index=True)
    err.to_csv(processed / "num_errors.csv", index=False)
    print("\nNUM split prediction (loss price), mean |share error| per run")
    if err.empty:
        print("  no multi-flow runs to predict")
        return 0
    ok = err[err["predicted"]]
    for (rtt_col, mixed), g in ok.groupby(["rtt_col", "mixed"]):
        print(f"  rtt={rtt_col:8s} {'mixed-algorithm' if mixed else 'same-algorithm '}  "
              f"MAE {g['share_mae'].mean():.3f}  (median {g['share_mae'].median():.3f}, runs {len(g)})")
    skipped = err[~err["predicted"]]
    if len(skipped):
        print(f"  not predicted (an algorithm has no finite α): {skipped['run_id'].nunique()} runs")
    print(f"\nwrote {processed}/fit_rtt.csv, fit_price.csv, num_errors.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
