"""Run configurations and YAML experiment matrices.

One ``RunConfig`` describes one emulation run (one dumbbell, N flows, one buffer size,
one repetition). An experiment YAML expands into a list of them:

    experiment: e1_rtt
    reps: 3
    defaults: {bw_mbps: 100, ref_rtt_ms: 100, duration_s: 120, warmup_s: 30}
    blocks:
      - name: "two-{cc}-rttB{rtt_b}-buf{buffer_bdp}"
        grid: {cc: [reno, cubic, bbr], rtt_b: [10, 200], buffer_bdp: [1, 4]}
        flows:
          - {cc: "{cc}", rtt_ms: 10}
          - {cc: "{cc}", rtt_ms: "{rtt_b}"}

Each block's ``grid`` is a cartesian product. Strings in ``name`` and ``flows`` are
templates over defaults + grid values. A string that is exactly one placeholder keeps
the value's type, and ``{pair[0]}`` indexing works. A flow may carry ``count: n`` to
repeat it. Flows start ``stagger_s`` apart unless they give ``start_s``. Grid or
default keys that name a RunConfig field (e.g. ``buffer_bdp``) set that field.

Pure Python: no Mininet import, so this module and its tests run on any machine.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import string
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

MTU_BYTES = 1500
CC_ALGOS = ("reno", "cubic", "bbr")
DEFAULT_STAGGER_S = 1


@dataclass(frozen=True)
class FlowSpec:
    cc: str
    rtt_ms: float
    start_s: int = 0

    def __post_init__(self) -> None:
        if self.cc not in CC_ALGOS:
            raise ValueError(f"unknown congestion control {self.cc!r}; expected one of {CC_ALGOS}")
        if not self.rtt_ms > 0:
            raise ValueError(f"rtt_ms must be > 0, got {self.rtt_ms}")
        if int(self.start_s) != self.start_s or self.start_s < 0:
            raise ValueError(f"start_s must be a non-negative integer (iperf3 -t is integral), got {self.start_s}")


@dataclass(frozen=True)
class RunConfig:
    exp: str
    name: str
    flows: tuple[FlowSpec, ...]
    rep: int = 0
    bw_mbps: float = 100.0
    buffer_bdp: float = 1.0       # bottleneck FIFO size in multiples of the BDP at ref_rtt_ms
    ref_rtt_ms: float = 100.0
    duration_s: int = 120         # every flow ends at t0 + duration_s
    warmup_s: int = 30            # discarded after the LAST flow starts
    ss_interval_s: float = 0.1
    qdisc_interval_s: float = 0.02
    iperf_interval_s: float = 0.5

    def __post_init__(self) -> None:
        if not self.flows:
            raise ValueError(f"{self.name}: no flows")
        object.__setattr__(self, "flows", tuple(
            f if isinstance(f, FlowSpec) else FlowSpec(**f) for f in self.flows))
        lo, hi = self.steady_window()
        if hi - lo < 10:
            raise ValueError(f"{self.name}: steady-state window [{lo}, {hi}] s is too short")
        if not re.fullmatch(r"[A-Za-z0-9._=+-]+", self.name):
            raise ValueError(f"run name {self.name!r} is not filesystem-safe")

    @property
    def n_flows(self) -> int:
        return len(self.flows)

    @property
    def bdp_ref_pkts(self) -> float:
        return self.bw_mbps * 1e6 / 8 * self.ref_rtt_ms / 1e3 / MTU_BYTES

    @property
    def buffer_pkts(self) -> int:
        return max(1, round(self.buffer_bdp * self.bdp_ref_pkts))

    def steady_window(self) -> tuple[float, float]:
        """Seconds after t0 used for steady-state statistics: all flows running, warm-up dropped."""
        last_start = max(f.start_s for f in self.flows)
        return float(last_start + self.warmup_s), float(self.duration_s - 1)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["flows"] = [asdict(f) for f in self.flows]
        return d

    @property
    def run_id(self) -> str:
        digest = hashlib.sha1(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:8]
        return f"{self.name}-rep{self.rep}-{digest}"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunConfig":
        d = dict(d)
        d.pop("buffer_pkts", None)
        d["flows"] = tuple(FlowSpec(**f) for f in d["flows"])
        return cls(**d)


_RUN_FIELDS = {f.name for f in fields(RunConfig)} - {"exp", "name", "flows", "rep"}
_DEFAULT_ONLY_KEYS = {"stagger_s"}
_PLACEHOLDER = re.compile(r"\{([^{}]+)\}")
_FORMATTER = string.Formatter()


def _subst(obj: Any, ctx: dict[str, Any]) -> Any:
    if isinstance(obj, str):
        m = _PLACEHOLDER.fullmatch(obj)
        if m:  # a lone placeholder keeps the value's type (int, float, list...)
            return _FORMATTER.get_field(m.group(1), (), ctx)[0]
        return _FORMATTER.vformat(obj, (), ctx)
    if isinstance(obj, dict):
        return {k: _subst(v, ctx) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_subst(v, ctx) for v in obj]
    return obj


def _expand_flows(templates: list[dict[str, Any]], stagger_s: int) -> tuple[FlowSpec, ...]:
    flows: list[FlowSpec] = []
    for t in templates:
        t = dict(t)
        count = int(t.pop("count", 1))
        for _ in range(count):
            start = t.get("start_s", len(flows) * stagger_s)
            flows.append(FlowSpec(cc=str(t["cc"]), rtt_ms=float(t["rtt_ms"]), start_s=int(start)))
    return tuple(flows)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._=+-]", "_", name)


def expand_matrix(spec: dict[str, Any]) -> list[RunConfig]:
    exp = spec["experiment"]
    reps = int(spec.get("reps", 1))
    defaults = dict(spec.get("defaults", {}))
    unknown = set(defaults) - _RUN_FIELDS - _DEFAULT_ONLY_KEYS
    if unknown:
        raise ValueError(f"{exp}: unknown keys in defaults: {sorted(unknown)}")

    runs: list[RunConfig] = []
    for bi, block in enumerate(spec["blocks"]):
        grid = block.get("grid", {}) or {}
        keys = list(grid)
        for combo in itertools.product(*(grid[k] for k in keys)):
            ctx = {**defaults, **block.get("defaults", {}), **dict(zip(keys, combo))}
            name = _safe_name(str(_subst(block.get("name", f"{exp}-b{bi}"), ctx)))
            flows = _expand_flows(_subst(block["flows"], ctx), int(ctx.get("stagger_s", DEFAULT_STAGGER_S)))
            run_fields = {k: v for k, v in ctx.items() if k in _RUN_FIELDS}
            for rep in range(reps):
                runs.append(RunConfig(exp=exp, name=name, flows=flows, rep=rep, **run_fields))

    ids = [r.run_id for r in runs]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"{exp}: duplicate runs (make block names unique): {sorted(dupes)[:5]}")
    names = {}
    for r in runs:
        if names.setdefault((r.name, r.rep), r.run_id) != r.run_id:
            raise ValueError(f"{exp}: two different configs share the name {r.name!r}")
    return runs


def load_matrix(path: str | Path) -> list[RunConfig]:
    import yaml  # local import: only needed when reading YAML

    with open(path) as fh:
        return expand_matrix(yaml.safe_load(fh))
