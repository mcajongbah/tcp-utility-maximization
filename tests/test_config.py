from pathlib import Path

import pytest

from tcpnum.config import FlowSpec, RunConfig, expand_matrix, load_matrix

EXP_DIR = Path(__file__).resolve().parent.parent / "experiments"


def test_matrix_sizes_match_plan():
    sizes = {p.stem: len(load_matrix(p)) for p in EXP_DIR.glob("*.yaml")}
    assert sizes == {"e0_sanity": 5, "e1_rtt": 108, "e2_pairings": 72, "e3_price": 72}


def test_buffer_pkts_is_bdp_at_reference_rtt():
    cfg = RunConfig(exp="t", name="t", flows=(FlowSpec("cubic", 20),), bw_mbps=100, ref_rtt_ms=100, buffer_bdp=1)
    assert cfg.buffer_pkts == 833            # 100 Mbit/s * 100 ms / 1500 B
    assert RunConfig(**{**cfg.__dict__, "buffer_bdp": 0.25, "ref_rtt_ms": 50}).buffer_pkts == 104


def test_templates_keep_types_and_index_lists():
    runs = expand_matrix({
        "experiment": "x", "reps": 2, "defaults": {"duration_s": 60, "warmup_s": 10},
        "blocks": [{"name": "{pair[0]}-{pair[1]}-n{n}",
                    "grid": {"pair": [["reno", "bbr"]], "n": [3]},
                    "flows": [{"cc": "{pair[0]}", "rtt_ms": 10},
                              {"cc": "{pair[1]}", "rtt_ms": 40, "count": "{n}"}]}],
    })
    assert len(runs) == 2 and {r.rep for r in runs} == {0, 1}
    r = runs[0]
    assert r.name == "reno-bbr-n3"
    assert [f.cc for f in r.flows] == ["reno", "bbr", "bbr", "bbr"]
    assert [f.start_s for f in r.flows] == [0, 1, 2, 3]       # default 1 s stagger
    assert r.steady_window() == (13.0, 59.0)


def test_grid_keys_that_are_fields_set_the_field():
    runs = expand_matrix({"experiment": "x", "blocks": [{
        "name": "b{buffer_bdp}", "grid": {"buffer_bdp": [0.5, 4]},
        "flows": [{"cc": "cubic", "rtt_ms": 10}]}]})
    assert [r.buffer_bdp for r in runs] == [0.5, 4]


def test_run_id_is_stable_and_config_sensitive():
    a = RunConfig(exp="t", name="t", flows=(FlowSpec("cubic", 20),))
    b = RunConfig(exp="t", name="t", flows=(FlowSpec("cubic", 20),))
    c = RunConfig(exp="t", name="t", flows=(FlowSpec("cubic", 21),))
    assert a.run_id == b.run_id != c.run_id
    assert RunConfig.from_dict({**a.to_dict(), "buffer_pkts": 833}) == a


def test_ids_unique_across_all_experiments():
    ids = [r.run_id for p in EXP_DIR.glob("*.yaml") for r in load_matrix(p)]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("bad", [
    {"cc": "vegas", "rtt_ms": 10},
    {"cc": "cubic", "rtt_ms": 0},
    {"cc": "cubic", "rtt_ms": 10, "start_s": 0.5},
])
def test_invalid_flows_rejected(bad):
    with pytest.raises(ValueError):
        FlowSpec(**bad)


def test_unknown_default_key_rejected():
    with pytest.raises(ValueError, match="unknown keys"):
        expand_matrix({"experiment": "x", "defaults": {"bufer_bdp": 1},
                       "blocks": [{"flows": [{"cc": "cubic", "rtt_ms": 10}]}]})


def test_window_too_short_rejected():
    with pytest.raises(ValueError, match="too short"):
        RunConfig(exp="t", name="t", flows=(FlowSpec("cubic", 20, start_s=50),), duration_s=60, warmup_s=10)
