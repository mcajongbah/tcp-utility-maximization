"""Formatting helpers behind the report's generated tables, and a smoke run of the generator."""
import re
from pathlib import Path

import pytest

from analysis.tables import Numbers, f2, main, sci, tabular

PROCESSED = Path(__file__).resolve().parents[1] / "results" / "processed"


def test_number_formatting():
    assert f2(2.115) == "2.12" or f2(2.115) == "2.11"           # float rounding, either is fine
    assert f2(-0.56) == r"\ensuremath{-}0.56"                     # a real minus, safe in text and math
    assert f2(float("nan")) == "--" and f2(float("inf")) == r"$\infty$"
    assert sci(2.1e-4) == r"$2.1{\times}10^{-4}$"
    assert sci(0.0) == "0"


def test_macro_names_are_letters_only_and_unique():
    num = Numbers()
    num.add("AlphaRenoMeas", 2.12)
    with pytest.raises(AssertionError):
        num.add("Alpha2", 1.0)
    with pytest.raises(AssertionError):
        num.add("AlphaRenoMeas", 2.0)
    assert r"\newcommand{\AlphaRenoMeas}{2.12}" in num.tex()


def test_tabular_layout():
    t = tabular("lr", ["a", "b"], [["x", "1"], "mid", ["y", "2"]])
    assert t.count(r"\midrule") == 2 and t.strip().endswith(r"\end{tabular}")
    assert "x & 1 \\\\" in t


@pytest.mark.skipif(not (PROCESSED / "fit_price.csv").exists(), reason="needs the processed batch tables")
def test_generator_writes_every_table_and_number(tmp_path):
    assert main(["--processed", str(PROCESSED), "--out", str(tmp_path)]) == 0
    names = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (tmp_path / "numbers.tex").read_text())
    assert len(names) == len(set(names)) > 200
    for tex in ("report.tex", "extended_report.tex"):                # the 3-page report and the long version
        path = Path(__file__).resolve().parents[1] / "report" / tex
        if not path.exists():                                         # report/ is kept out of the repository
            continue
        report = path.read_text()
        used = set(re.findall(r"(?<!\\)\\([A-Z][A-Za-z]+)", report))  # skip \\ line breaks
        defined = set(names) | set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", report))
        assert not (used - defined - {"LaTeX", "FloatBarrier", "Large", "LARGE", "Huge"}), f"{tex} uses a number the generator doesn't write"
    for t in ("tab_pairings", "tab_rtt_two", "tab_rtt_four", "tab_queue", "tab_price_levels",
              "tab_fit_price", "tab_fit_split", "tab_num", "tab_short_pairings", "tab_short_fits"):
        assert (tmp_path / f"{t}.tex").exists()
