"""The two gates that decide whether a result counts.

1. Deflated Sharpe, which needs the trial count from the factor log. Without it the
   multiple-testing adjustment silently does nothing, which is worse than absent.
2. Forecasters measured against `naive_blend` on the months they actually cover, and
   kept out of the backtest table when they are too thin to mean anything.
"""

import json

import numpy as np
import pandas as pd
import pytest

from qm import backtest as bt
from qm import stats
from qm.cli import MIN_FORECASTER_MONTHS, _join_forecasters, _with_dsr
from qm.factor_lab import logged_trials
from qm.features import build_panel
from qm.model import naive_blend

NL = chr(10)


def _write_log(path, sharpes):
    """One JSON record per line, as factor_lab appends them."""
    body = [json.dumps({"name": "x", "ls_sharpe": s}) for s in sharpes]
    path.write_text(NL.join(body) + NL, encoding="utf-8")
    return path


# -- trial counting ------------------------------------------------------------


def test_missing_log_counts_nothing(tmp_path):
    assert logged_trials(tmp_path / "absent.jsonl") == (0, [])


def test_log_is_counted_and_de_annualised(tmp_path):
    path = _write_log(tmp_path / "factor_log.jsonl", [1.2, -0.5, None])
    path.write_text(path.read_text(encoding="utf-8") + NL, encoding="utf-8")  # blank line
    n, sharpes = logged_trials(path)
    assert n == 3, "a record with no Sharpe is still a trial"
    assert len(sharpes) == 2
    assert sharpes[0] == pytest.approx(1.2 / 12**0.5)


def test_unparseable_line_still_counts(tmp_path):
    path = tmp_path / "factor_log.jsonl"
    path.write_text('{"ls_sharpe": 1.0}' + NL + "not json at all" + NL, encoding="utf-8")
    n, sharpes = logged_trials(path)
    assert n == 2 and len(sharpes) == 1


# -- deflated Sharpe in the research table -------------------------------------


def test_dsr_column_is_added_and_no_higher_than_psr(px, tmp_path):
    panel = build_panel(px)
    series = {
        "a": bt.backtest(panel, panel["mom_12_1"]),
        "b": bt.backtest(panel, panel["resid_mom"]),
        "bench": bt.equal_weight(panel),
    }
    table = _with_dsr(series, tmp_path / "absent.jsonl").set_index("strategy")
    assert "DSR" in table.columns
    for name in series:
        assert table.loc[name, "DSR"] <= table.loc[name, "PSR"] + 1e-12, name


def test_more_logged_trials_lower_the_dsr(px, tmp_path):
    """The whole point: the bar must rise as more ideas are tried.

    Both logs are drawn from one distribution, because `deflated_sharpe` scales its
    bar by the *dispersion* of the trial Sharpes as well as by their count. Writing
    one identical Sharpe 500 times would shrink that dispersion and lower the bar,
    which would say nothing about the trial count.
    """
    panel = build_panel(px)
    series = {"a": bt.backtest(panel, panel["mom_12_1"])}
    rng = np.random.default_rng(0)
    few = _write_log(tmp_path / "few.jsonl", [float(x) for x in rng.normal(0.5, 0.3, 5)])
    many = _write_log(tmp_path / "many.jsonl", [float(x) for x in rng.normal(0.5, 0.3, 500)])
    assert (_with_dsr(series, many)["DSR"] < _with_dsr(series, few)["DSR"]).all()


def test_deflated_sharpe_falls_back_cleanly_on_one_trial():
    r = pd.Series([0.01, -0.02, 0.03] * 20)
    assert stats.deflated_sharpe(r, 1, []) == stats.probabilistic_sharpe(r)


# -- the forecaster gate -------------------------------------------------------


@pytest.fixture
def panel_with_blend(px):
    panel = build_panel(px)
    return panel.join(naive_blend(panel))


def _cache(path, panel, months, model="ours"):
    """A forecaster score cache covering the last `months` months of the panel."""
    dates = panel.index.get_level_values("date").unique().sort_values()[-months:]
    rows = [{"date": d, "ticker": t, "kronos_ret": 0.01, "contaminated": False}
            for d in dates for t in panel.xs(d, level="date").index[:20]]
    pd.DataFrame(rows).assign(model=model).to_parquet(path, index=False)
    return path


def test_no_cache_means_no_forecasters(panel_with_blend, tmp_path):
    panel, usable = _join_forecasters(panel_with_blend, tmp_path / "absent.parquet")
    assert usable == []
    assert panel.equals(panel_with_blend)


def test_forecaster_is_joined_and_offered_when_thick_enough(panel_with_blend, tmp_path):
    path = _cache(tmp_path / "k.parquet", panel_with_blend, MIN_FORECASTER_MONTHS + 2)
    panel, usable = _join_forecasters(panel_with_blend, path)
    assert usable == [("forecaster: ours", "fc_ours")]
    assert "fc_ours" in panel.columns and panel["fc_ours"].notna().any()


def test_thin_forecaster_is_reported_but_not_backtested(panel_with_blend, tmp_path):
    path = _cache(tmp_path / "k.parquet", panel_with_blend, MIN_FORECASTER_MONTHS - 6)
    panel, usable = _join_forecasters(panel_with_blend, path)
    assert usable == [], "too few months to sit next to multi-year numbers"
    assert "fc_ours" in panel.columns, "still joined, so its IC is still reported"


def test_contaminated_scores_are_dropped(panel_with_blend, tmp_path):
    path = _cache(tmp_path / "k.parquet", panel_with_blend,
                  MIN_FORECASTER_MONTHS + 2, model="kronos")
    pd.read_parquet(path).assign(contaminated=True).to_parquet(path, index=False)
    panel, usable = _join_forecasters(panel_with_blend, path)
    assert usable == []
    assert panel["fc_kronos"].isna().all()
