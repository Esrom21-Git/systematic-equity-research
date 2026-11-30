import math

import numpy as np
import pandas as pd
import pytest

from qm import backtest as bt
from qm import stats
from qm.factor_lab import Candidate, evaluate
from qm.features import FEATURE_SIGNS, FEATURES, build_panel
from qm.model import MODEL_KINDS, make_model, naive_blend, walk_forward
from qm.signals import momentum_12_1
from qm.universe import ever_members, membership_mask, membership_spells


def test_momentum_formula():
    px = pd.DataFrame({"A": np.arange(1, 400, dtype=float)})
    assert np.isclose(momentum_12_1(px).iloc[-1, 0], px.iloc[-22, 0] / px.iloc[-253, 0] - 1)


def test_panel_has_features_and_label(px):
    panel = build_panel(px)
    assert set(FEATURES) <= set(panel.columns) and "fwd_ret" in panel.columns
    zmeans = panel.groupby(level="date")["mom_12_1"].mean()
    assert zmeans.abs().max() < 0.2  # cross-sectionally centred (clipping shifts it slightly)


def test_membership_mask_excludes_non_members(px):
    members = pd.DataFrame(True, index=px.index, columns=px.columns)
    members.loc[:, px.columns[0]] = False
    panel = build_panel(px, members)
    assert px.columns[0] not in panel.index.get_level_values("ticker")


def test_vendored_membership_is_sane():
    s = membership_spells()
    assert {"ticker", "start_date", "end_date"} <= set(s.columns)
    assert len(ever_members("2016-01-01")) > 550  # more than today's 503: departed names kept
    d = pd.DatetimeIndex([pd.Timestamp("2020-06-30")])
    mask = membership_mask(d, ever_members("2016-01-01"))
    assert 490 <= mask.iloc[0].sum() <= 510


def test_costs_reduce_returns(px):
    panel = build_panel(px)
    free = bt.backtest(panel, panel["mom_12_1"], cost_bps=0)
    costly = bt.backtest(panel, panel["mom_12_1"], cost_bps=50)
    assert (costly <= free + 1e-12).all() and costly.sum() < free.sum()


def test_holm_matches_hand_calculation():
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03})
    adj = stats.holm(p)
    assert math.isclose(adj["a"], 0.03)
    assert math.isclose(adj["c"], 0.06)
    assert math.isclose(adj["b"], 0.06)  # monotone: never below the previous step


def test_psr_behaviour():
    rng = np.random.default_rng(0)
    good = pd.Series(rng.normal(0.02, 0.04, 120))
    noise = pd.Series(rng.normal(0.0, 0.04, 120))
    assert stats.probabilistic_sharpe(good) > 0.99
    assert 0.05 < stats.probabilistic_sharpe(noise) < 0.95
    assert stats.deflated_sharpe(good, 100, [0.1, -0.1, 0.2, 0.0]) < \
        stats.probabilistic_sharpe(good)


def test_factor_lab_rejects_pure_noise(px):
    rng = np.random.default_rng(3)
    noise = Candidate("noise", "none", "none",
                      lambda p: pd.DataFrame(rng.normal(size=p.shape), p.index, p.columns))
    res = evaluate(px, [noise], log_path=None)
    assert res.loc[0, "decision"] == "reject"


def test_factor_lab_rejects_wrong_sign(px):
    flipped = Candidate("anti_mom", "deliberately inverted", "test",
                        lambda p: -momentum_12_1(p))
    res = evaluate(px, [flipped], log_path=None)
    assert res.loc[0, "decision"] == "reject"


def test_every_feature_has_a_declared_direction():
    assert set(FEATURE_SIGNS) == set(FEATURES)
    assert set(FEATURE_SIGNS.values()) <= {-1, 1}


def test_blend_applies_declared_signs(px):
    """A feature declared negative must push the blend down, not up."""
    panel = build_panel(px)
    blend = naive_blend(panel)
    for f, sign in FEATURE_SIGNS.items():
        corr = blend.corr(panel[f], method="spearman")
        assert corr * sign > 0, f"{f} enters the blend with the wrong sign"


def test_blend_needs_no_training_and_covers_more_months(px):
    """The baseline has no warmup, which is why the CLI compares on a common window."""
    panel = build_panel(px)
    blend_months = naive_blend(panel).dropna().index.get_level_values("date").nunique()
    ml_months = (walk_forward(panel, min_train_months=40, retrain_every=100)
                 .dropna().index.get_level_values("date").nunique())
    assert blend_months > ml_months


def test_make_model_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown model kind"):
        make_model(kind="magic")


def test_both_model_kinds_produce_scores(px):
    panel = build_panel(px)
    for kind in MODEL_KINDS:
        s = walk_forward(panel, min_train_months=40, retrain_every=100, kind=kind)
        assert s.notna().any() and np.isfinite(s.dropna()).all(), kind
