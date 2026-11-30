"""Runs our adapter through the real Kronos predictor code with a tiny untrained model.

The model code is vendored at qm/vendor/kronos, so this no longer needs a clone or
KRONOS_REPO -- only torch, from the `kronos` extra. No weights are downloaded, so
this checks the plumbing, not forecast quality.
"""

from pathlib import Path

import pandas as pd
import pytest

from qm.kronos_signal import kronos_scores

VENDORED = Path(__file__).parent.parent / "qm" / "vendor" / "kronos" / "kronos.py"


def test_adapter_runs_real_kronos_predictor(ohlcv):
    torch = pytest.importorskip("torch", reason="needs the kronos extra")
    from qm.vendor.kronos import Kronos, KronosPredictor, KronosTokenizer

    torch.manual_seed(0)
    tok = KronosTokenizer(d_in=6, d_model=32, n_heads=2, ff_dim=64, n_enc_layers=1,
                          n_dec_layers=1, ffn_dropout_p=0, attn_dropout_p=0, resid_dropout_p=0,
                          s1_bits=4, s2_bits=4, beta=0.05, gamma0=1.0, gamma=1.1, zeta=0.05,
                          group_size=4)
    mdl = Kronos(s1_bits=4, s2_bits=4, n_layers=1, d_model=32, n_heads=2, ff_dim=64,
                 ffn_dropout_p=0, attn_dropout_p=0, resid_dropout_p=0, token_dropout_p=0,
                 learn_te=True)
    predictor = KronosPredictor(mdl.eval(), tok.eval(), device="cpu", max_context=512)
    small = ohlcv[ohlcv["ticker"].isin(sorted(ohlcv["ticker"].unique())[:4])]
    out = kronos_scores(small, pd.DatetimeIndex([pd.Timestamp("2026-10-30")]), predictor,
                        lookback=120, horizon=5, sample_count=2, batch_size=4)
    assert len(out) == 4 and out["kronos_ret"].notna().all()


def test_vendored_package_matches_upstream_layout():
    """Guard the one patch we applied: the package must import relatively."""
    src = VENDORED.read_text(encoding="utf-8")
    assert "from .module import *" in src, "vendored kronos.py lost its relative import"
    assert "from model.module import *" not in src, "upstream absolute import came back"
    assert 'sys.path.append("../")' not in src, "upstream sys.path hack came back"
