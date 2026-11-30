import pytest

from qm.data import close_matrix, demo_ohlcv


@pytest.fixture(scope="session")
def ohlcv():
    return demo_ohlcv(n_stocks=40, years=6)


@pytest.fixture(scope="session")
def px(ohlcv):
    return close_matrix(ohlcv)
