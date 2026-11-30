"""Broker adapters. The broker is a counterparty to reconcile against, not the truth.

Two implementations behind one protocol:

- `AlpacaPaper` talks to Alpaca's paper endpoint. Credentials come from the
  environment (`APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`), optionally loaded from a
  local `.env` which is git-ignored. They are never passed as arguments, never
  logged, never written to the ledger, and never printed -- `describe()` reports only
  whether a key is present and its last four characters.
- `SimBroker` fills deterministically at a supplied price with no network. The whole
  monthly cycle runs and is tested against it, so nothing about the cycle depends on
  having credentials or a live endpoint.

Every submission carries a deterministic `client_order_id` from `qm.ledger`, so a
retry after a crash is rejected by the broker as a duplicate rather than doubling a
position. That guard is tested against `SimBroker`.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

log = logging.getLogger(__name__)

ENV_KEY = "APCA_API_KEY_ID"
ENV_SECRET = "APCA_API_SECRET_KEY"
PAPER_ENDPOINT = "https://paper-api.alpaca.markets"


def load_env(path: str | Path = ".env") -> list[str]:
    """Read KEY=VALUE lines from a local .env into the environment.

    Returns the names it set, never the values. Existing environment variables win,
    so a shell export beats the file. The file is git-ignored; this function is the
    only place that reads it, and it does not log what it found.
    """
    p = Path(path)
    if not p.exists():
        return []
    names = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name, value = name.strip(), value.strip().strip('"').strip("'")
        if not name or name in os.environ:
            continue
        os.environ[name] = value
        names.append(name)
    return names


def credentials_present() -> tuple[bool, str]:
    """Whether paper credentials are usable, and a safe description of them.

    The description never contains a secret: only the last four characters of the
    key id, which is not sensitive on its own and is enough to tell two keys apart.
    """
    key, secret = os.environ.get(ENV_KEY, ""), os.environ.get(ENV_SECRET, "")
    placeholders = {"", "YOUR_NEW_PAPER_KEY", "YOUR_NEW_PAPER_SECRET",
                    "YOUR_KEY", "YOUR_SECRET", "changeme"}
    if key in placeholders or secret in placeholders:
        return False, "not set (or still the placeholder from .env.example)"
    if len(key) < 8 or len(secret) < 8:
        return False, "present but implausibly short; check for a truncated paste"
    return True, f"key ending {key[-4:]}, secret length {len(secret)}"


@dataclass(frozen=True)
class Order:
    ticker: str
    side: str           # "buy" or "sell"
    qty: float
    client_order_id: str

    def __post_init__(self) -> None:
        if self.side not in ("buy", "sell"):
            raise ValueError(f"side must be buy or sell, got {self.side!r}")
        if self.qty <= 0:
            raise ValueError(f"qty must be positive, got {self.qty}")


@dataclass(frozen=True)
class Fill:
    ticker: str
    side: str
    qty: float
    price: float
    client_order_id: str
    commission: float = 0.0


class Broker(Protocol):
    def describe(self) -> str: ...
    def account(self) -> dict[str, float]: ...
    def positions(self) -> pd.Series: ...
    def submit(self, orders: list[Order]) -> list[Fill]: ...


@dataclass
class SimBroker:
    """Deterministic paper fills, no network. Used for tests and dry runs.

    Fills at the supplied mark with an optional slippage in basis points, applied
    against the trade so it is always a cost. Rejects a `client_order_id` it has
    already seen, which is how the duplicate-order guard is proven.
    """

    prices: pd.Series
    cash: float = 100_000.0
    slippage_bps: float = 0.0
    commission_per_order: float = 0.0
    _qty: dict[str, float] = field(default_factory=dict)
    _seen: set[str] = field(default_factory=set)

    def describe(self) -> str:
        return (f"SimBroker (no network), {len(self.prices)} marks, "
                f"slippage {self.slippage_bps:g}bps")

    def account(self) -> dict[str, float]:
        pos = self.positions()
        mv = float((pos * self.prices.reindex(pos.index)).dropna().sum()) if len(pos) else 0.0
        return {"cash": self.cash, "market_value": mv, "equity": self.cash + mv}

    def positions(self) -> pd.Series:
        held = {k: v for k, v in self._qty.items() if abs(v) > 1e-9}
        return pd.Series(held, dtype=float).sort_index()

    def submit(self, orders: list[Order]) -> list[Fill]:
        fills = []
        for o in orders:
            if o.client_order_id in self._seen:
                log.warning("rejecting duplicate client_order_id for %s %s",
                            o.side, o.ticker)
                continue
            mark = self.prices.get(o.ticker)
            if mark is None or pd.isna(mark):
                log.error("no mark for %s; order not filled", o.ticker)
                continue
            slip = 1 + (self.slippage_bps / 1e4) * (1 if o.side == "buy" else -1)
            price = float(mark) * slip
            sign = 1.0 if o.side == "buy" else -1.0
            self._qty[o.ticker] = self._qty.get(o.ticker, 0.0) + sign * o.qty
            self.cash -= sign * o.qty * price + self.commission_per_order
            self._seen.add(o.client_order_id)
            fills.append(Fill(o.ticker, o.side, o.qty, price, o.client_order_id,
                              self.commission_per_order))
        return fills


@dataclass
class AlpacaPaper:
    """Alpaca paper trading. Requires the `paper` extra and environment credentials."""

    def __post_init__(self) -> None:
        ok, why = credentials_present()
        if not ok:
            raise RuntimeError(
                f"Alpaca paper credentials are {why}. Put {ENV_KEY} and {ENV_SECRET} "
                f"in a local .env (git-ignored) or export them, then retry. "
                f"Never commit them or paste them into a chat.")
        try:
            from alpaca.trading.client import TradingClient
        except ImportError as exc:
            raise RuntimeError(
                'Alpaca support needs the paper extra: pip install -e ".[paper]"') from exc
        self._client = TradingClient(os.environ[ENV_KEY], os.environ[ENV_SECRET],
                                     paper=True)

    def describe(self) -> str:
        _, why = credentials_present()
        acct = self._client.get_account()
        return (f"Alpaca paper ({why}); account {acct.status}, "
                f"equity {float(acct.equity):,.2f}")

    def account(self) -> dict[str, float]:
        a = self._client.get_account()
        return {"cash": float(a.cash), "market_value": float(a.long_market_value or 0),
                "equity": float(a.equity)}

    def positions(self) -> pd.Series:
        rows = {p.symbol: float(p.qty) for p in self._client.get_all_positions()}
        return pd.Series(rows, dtype=float).sort_index()

    def submit(self, orders: list[Order]) -> list[Fill]:
        """Submit market orders. Returns only what the broker confirmed as filled.

        An order the broker accepts but has not yet filled is deliberately not
        returned as a fill: the ledger records intent separately, and reconciliation
        is what closes the gap. Inventing a fill here would make our record disagree
        with reality in the direction that looks tidier.
        """
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        fills: list[Fill] = []
        for o in orders:
            req = MarketOrderRequest(
                symbol=o.ticker, qty=o.qty,
                side=OrderSide.BUY if o.side == "buy" else OrderSide.SELL,
                time_in_force=TimeInForce.DAY, client_order_id=o.client_order_id)
            try:
                placed = self._client.submit_order(req)
            except Exception as exc:  # noqa: BLE001 - one bad symbol must not stop the cycle
                log.error("order rejected for %s %s: %s", o.side, o.ticker, exc)
                continue
            filled_qty = float(getattr(placed, "filled_qty", 0) or 0)
            avg = getattr(placed, "filled_avg_price", None)
            if filled_qty > 0 and avg:
                fills.append(Fill(o.ticker, o.side, filled_qty, float(avg),
                                  o.client_order_id))
            else:
                log.info("%s %s accepted but not yet filled; reconciliation will catch it",
                         o.side, o.ticker)
        return fills


def get_broker(kind: str, prices: pd.Series | None = None,
               cash: float = 100_000.0, **kw: Any) -> Broker:
    if kind == "sim":
        if prices is None:
            raise ValueError("the simulator needs marks to fill against")
        return SimBroker(prices=prices, cash=cash, **kw)
    if kind == "alpaca":
        return AlpacaPaper()
    raise ValueError(f"unknown broker {kind!r}; expected 'sim' or 'alpaca'")
