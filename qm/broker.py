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
class AssetStatus:
    """What the venue will actually accept for a symbol.

    Fractional support is per-asset, not account-wide. Submitting a fractional
    quantity for a whole-share-only name is rejected, and silently dropping those
    names would distort the book exactly as whole-share rounding did.
    """

    ticker: str
    tradable: bool
    fractionable: bool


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
    def clock(self) -> pd.Timestamp: ...
    def asset_status(self, tickers: list[str]) -> dict[str, AssetStatus]: ...
    def lookup_orders(self, client_order_ids: list[str]) -> dict[str, dict]: ...
    def open_orders(self) -> list[dict]: ...
    def market_status(self) -> dict: ...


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
    # Symbols the venue will not trade, or will only trade in whole shares. Lets
    # tests reproduce Alpaca per-asset behaviour without a network call.
    not_tradable: tuple[str, ...] = ()
    whole_share_only: tuple[str, ...] = ()
    # Simulates the venue accepting an order and the connection then dropping: the
    # order exists at the broker but no fill is returned to the caller.
    drop_after_accept: tuple[str, ...] = ()
    now: pd.Timestamp | None = None
    market_open: bool = True
    _qty: dict[str, float] = field(default_factory=dict)
    _seen: set[str] = field(default_factory=set)
    _accepted: dict[str, dict] = field(default_factory=dict)
    # Orders accepted but not yet filled, which hold buying power.
    _open: list[dict] = field(default_factory=list)

    def describe(self) -> str:
        return (f"SimBroker (no network), {len(self.prices)} marks, "
                f"slippage {self.slippage_bps:g}bps")

    def account(self) -> dict[str, float]:
        pos = self.positions()
        mv = float((pos * self.prices.reindex(pos.index)).dropna().sum()) if len(pos) else 0.0
        reserved = sum(o["notional"] for o in self._open if o["side"] == "buy")
        # `buying_power` is reported ALREADY NET of open buy orders, which is what
        # Alpaca does. A caller must therefore not subtract `reserved` from it again.
        # `reserved_for_open_orders` is informational only, for the incident record.
        available = max(0.0, self.cash - reserved)
        return {"cash": self.cash, "market_value": mv, "equity": self.cash + mv,
                "buying_power": available,
                "non_marginable_buying_power": available,
                "multiplier": 1.0,
                "reserved_for_open_orders": reserved}

    def open_orders(self) -> list[dict]:
        return list(self._open)

    def positions(self) -> pd.Series:
        held = {k: v for k, v in self._qty.items() if abs(v) > 1e-9}
        return pd.Series(held, dtype=float).sort_index()

    def clock(self) -> pd.Timestamp:
        if self.now is not None:
            return pd.Timestamp(self.now)
        return pd.Timestamp.now(tz="UTC")

    def market_status(self) -> dict:
        """The simulator fills immediately, so it is always "open" by construction.

        Stated explicitly because that is exactly where it differs from the venue:
        a real order submitted outside the session queues until the open.
        """
        return {"is_open": self.market_open, "next_open": None, "next_close": None,
                "source": "SimBroker (fills immediately by construction)"}

    def asset_status(self, tickers: list[str]) -> dict[str, AssetStatus]:
        return {t: AssetStatus(t, t not in self.not_tradable,
                               t not in self.whole_share_only) for t in tickers}

    def lookup_orders(self, client_order_ids: list[str]) -> dict[str, dict]:
        """What the venue holds for these ids. The basis of crash recovery."""
        return {i: self._accepted[i] for i in client_order_ids if i in self._accepted}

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
            if o.ticker in self.not_tradable:
                log.error("%s is not tradable at this venue; rejected", o.ticker)
                continue
            slip = 1 + (self.slippage_bps / 1e4) * (1 if o.side == "buy" else -1)
            price = float(mark) * slip
            sign = 1.0 if o.side == "buy" else -1.0
            self._qty[o.ticker] = self._qty.get(o.ticker, 0.0) + sign * o.qty
            self.cash -= sign * o.qty * price + self.commission_per_order
            self._seen.add(o.client_order_id)
            self._accepted[o.client_order_id] = {
                "ticker": o.ticker, "side": o.side, "filled_qty": o.qty,
                "filled_avg_price": price, "status": "filled"}
            # A filled order is no longer open, so it stops reserving buying power.
            self._open = [x for x in self._open
                          if x.get("client_order_id") != o.client_order_id]
            if o.ticker in self.drop_after_accept:
                log.warning("connection dropped after %s %s was accepted",
                            o.side, o.ticker)
                continue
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
        # All figures are passed through as the venue reports them. Alpaca's
        # `buying_power` is ALREADY net of open buy orders, so callers must not
        # subtract reserved amounts from it a second time. It also reflects margin:
        # a paper account typically has multiplier 2, making buying_power about
        # twice equity. `non_marginable_buying_power` is the unlevered figure, and
        # qm/cycle.py caps affordability at cash so the book stays unlevered.
        return {"cash": float(a.cash), "market_value": float(a.long_market_value or 0),
                "equity": float(a.equity),
                "buying_power": float(getattr(a, "buying_power", a.cash) or 0),
                "non_marginable_buying_power": float(
                    getattr(a, "non_marginable_buying_power", a.cash) or 0),
                "multiplier": float(getattr(a, "multiplier", 1) or 1),
                "status": str(getattr(a.status, "value", a.status)),
                "pattern_day_trader": bool(getattr(a, "pattern_day_trader", False)),
                "trading_blocked": bool(getattr(a, "trading_blocked", False)),
                "account_blocked": bool(getattr(a, "account_blocked", False))}

    def open_orders(self) -> list[dict]:
        """Orders the venue still holds. These reserve buying power at Alpaca."""
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        try:
            orders = self._client.get_orders(
                GetOrdersRequest(status=QueryOrderStatus.OPEN))
        except Exception as exc:  # noqa: BLE001
            log.error("could not list open orders: %s", exc)
            raise
        out = []
        for o in orders:
            qty = float(getattr(o, "qty", 0) or 0)
            price = float(getattr(o, "limit_price", 0) or 0)
            out.append({
                "client_order_id": getattr(o, "client_order_id", None),
                "ticker": o.symbol,
                "side": str(getattr(o.side, "value", o.side)),
                "qty": qty,
                "notional": float(getattr(o, "notional", 0) or 0) or qty * price,
                "status": str(getattr(o.status, "value", o.status)),
            })
        return out

    def positions(self) -> pd.Series:
        rows = {p.symbol: float(p.qty) for p in self._client.get_all_positions()}
        return pd.Series(rows, dtype=float).sort_index()

    def clock(self) -> pd.Timestamp:
        """The venue server time. A local record only; see qm/cycle.py on evidence."""
        return pd.Timestamp(self._client.get_clock().timestamp)

    def market_status(self) -> dict:
        """Whether the session is open, and when it next opens or closes.

        An order submitted outside the session is accepted and queued, not filled,
        so acceptance must not read a non-fill as a failure.
        """
        c = self._client.get_clock()
        return {"is_open": bool(c.is_open),
                "next_open": str(getattr(c, "next_open", "")),
                "next_close": str(getattr(c, "next_close", "")),
                "source": "Alpaca /v2/clock"}

    def asset_status(self, tickers: list[str]) -> dict[str, AssetStatus]:
        """Per-asset tradable and fractionable flags, straight from the venue."""
        out: dict[str, AssetStatus] = {}
        for t in tickers:
            try:
                a = self._client.get_asset(t)
                out[t] = AssetStatus(t, bool(a.tradable), bool(a.fractionable))
            except Exception as exc:  # noqa: BLE001 - an unknown symbol is not fatal
                log.warning("could not read asset status for %s: %s", t, exc)
                out[t] = AssetStatus(t, False, False)
        return out

    def lookup_orders(self, client_order_ids: list[str]) -> dict[str, dict]:
        """Find orders the venue already holds, by our stable client_order_id.

        This is how an interrupted submission is recovered: if an order was sent and
        its fill never recorded, the venue still holds it under the same id.
        """
        out: dict[str, dict] = {}
        for cid in client_order_ids:
            try:
                o = self._client.get_order_by_client_id(cid)
            except Exception:  # noqa: BLE001 - absent is the normal case
                continue
            out[cid] = {
                "ticker": o.symbol,
                "side": str(getattr(o.side, "value", o.side)),
                "filled_qty": float(getattr(o, "filled_qty", 0) or 0),
                "filled_avg_price": float(getattr(o, "filled_avg_price", 0) or 0),
                "status": str(getattr(o.status, "value", o.status)),
            }
        return out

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
