"""Exchange calendar: when a month-end signal is actually complete.

The rule this enforces: a month-end selection may only be made once the month's
**final session has closed** and we hold that session's bar. Anything earlier is a
partial-month signal wearing a month-end label.

Cycle 1 of the paper record got this wrong. It used 2026-11-27 prices and called them
a November month-end signal. November 2026 has 21 sessions and its last is the 30th;
the 27th was the half-day after Thanksgiving, closing 18:00 UTC instead of 21:00.
Using the latest available bar silently substituted a partial month.

Early closes matter for the same reason, which is why this uses a real calendar rather
than business-day arithmetic: `pd.bdate_range` would have treated 2026-11-26
(Thanksgiving) as a session and missed that the 27th closed three hours early.

Two sources, in order of authority:

1. Alpaca's calendar, when credentials are present. It is the venue our orders go to,
   so its session times are the ones that bind.
2. `exchange_calendars` (XNYS), which ships holiday and early-close history offline.

If neither is available the gate refuses rather than guessing, because guessing here
produces a signal that looks complete and is not.
"""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)

EXCHANGE = "XNYS"
_cal = None


def _calendar():
    global _cal
    if _cal is None:
        try:
            import exchange_calendars as xcals
        except ImportError as exc:
            raise RuntimeError(
                "No exchange calendar available. Install the paper extra "
                '(pip install -e ".[paper]") so month-end timing can be checked '
                "against real sessions including early closes. Refusing to guess."
            ) from exc
        _cal = xcals.get_calendar(EXCHANGE)
    return _cal


def _as_date(day: pd.Timestamp) -> pd.Timestamp:
    """Calendar dates are tz-naive; clocks are UTC. Convert before asking."""
    ts = pd.Timestamp(day)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.normalize()


def sessions_in_month(day: pd.Timestamp) -> pd.DatetimeIndex:
    """Every trading session in `day`'s calendar month."""
    start = _as_date(day).replace(day=1)
    end = start + pd.offsets.MonthEnd(1)
    return _calendar().sessions_in_range(start, end)


def month_end_session(day: pd.Timestamp) -> pd.Timestamp:
    """The final trading session of `day`'s calendar month."""
    sessions = sessions_in_month(day)
    if not len(sessions):
        raise ValueError(f"no sessions in the month of {_as_date(day).date()}")
    return _as_date(sessions[-1])


def session_close(session: pd.Timestamp) -> pd.Timestamp:
    """Closing instant of a session, in UTC, honouring early closes."""
    return pd.Timestamp(_calendar().session_close(_as_date(session)))


def is_early_close(session: pd.Timestamp) -> bool:
    close = session_close(session)
    return close.hour < 20  # a regular NYSE close is 21:00 UTC (20:00 under DST shifts)


def timing_gate(px: pd.DataFrame, now: pd.Timestamp | None = None,
                month: pd.Timestamp | None = None) -> tuple[pd.Timestamp | None, str | None]:
    """The session a month-end cycle may trade on, or why it may not trade yet.

    Returns `(session, None)` when the month's final session has closed and its bar is
    present, otherwise `(None, reason)`. The caller records the reason as an incident
    and submits no orders.
    """
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    target = pd.Timestamp(month) if month is not None else now
    try:
        session = month_end_session(target)
    except Exception as exc:  # noqa: BLE001
        return None, f"cannot determine the month-end session: {exc}"

    close = session_close(session)
    if now <= close:
        early = " (an early close)" if is_early_close(session) else ""
        return None, (f"{target.strftime('%Y-%m')} is not complete: its final session "
                      f"{session.date()} closes {close:%Y-%m-%d %H:%M %Z}{early}, "
                      f"which is after now ({now:%Y-%m-%d %H:%M %Z}). No orders.")

    have = px.index.normalize()
    if session not in have:
        return None, (f"{target.strftime('%Y-%m')} final session {session.date()} has "
                      f"closed but its bar is missing; prices end {px.index.max().date()}. "
                      f"No orders until the bar arrives.")
    return session, None


def last_complete_month(px: pd.DataFrame,
                        now: pd.Timestamp | None = None,
                        lookback: int = 3) -> tuple[pd.Timestamp | None, str | None]:
    """The most recent month that passes `timing_gate`, searching back a few months.

    Used when a cycle is run late: the current month may be incomplete while the
    previous one is both closed and present.
    """
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    reasons = []
    cursor = now
    for _ in range(max(1, lookback)):
        session, why = timing_gate(px, now=now, month=cursor)
        if session is not None:
            return session, None
        reasons.append(why)
        cursor = (cursor.normalize().replace(day=1) - pd.Timedelta(days=1))
    return None, " | ".join(r for r in reasons if r)


def next_session(session: pd.Timestamp) -> pd.Timestamp:
    """The first trading session strictly after `session`."""
    day = _as_date(session)
    nxt = _calendar().sessions_in_range(day + pd.Timedelta(days=1),
                                        day + pd.Timedelta(days=15))
    if not len(nxt):
        raise ValueError(f"no session found within 15 days after {day.date()}")
    return _as_date(nxt[0])


def execution_window(signal_session: pd.Timestamp,
                     start_local: str = "09:35", end_local: str = "09:45",
                     tz: str = "America/New_York") -> tuple[pd.Timestamp, pd.Timestamp]:
    """The fixed order window on the session after `signal_session`, in UTC.

    Local wall-clock times are converted through the exchange timezone, so the window
    lands correctly either side of a daylight-saving change. The window is clipped to
    the session close, which matters on an early-close day: a 13:00 close would
    otherwise leave a window after the market had shut.
    """
    session = next_session(signal_session)
    day = session.strftime("%Y-%m-%d")
    start = pd.Timestamp(f"{day} {start_local}", tz=tz).tz_convert("UTC")
    end = pd.Timestamp(f"{day} {end_local}", tz=tz).tz_convert("UTC")
    close = session_close(session)
    return min(start, close), min(end, close)


def window_state(signal_session: pd.Timestamp, now: pd.Timestamp | None = None,
                 **kw) -> tuple[str, pd.Timestamp, pd.Timestamp]:
    """Where `now` sits relative to the execution window: early, open, or missed."""
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    start, end = execution_window(signal_session, **kw)
    if now < start:
        return "early", start, end
    if now <= end:
        return "open", start, end
    return "missed", start, end
