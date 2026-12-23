"""Signal calculations ported from diversified_etf_rotation_backtest.ipynb."""

from __future__ import annotations

import fcntl
import json
import math
import os
import tempfile
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import timedelta
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

import numpy as np
import pandas as pd


def str2bool(value):
    valid = {
        "true": True,
        "t": True,
        "1": True,
        "on": True,
        "yes": True,
        "false": False,
        "f": False,
        "0": False,
        "off": False,
        "no": False,
    }

    if isinstance(value, bool):
        return value

    lower_value = str(value).strip().lower()
    if lower_value in valid:
        return valid[lower_value]
    else:
        raise ValueError('invalid literal for boolean: "%s"' % value)


def getenv_float(name: str, default: float) -> float:
    """
    Read an environment variable as a float.

    - Returns `default` if the variable is missing
    - Returns `default` if conversion fails
    """
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def getenv_int(name: str, default: int) -> int:
    """
    Read an environment variable as an integer.

    - Returns `default` if the variable is missing
    - Returns `default` if conversion fails
    """
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def is_paper_account():
    """Read ALPACA_PAPER; default to the paper endpoint."""
    return str2bool(os.getenv("ALPACA_PAPER", True))


def get_app_state():
    state = (os.getenv("APP_STATE") or os.getenv("RUN_MODE") or "").strip().upper()
    if state not in {"LIVE", "PAPER", "OBSERVE"}:
        raise ValueError("APP_STATE must be LIVE, PAPER, or OBSERVE.")
    return state


def nyse_sessions(start, end):
    import pandas_market_calendars as mcal

    return mcal.get_calendar("NYSE").valid_days(start, end).tz_localize(None)


def monthly_rebalance_day(date):
    date = pd.Timestamp(date).tz_localize(None).normalize()
    start = date.replace(day=1)
    return nyse_sessions(start, start + pd.offsets.MonthEnd(0))[-1]


def result_trade_today(result):
    return bool(
        result.get("meta", {}).get("trade_today", result.get("status") == "rebalanced")
    )


def format_observe_allocations(weights):
    if not isinstance(weights, dict):
        return []
    entries = [(s, float(w)) for s, w in weights.items() if abs(float(w)) > 1e-12]
    return [
        f"{s}: {w * 100:.2f}%"
        for s, w in sorted(entries, key=lambda item: item[1], reverse=True)
    ]


def build_strategy_snapshot_for_reporting(
    portfolio, *, api, config, equity_fraction, state_path=None
):
    if portfolio.get("weights"):
        return portfolio
    snapshot = run_single_iteration(
        api,
        config=config,
        equity_fraction=equity_fraction,
        state_path=state_path,
        force_rebalance=True,
        is_live_trade=False,
        persist_state=False,
    )
    meta = dict(snapshot.get("meta", {}))
    for key in ("reason", "scheduled_rebalance_day", "date", "trade_today"):
        if key in portfolio.get("meta", {}):
            meta[key] = portfolio["meta"][key]
    return {**snapshot, "meta": meta, "orders": []}


@dataclass(frozen=True)
class StrategyConfig:
    universe: tuple = ("SPY", "VXUS", "TLT", "GLD")
    cash: str = "SGOV"
    history_start: str = "2007-01-01"
    top_n: int = 2
    exit_rank: int = 5
    momentum_lookbacks: tuple = (63, 126, 252)
    momentum_weights: tuple = (0.50, 0.30, 0.20)
    trend_ma: int = 150
    vol_lookback: int = 20
    target_vol: float = 0.20
    use_momentum_leverage_gate: bool = True
    max_gross_exposure: float = 1.25
    normal_gross_cap: float = 1.00
    leverage_momentum_lookbacks: tuple = (63, 126, 252)
    leverage_on_required_positive: int = 3
    leverage_off_min_positive: int = 2
    high_vol_adjustment_enabled: bool = True
    high_vol_threshold: float = 1.20
    high_vol_weight_multiplier: float = 0.40
    high_vol_reference_lookback: int = 252
    use_ema_smoothing: bool = True
    ema_alpha: float = 0.30
    use_hysteresis: bool = True


def validate_config(cfg):
    if (
        not cfg.universe
        or len(set(cfg.universe)) != len(cfg.universe)
        or cfg.cash in cfg.universe
    ):
        raise ValueError("Require distinct risky ETFs and a separate cash ETF.")
    if not cfg.momentum_lookbacks or len(cfg.momentum_lookbacks) != len(
        cfg.momentum_weights
    ):
        raise ValueError(
            "Momentum lookbacks and weights must have equal nonzero length."
        )
    if not np.isclose(sum(cfg.momentum_weights), 1) or any(
        w < 0 for w in cfg.momentum_weights
    ):
        raise ValueError("Momentum weights must be nonnegative and sum to one.")
    if any(
        not isinstance(n, int) or n < 1
        for n in (
            *cfg.momentum_lookbacks,
            *cfg.leverage_momentum_lookbacks,
            cfg.trend_ma,
            cfg.top_n,
            cfg.exit_rank,
            cfg.leverage_on_required_positive,
            cfg.leverage_off_min_positive,
        )
    ):
        raise ValueError("Lookbacks and selection counts must be positive integers.")
    if cfg.vol_lookback < 2 or cfg.high_vol_reference_lookback < cfg.vol_lookback:
        raise ValueError("Require reference lookback >= volatility lookback >= 2.")
    if cfg.exit_rank < cfg.top_n or not 0 < cfg.ema_alpha <= 1:
        raise ValueError("Require exit_rank >= top_n and 0 < ema_alpha <= 1.")
    if any(
        not math.isfinite(v) or v <= 0
        for v in (
            cfg.target_vol,
            cfg.max_gross_exposure,
            cfg.normal_gross_cap,
            cfg.high_vol_threshold,
        )
    ):
        raise ValueError(
            "Volatility target, exposure cap, and threshold must be positive and finite."
        )
    if not 0 < cfg.high_vol_weight_multiplier <= 1:
        raise ValueError("High-volatility multiplier must be in (0, 1].")
    if len(cfg.leverage_momentum_lookbacks) != 3:
        raise ValueError("LEVERAGE_MOMENTUM_LOOKBACKS must contain three horizons.")
    horizon_count = len(cfg.leverage_momentum_lookbacks)
    if not 1 <= cfg.leverage_on_required_positive <= horizon_count:
        raise ValueError("Invalid LEVERAGE_ON_REQUIRED_POSITIVE.")
    if not 1 <= cfg.leverage_off_min_positive <= cfg.leverage_on_required_positive:
        raise ValueError("Invalid LEVERAGE_OFF_MIN_POSITIVE.")


def normalize_prices(prices, symbols, today):
    """Keep only completed sessions, never fill missing observations."""
    prices = prices.reindex(columns=list(symbols)).copy()
    index = pd.DatetimeIndex(pd.to_datetime(prices.index))
    if index.tz is not None:
        index = index.tz_convert("America/New_York").tz_localize(None)
    prices.index = index.normalize()
    prices = prices.loc[~prices.index.duplicated(keep="last")].sort_index()
    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.where(np.isfinite(prices) & prices.gt(0))
    return prices.loc[prices.index < today].dropna(how="all")


def load_prices(api, symbols, start, end, adjustment="all", feed="iex"):
    from alpaca.data.timeframe import TimeFrame

    bars = api.get_bars(
        list(symbols),
        TimeFrame.Day,
        start=start,
        end=end,
        adjustment=adjustment,
        feed=feed,
    )
    frame = bars.df
    if frame.empty:
        raise ValueError("Alpaca returned no daily bars.")
    if isinstance(frame.index, pd.MultiIndex):
        return frame["close"].unstack("symbol")
    if len(symbols) == 1:
        return frame[["close"]].rename(columns={"close": symbols[0]})
    raise ValueError("Expected symbol/timestamp indexed Alpaca bars.")


def prepare_research_data(prices, cfg):
    risky = prices.loc[:, list(cfg.universe)]
    raw = sum(
        weight * risky.pct_change(lookback, fill_method=None)
        for lookback, weight in zip(cfg.momentum_lookbacks, cfg.momentum_weights)
    )
    smoothed = raw.ewm(alpha=cfg.ema_alpha, adjust=False, min_periods=1).mean()
    ranking = smoothed if cfg.use_ema_smoothing else raw.copy()
    moving_average = risky.rolling(cfg.trend_ma, min_periods=cfg.trend_ma).mean()
    trend = risky.gt(moving_average) & risky.notna()
    returns = risky.pct_change(fill_method=None)
    volatility = returns.rolling(
        cfg.vol_lookback, min_periods=cfg.vol_lookback
    ).std() * np.sqrt(252)
    leverage_returns = {
        lookback: risky.pct_change(lookback, fill_method=None)
        for lookback in cfg.leverage_momentum_lookbacks
    }
    leverage_available = pd.DataFrame(True, index=risky.index, columns=risky.columns)
    leverage_positive_count = pd.DataFrame(0, index=risky.index, columns=risky.columns)
    for values in leverage_returns.values():
        leverage_available &= values.notna()
        leverage_positive_count += values.gt(0).astype(int)
    leverage_positive_count = leverage_positive_count.where(leverage_available)
    strong_momentum = (
        leverage_positive_count.eq(len(cfg.leverage_momentum_lookbacks))
        & leverage_available
    )
    reference = (
        volatility.rolling(
            cfg.high_vol_reference_lookback, min_periods=cfg.vol_lookback
        )
        .median()
        .shift(1)
    )
    ratio = volatility.div(reference.replace(0, np.nan))
    trigger = ratio.ge(cfg.high_vol_threshold).fillna(False)
    if not cfg.high_vol_adjustment_enabled:
        trigger.loc[:, :] = False
    return {
        "momentum_score": raw,
        "smoothed_score": smoothed,
        "ranking_score": ranking,
        "moving_average": moving_average,
        "trend_filter": trend,
        "eligibility": trend & ranking.notna() & volatility.notna() & risky.notna(),
        "risky_returns": returns,
        "realized_volatility": volatility,
        "leverage_momentum_returns": leverage_returns,
        "leverage_positive_count": leverage_positive_count,
        "strong_momentum": strong_momentum,
        "high_vol_reference": reference,
        "high_vol_ratio": ratio,
        "high_vol_trigger": trigger,
    }


def select_etfs(research, date, previous, cfg):
    eligible = [s for s in cfg.universe if research["eligibility"].at[date, s]]
    scores = (
        research["ranking_score"]
        .loc[date, eligible]
        .dropna()
        .sort_values(ascending=False, kind="mergesort")
    )
    ranks = {s: i + 1 for i, s in enumerate(scores.index)}
    if cfg.use_hysteresis:
        retained = sorted(
            (
                s
                for s in dict.fromkeys(previous)
                if ranks.get(s, math.inf) <= cfg.exit_rank
            ),
            key=ranks.get,
        )
        entrants = [
            s for s in scores.index if ranks[s] <= cfg.top_n and s not in retained
        ]
        selected = (retained + entrants)[: cfg.top_n]
    else:
        selected = list(scores.index[: cfg.top_n])
    return selected, ranks, scores.to_dict()


def calculate_pre_leverage_weights(selected, date, research, cfg):
    """Return the notebook's inverse-volatility sleeve before its leverage policy."""
    window = research["risky_returns"].loc[:date, list(selected)].tail(cfg.vol_lookback)
    valid = [
        s
        for s in selected
        if window[s].count() >= cfg.vol_lookback
        and np.isfinite(window[s].std())
        and window[s].std() * np.sqrt(252) > 1e-4
    ]
    if not valid:
        return pd.Series(dtype=float), np.nan, np.nan
    window = window[valid].dropna()
    if len(window) < cfg.vol_lookback:
        return pd.Series(dtype=float), np.nan, np.nan
    inverse = 1 / (window.std(ddof=1) * np.sqrt(252)).clip(lower=1e-4)
    sleeve = min(len(valid) / cfg.top_n, 1.0)
    preliminary = inverse / inverse.sum() * sleeve
    estimated = float(
        np.sqrt(
            preliminary.to_numpy() @ window.cov().to_numpy() @ preliminary.to_numpy()
        )
        * np.sqrt(252)
    )
    return preliminary, estimated, sleeve


def apply_high_vol_adjustment(risky, date, research, cfg):
    """Apply the notebook's post-target high-volatility haircut."""
    risky = risky.copy()
    if risky.empty or not cfg.high_vol_adjustment_enabled:
        return risky, (), 0.0
    flags = research["high_vol_trigger"].loc[date, risky.index].fillna(False)
    triggered = tuple(flags.index[flags])
    before = float(risky.sum())
    if triggered:
        risky.loc[list(triggered)] *= cfg.high_vol_weight_multiplier
    return risky, triggered, before - float(risky.sum())


def calculate_signal_target(prices, research, target_date, cfg):
    """Replay prior-session signals for NYSE month-end rebalances."""
    month_end = target_date + pd.offsets.MonthEnd(0)
    sessions = nyse_sessions(prices.index[0], month_end)
    month_ends = pd.Series(sessions, index=sessions).resample("ME").last().dropna()
    previous_session = pd.Series(sessions, index=sessions).shift(1)
    warmup = max(
        *cfg.momentum_lookbacks, *cfg.leverage_momentum_lookbacks,
        cfg.trend_ma - 1, cfg.vol_lookback,
    )
    eligible_dates = prices.index[warmup:]
    # The cash ETF never participates in selection or leverage signals. Replay
    # eligible risky history even before the current cash ETF began trading.
    signal_dates = [
        date for date in previous_session.loc[month_ends].dropna()
        if date <= target_date and date in eligible_dates
    ]
    if target_date not in signal_dates:
        signal_dates.append(target_date)
    previous = []
    leverage_state = False
    latest = None
    tolerance = 1e-6

    for date in signal_dates:
        selected, ranks, scores = select_etfs(research, date, previous, cfg)
        previous = selected
        preliminary, estimated, sleeve = calculate_pre_leverage_weights(
            selected, date, research, cfg
        )
        selected_valid = list(preliminary.index)
        counts = (
            research["leverage_positive_count"]
            .loc[date, selected_valid]
            .dropna()
            .astype(int)
        )
        strong = research["strong_momentum"].loc[date, selected_valid].fillna(False)
        preliminary_total = float(preliminary.sum()) if len(preliminary) else 0.0
        strong_weight = (
            float(preliminary.loc[strong.index[strong]].sum()) / preliminary_total
            if preliminary_total > 1e-12
            else 0.0
        )

        if not selected_valid:
            leverage_state = False
        elif cfg.use_momentum_leverage_gate:
            if leverage_state:
                leverage_state = bool(
                    len(counts) == len(selected_valid)
                    and counts.ge(cfg.leverage_off_min_positive).all()
                )
            else:
                leverage_state = bool(
                    strong_weight >= 1.0 - tolerance
                    and len(counts) == len(selected_valid)
                    and counts.ge(cfg.leverage_on_required_positive).all()
                )
        else:
            leverage_state = False

        raw_scalar = (
            max(float(cfg.target_vol / estimated), 0.0)
            if np.isfinite(estimated) and estimated > 1e-8
            else 0.0
        )
        if cfg.use_momentum_leverage_gate:
            gross_cap = (
                cfg.max_gross_exposure
                if leverage_state
                else min(cfg.normal_gross_cap, cfg.max_gross_exposure)
            )
        else:
            gross_cap = cfg.max_gross_exposure
        final_scalar = min(raw_scalar, gross_cap)
        risky, triggered, reduction = apply_high_vol_adjustment(
            preliminary * final_scalar, date, research, cfg
        )
        latest = {
            "date": date,
            "selected": selected_valid,
            "ranks": ranks,
            "scores": scores,
            "risky": risky,
            "estimated_vol": estimated,
            "sleeve": sleeve,
            "raw_vol_scalar": raw_scalar,
            "final_vol_scalar": final_scalar,
            "momentum_leverage_state": leverage_state,
            "strong_momentum_weight": strong_weight,
            "current_gross_cap": gross_cap,
            "positive_momentum_horizon_counts": counts.to_dict(),
            "high_vol_etfs": triggered,
            "high_vol_weight_reduction": reduction,
        }
    return latest


def build_order_plan(weights, budget, positions, prices, min_trade_dollars):
    """Target whole strategy-symbol holdings; leave other account positions alone."""
    held = {p.symbol: Decimal(str(p.qty)) for p in positions}
    orders = []
    for symbol, weight in weights.items():
        quantity = held.get(symbol, Decimal(0))
        if quantity < 0:
            raise ValueError(f"Unexpected short position in strategy symbol {symbol}.")
        price = float(prices[symbol])
        if not math.isfinite(price) or price <= 0:
            raise ValueError(f"Missing or invalid execution price for {symbol}.")
        # The notebook's cash floor is zero; keep this defensive clamp for orders.
        target = (
            Decimal(str(max(0.0, weight) * budget)) / Decimal(str(price))
        ).quantize(Decimal("0.000001"), rounding=ROUND_DOWN)
        delta = target - quantity
        notional = float(abs(delta)) * price
        if delta == 0 or (target != 0 and notional < min_trade_dollars):
            continue
        orders.append(
            {
                "symbol": symbol,
                "side": "buy" if delta > 0 else "sell",
                "qty": str(abs(delta)),
                "estimated_notional": notional,
            }
        )
    return sorted(orders, key=lambda order: order["side"] != "sell")


@contextmanager
def locked_state(path):
    """Serialize cron invocations sharing the same persistent state file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            state = json.loads(path.read_text()) if path.exists() else {}
            yield state
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def save_state(path, state):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(state, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def run_single_iteration(
    api,
    equity_fraction=1.0,
    is_live_trade=False,
    force_rebalance=False,
    *,
    config=None,
    state_path=None,
    now=None,
    prices=None,
    execution_prices=None,
    feed="iex",
    min_trade_dollars=1.0,
    order_timeout=60.0,
    persist_state=None,
):
    """Preview or execute one rebalance.

    Normal runs execute on the final NYSE session of each calendar month using
    the latest completed daily session. Force uses that same latest completed
    data and bypasses only the monthly calendar gate.
    ``equity_fraction`` multiplies total account equity, NOT cash/buying power.
    ``is_live_trade`` enables submissions through the supplied Alpaca adapter.
    The caller configures whether that adapter uses a paper or live account.
    ``prices`` (adjusted history) and ``execution_prices`` (unadjusted prices) are
    optional overrides for reproducible previews/tests.
    Explicit ``persist_state=False`` observes the monthly calendar without any
    state-file writes. ``persist_state=True`` with trading disabled records a
    simulated monthly rebalance. Omitted persistence follows is_live_trade.
    """
    cfg = config or StrategyConfig()
    # Existing direct previews remain stateless. PAPER callers opt into simulation state.
    persist_state = is_live_trade if persist_state is None else persist_state
    if is_live_trade and not persist_state:
        raise ValueError("Order submission requires persistent rebalance state.")
    validate_config(cfg)
    if not math.isfinite(equity_fraction) or not 0 < equity_fraction <= 1:
        raise ValueError("equity_fraction must be in (0, 1].")
    if not math.isfinite(min_trade_dollars) or min_trade_dollars < 0:
        raise ValueError("min_trade_dollars must be finite and nonnegative.")
    if not math.isfinite(order_timeout) or order_timeout <= 0:
        raise ValueError("order_timeout must be positive and finite.")
    timestamp = (
        pd.Timestamp.now(tz="America/New_York") if now is None else pd.Timestamp(now)
    )
    timestamp = (
        timestamp.tz_localize("America/New_York")
        if timestamp.tzinfo is None
        else timestamp.tz_convert("America/New_York")
    )
    today = timestamp.tz_localize(None).normalize()
    month = today.strftime("%Y-%m")
    account = api.get_account()
    account_id = str(account.id)
    path = (
        Path(state_path)
        if state_path
        else Path(__file__).parent / f".rotation-state-{account_id}.json"
    )
    symbols = (*cfg.universe, cfg.cash)
    scheduled_day = monthly_rebalance_day(today)
    meta = {
        "date": today.date().isoformat(),
        "scheduled_rebalance_day": scheduled_day.date().isoformat(),
        "trade_today": False,
        "rebalance_frequency": "M",
    }

    def skipped(reason):
        return {
            "status": "skipped",
            "reason": reason,
            "month": month,
            "weights": {},
            "orders": [],
            "meta": {**meta, "reason": reason},
        }

    context = (
        locked_state(path)
        if persist_state
        else nullcontext(json.loads(path.read_text()) if path.exists() else {})
    )
    with context as state:
        if state and state.get("account_id") != account_id:
            raise ValueError("State file belongs to a different Alpaca account.")
        pending = state.get("pending")
        if pending:
            if not is_live_trade or not pending.get("submission_complete"):
                raise RuntimeError(
                    f"Unfinished rebalance in {path}; reconcile its orders before clearing pending."
                )
            order_statuses = {}
            for order_id in pending.get("submitted", []):
                order = api.get_order(order_id)
                order_statuses[order_id] = getattr(order.status, "value", order.status)
            failed = {
                order_id: status
                for order_id, status in order_statuses.items()
                if status
                in {"canceled", "expired", "rejected", "suspended", "done_for_day"}
            }
            if failed:
                raise RuntimeError(
                    f"Queued rebalance has terminal orders {failed}; reconcile {path}."
                )
            if order_statuses and all(
                status == "filled" for status in order_statuses.values()
            ):
                state.update(
                    last_rebalance_month=pending["month"],
                    last_signal_date=pending.get("signal_date"),
                    selected=pending.get("selected", []),
                    pending=None,
                )
                save_state(path, state)
                return {
                    "status": "rebalanced",
                    "reason": "queued_orders_filled",
                    "month": pending["month"],
                    "weights": pending.get("weights", {}),
                    "orders": [],
                    "order_statuses": order_statuses,
                    "meta": {**meta, "trade_today": True},
                }
            return {
                "status": "pending",
                "reason": "orders_queued_for_next_session",
                "month": pending["month"],
                "weights": pending.get("weights", {}),
                "orders": pending.get("plan", []),
                "order_statuses": order_statuses,
                "meta": {
                    **meta,
                    "trade_today": False,
                    "reason": "orders_queued_for_next_session",
                },
            }
        if not force_rebalance and state.get("last_rebalance_month") == month:
            return skipped("already_rebalanced_this_month")
        if not force_rebalance and today != scheduled_day:
            return skipped("not_scheduled_rebalance_day")
        market_is_open = bool(api.get_clock().is_open) if is_live_trade else False

        if prices is None:
            prices = load_prices(
                api,
                symbols,
                cfg.history_start,
                timestamp.normalize().isoformat(),
                feed=feed,
            )
        prices = normalize_prices(prices, symbols, today)
        if prices.empty:
            raise ValueError("No completed signal session available.")
        sessions = nyse_sessions(prices.index[0], today - pd.Timedelta(days=1))
        candidates = prices.reindex(sessions)
        if candidates.empty:
            raise ValueError("No completed NYSE signal session available.")
        date = candidates.index[-1]
        if not force_rebalance and date.to_period("M") != today.to_period("M"):
            raise ValueError("Price history does not include this month's latest session.")
        if (today - date).days > 7 or candidates.loc[date, list(symbols)].isna().any():
            raise ValueError("Signal prices are stale or missing for one or more ETFs.")
        needed = max(
            max(cfg.momentum_lookbacks) + 1,
            max(cfg.leverage_momentum_lookbacks) + 1,
            cfg.trend_ma,
            cfg.vol_lookback + 1,
        )
        if any(candidates[s].count() < needed for s in cfg.universe):
            raise ValueError(
                f"Insufficient history: require at least {needed} observations per risky ETF."
            )
        research = prepare_research_data(candidates, cfg)
        positions = api.list_positions()
        retired = set(state.get("selected", [])) - set(symbols)
        held_retired = sorted(
            position.symbol for position in positions
            if position.symbol in retired and Decimal(str(position.qty)) != 0
        )
        if is_live_trade and held_retired:
            raise RuntimeError(
                "Previously selected ETFs are still held outside the configured universe: "
                + ", ".join(held_retired)
                + ". Reconcile these positions before switching the live strategy."
            )
        signal = calculate_signal_target(candidates, research, date, cfg)
        selected = signal["selected"]
        ranks = signal["ranks"]
        scores = signal["scores"]
        risky = signal["risky"]
        weights = {s: float(risky.get(s, 0)) for s in cfg.universe}
        weights[cfg.cash] = max(1 - float(risky.sum()), 0.0)
        equity = float(account.equity)
        if not math.isfinite(equity) or equity <= 0:
            raise ValueError("Account equity must be positive and finite.")
        budget = equity * equity_fraction
        if execution_prices is None:
            raw = load_prices(
                api,
                symbols,
                (today - timedelta(days=10)).isoformat(),
                timestamp.normalize().isoformat(),
                adjustment="raw",
                feed=feed,
            )
            raw = normalize_prices(raw, symbols, today)
            if raw.empty or (today - raw.index[-1]).days > 7:
                raise ValueError("Execution prices are stale or missing.")
            execution_prices = raw.iloc[-1]
        plan = build_order_plan(
            weights, budget, positions, execution_prices, min_trade_dollars
        )
        result = {
            "status": "preview",
            "signal_date": date.date().isoformat(),
            "month": month,
            "portfolio_equity": equity,
            "allocation_value": budget,
            "selected": selected,
            "ranks": ranks,
            "scores": scores,
            "target_weights": weights,
            "target_values": {s: w * budget for s, w in weights.items()},
            "financing_value": max(0.0, (float(risky.sum()) - 1.0) * budget),
            "estimated_portfolio_vol": signal["estimated_vol"],
            "raw_vol_scalar": signal["raw_vol_scalar"],
            "final_vol_scalar": signal["final_vol_scalar"],
            "momentum_leverage_state": signal["momentum_leverage_state"],
            "strong_momentum_weight": signal["strong_momentum_weight"],
            "current_gross_cap": signal["current_gross_cap"],
            "positive_momentum_horizon_counts": signal[
                "positive_momentum_horizon_counts"
            ],
            "high_vol_etfs": list(signal["high_vol_etfs"]),
            "high_vol_weight_reduction": signal["high_vol_weight_reduction"],
            "orders": plan,
        }
        result_meta = {
            **meta,
            "trade_today": True,
            "market_data_date": result["signal_date"],
            "gross_risky": float(risky.sum()),
            "cash_weight": weights[cfg.cash],
            "momentum_leverage_state": signal["momentum_leverage_state"],
            "current_gross_cap": signal["current_gross_cap"],
        }
        if not is_live_trade:
            result["weights"] = weights
            result["meta"] = result_meta
            if persist_state:
                state.update(
                    account_id=account_id,
                    last_rebalance_month=month,
                    last_signal_date=result["signal_date"],
                    selected=selected,
                    pending=None,
                )
                save_state(path, state)
                result["status"] = "simulated"
            return result

        if not plan:
            state.update(
                account_id=account_id,
                last_rebalance_month=month,
                last_signal_date=result["signal_date"],
                selected=selected,
                pending=None,
            )
            save_state(path, state)
            result.update(status="rebalanced", weights=weights, meta=result_meta)
            return result

        if getattr(account, "trading_blocked", False):
            raise RuntimeError("Alpaca account is blocked from trading.")
        if any(order.symbol in symbols for order in api.list_orders()):
            raise RuntimeError(
                "Open orders exist for strategy ETFs; wait for or reconcile them first."
            )

        # Check estimated funding before any sales; recheck after sale fills below.
        sells = sum(o["estimated_notional"] for o in plan if o["side"] == "sell")
        buys = sum(o["estimated_notional"] for o in plan if o["side"] == "buy")
        buying_power = float(account.buying_power)
        if not math.isfinite(buying_power) or buys > buying_power + sells:
            raise RuntimeError("Insufficient buying power for the target allocation.")
        state.update(
            account_id=account_id,
            pending={
                "month": month,
                "signal_date": result["signal_date"],
                "selected": selected,
                "weights": weights,
                "plan": plan,
                "submitted": [],
                "submission_complete": False,
            },
        )
        save_state(path, state)
        for order in plan:
            if market_is_open and order["side"] == "buy":
                available = float(api.get_account().buying_power)
                if (
                    not math.isfinite(available)
                    or order["estimated_notional"] > available
                ):
                    raise RuntimeError(
                        f"Insufficient buying power for {order['symbol']}; rebalance remains pending."
                    )
            submitted = api.submit_order(
                symbol=order["symbol"],
                qty=order["qty"],
                side=order["side"],
                type="market",
                time_in_force="day",
            )
            state["pending"]["submitted"].append(str(submitted.id))
            save_state(path, state)
            if not market_is_open:
                continue
            deadline = time.monotonic() + order_timeout
            while True:
                current = api.get_order(str(submitted.id))
                status = getattr(current.status, "value", current.status)
                if status == "filled":
                    break
                if status in {
                    "canceled",
                    "expired",
                    "rejected",
                    "suspended",
                    "done_for_day",
                }:
                    raise RuntimeError(
                        f"Order {submitted.id} ended with {status}; rebalance remains pending."
                    )
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Order {submitted.id} not filled; rebalance remains pending."
                    )
                time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
        state["pending"]["submission_complete"] = True
        save_state(path, state)
        if not market_is_open:
            result.update(
                status="orders_queued",
                reason="orders_queued_for_next_session",
                weights=weights,
                order_ids=list(state["pending"]["submitted"]),
                meta={
                    **result_meta,
                    "trade_today": True,
                    "reason": "orders_queued_for_next_session",
                },
            )
            return result
        state.update(
            last_rebalance_month=month,
            last_signal_date=result["signal_date"],
            selected=selected,
            pending=None,
        )
        save_state(path, state)
        result["status"] = "rebalanced"
        result["weights"] = weights
        result["meta"] = result_meta
        return result


def export_strategy_json(
    result: dict,
    output_path: str = "strategy_export.json",
    *,
    strategy_name: str = "etf-adaptive-rotation",
    equity_fraction: float = 1.0,
    trade_today: bool | None = None,
    liquidate_when_inactive: bool | None = None,
) -> dict:
    """
    Convert a run_single_iteration() result into the external strategy JSON shape
    and write it to disk.

    Rules:
    - positions are all non-zero target weights from result["weights"]
    - when trade_today is true, positions are exported exactly from the target portfolio
    - capital_requested uses meta["gross_risky"] when available, else gross exposure
    - gross/net exposure are computed from the exported positions
    - holding_period_days is inferred from the configured rebalance cadence
    - trade_today is inferred from the strategy result when not provided
    - liquidate_when_inactive is true when equity_fraction == 0, else false
    """
    if not isinstance(result, dict):
        raise TypeError("result must be a dict returned by run_single_iteration()")

    weights = result.get("weights") or {}
    if not isinstance(weights, dict):
        raise TypeError('result["weights"] must be a dict when present')

    positions = []
    for symbol, target_weight in weights.items():
        weight = float(target_weight)
        if abs(weight) <= 1e-12:
            continue
        positions.append({"symbol": symbol, "target_weight": weight})

    gross_exposure = float(sum(abs(p["target_weight"]) for p in positions))
    net_exposure = float(sum(p["target_weight"] for p in positions))

    meta = result.get("meta", {}) or {}
    capital_requested = float(meta.get("gross_risky", gross_exposure))
    updated_date = str(
        meta.get("date") or pd.Timestamp.now(tz="America/New_York").date()
    )

    frequency = meta.get("rebalance_frequency", "M")
    holding_period_days = 30 if frequency == "M" else 7 if frequency == "W" else 0
    if trade_today is None:
        trade_today = result_trade_today(result)
    if liquidate_when_inactive is None:
        liquidate_when_inactive = float(equity_fraction) == 0.0

    payload = {
        "strategy": strategy_name,
        "updated_date": updated_date,
        "initialize_portfolio": True,
        "trade_today": trade_today,
        "liquidate_when_inactive": liquidate_when_inactive,
        "capital_requested": capital_requested,
        "positions": positions,
        "gross_exposure": gross_exposure,
        "net_exposure": net_exposure,
        "holding_period_days": holding_period_days,
    }

    with open(output_path, "w", encoding="ascii") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")

    return payload


def upload_file_to_digitalocean_spaces(
    file_path: str,
    *,
    bucket_name: str,
    region: str,
    object_key: str | None = None,
    access_key: str | None = None,
    secret_key: str | None = None,
    content_type: str = "application/json",
    acl: str | None = None,
) -> dict:
    """Upload a local file to DigitalOcean Spaces via the S3-compatible API."""
    import boto3

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File does not exist: {file_path}")
    if not os.path.isfile(file_path):
        raise IsADirectoryError(
            f"Expected a file path, got a directory or non-file path: {file_path}"
        )
    if not bucket_name:
        raise ValueError("bucket_name is required")
    if not region:
        raise ValueError("region is required")

    spaces_key = access_key or os.getenv("DO_SPACES_KEY")
    spaces_secret = secret_key or os.getenv("DO_SPACES_SECRET")
    if not spaces_key or not spaces_secret:
        raise ValueError(
            "DigitalOcean Spaces credentials are required via arguments or "
            "DO_SPACES_KEY / DO_SPACES_SECRET environment variables."
        )

    key = object_key or os.path.basename(file_path)
    endpoint_url = f"https://{region}.digitaloceanspaces.com"

    client = boto3.client(
        "s3",
        region_name=region,
        endpoint_url=endpoint_url,
        aws_access_key_id=spaces_key,
        aws_secret_access_key=spaces_secret,
    )

    extra_args = {"ContentType": content_type}
    if acl:
        extra_args["ACL"] = acl

    client.upload_file(file_path, bucket_name, key, ExtraArgs=extra_args)

    return {
        "bucket": bucket_name,
        "region": region,
        "object_key": key,
        "endpoint_url": endpoint_url,
        "object_url": f"https://{bucket_name}.{region}.digitaloceanspaces.com/{key}",
    }


# ==========================================
# Optional: simple pretty printer
# ==========================================
def print_orders_table(result: dict):
    lines = []

    def emit(line=""):
        lines.append(line)
        print(line)

    def fmt_num(x, prec=3):
        return (
            f"{x:.{prec}f}"
            if isinstance(x, (int, float, np.floating)) and pd.notna(x)
            else "N/A"
        )

    meta = result.get("meta", {}) or {}
    date = meta.get("date", "N/A")
    reason = meta.get("reason")  # present when it's not a rebalance day
    on = meta.get("on_sleeves", [])
    gross = fmt_num(meta.get("gross_risky"))
    cash = fmt_num(meta.get("cash_weight"))

    # --- NEW: dynamic VT regime diagnostics (stress level) ---
    vt_mode = meta.get("vt_mode", "static")
    vt_target_used = meta.get("vt_target_used", None)
    vt_lkbk_used = meta.get("vt_lkbk_used", None)

    vt_diag = meta.get("vt_diag", {}) or {}
    stress_level = vt_diag.get("regime", "N/A")
    vol_60 = vt_diag.get("vol_60", np.nan)
    dd_6m = vt_diag.get("dd_6m", np.nan)
    avg_corr_60 = vt_diag.get("avg_corr_60", np.nan)

    if reason:
        emit(f"Rebalance date: {date} | reason={reason}")
        if not result.get("orders"):
            emit("(No orders)")
        return "\n".join(lines) + "\n"

    header = (
        f"Rebalance date: {date} | sleeves_on={on} | gross_sleeves={gross} | cash={cash}\n"
        f"VT mode={vt_mode} | stress_level={stress_level} | "
        f"vt_target_used={fmt_num(vt_target_used, 3)} | vt_lkbk_used={vt_lkbk_used}\n"
        f"diag: vol_60={fmt_num(vol_60, 3)} | dd_6m={fmt_num(dd_6m, 3)} | avg_corr_60={fmt_num(avg_corr_60, 3)}"
    )
    emit(header)

    orders = result.get("orders", [])
    if not orders:
        emit("(No orders)")
        return "\n".join(lines) + "\n"

    emit("symbol   action   target_qty   diff     price     alloc_w")
    for o in orders:
        px = o.get("price", np.nan)
        alloc_w = o.get("alloc_w", np.nan)
        emit(
            f"{o['symbol']:6}  {o['action']:6}  {int(o['target_qty']):11d}  {int(o['diff']):6d}  "
            f"{(float(px) if pd.notna(px) else np.nan):9.4f}  {float(alloc_w):.4f}"
        )

    return "\n".join(lines) + "\n"


def print_weights_table(result: dict):
    lines = []

    def emit(line=""):
        lines.append(line)
        print(line)

    meta = result.get("meta", {}) or {}
    weights = result.get("weights", {}) or {}
    date = meta.get("date", "N/A")
    asof = meta.get("asof", "N/A")
    reason = meta.get("reason")

    if reason:
        emit(f"Observation date: {date} | reason={reason}")
        return "\n".join(lines) + "\n"

    emit(f"Observation date: {date} | asof={asof}")
    emit("symbol   alloc_pct")

    non_zero = [
        (symbol, float(weight))
        for symbol, weight in weights.items()
        if abs(float(weight)) > 1e-12
    ]

    for symbol, weight in sorted(non_zero, key=lambda item: item[1], reverse=True):
        emit(f"{symbol:6}  {weight * 100:8.2f}%")

    if not non_zero:
        emit("(No active allocations)")

    return "\n".join(lines) + "\n"
