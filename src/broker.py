"""Alpaca PAPER trading adapter: latest signals -> target orders.

* The base URL is fixed to Alpaca's paper-trading endpoint; there is no way to
  point this module at a live account.
* Keys come from ``ALPACA_API_KEY`` / ``ALPACA_SECRET_KEY`` (environment or .env).
* Default is a DRY RUN: intended orders are printed and appended to
  ``logs/broker_orders.csv``. Orders are submitted only with ``--execute``.

Order logic (equal weight, long only, mirrors the frozen strategy):
  target value per BUY signal = (equity * capital_fraction) / number of BUY signals;
  symbols held but no longer signalled are sold; held symbols that are signalled
  again are topped up / trimmed to the target. Stocks use fractional notional
  market orders (``notional``), crypto uses notional orders on ``BTC/USD``-style
  pairs (Binance ``XXXUSDT`` -> Alpaca ``XXX/USD``).

Strategy v2 (``--strategy v2``) instead moves the holdings to the target weights of
``reports/latest_allocation_<market>.csv`` (core proxy, satellite names, cash).

Usage:
    python -m src.broker --market us_stocks            # dry run
    python -m src.broker --market us_stocks --strategy v2   # dry run, v2 target weights
    python -m src.broker --market crypto --execute     # submit to the PAPER account
"""

from __future__ import annotations

import argparse
import csv
import os
from datetime import datetime, timezone

import pandas as pd
import requests

import config

PAPER_BASE_URL = "https://paper-api.alpaca.markets"     # fixed: paper trading only
MIN_ORDER_USD = 1.0


def to_alpaca_symbol(symbol: str, market: str) -> str:
    """Binance ``ETHUSDT`` -> ``ETH/USD``; stock tickers ``BRK-B`` -> ``BRK.B``."""
    if market == "crypto":
        base = symbol[:-4] if symbol.endswith("USDT") else symbol
        return f"{base}/USD"
    return symbol.replace("-", ".")


class PaperClient:
    """Tiny REST client for the Alpaca paper API (account, positions, orders)."""

    def __init__(self, key: str, secret: str, session: requests.Session | None = None):
        self.s = session or requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})

    def _req(self, method: str, path: str, **kw):
        r = self.s.request(method, PAPER_BASE_URL + path, timeout=20, **kw)
        r.raise_for_status()
        return r.json()

    def equity(self) -> float:
        return float(self._req("GET", "/v2/account")["equity"])

    def positions(self) -> dict[str, float]:
        """Market value per held symbol."""
        return {p["symbol"]: float(p["market_value"]) for p in self._req("GET", "/v2/positions")}

    def submit(self, order: dict) -> dict:
        return self._req("POST", "/v2/orders", json=order)


def build_orders(signals: pd.DataFrame, market: str, equity: float, positions: dict[str, float],
                 capital_fraction: float = 1.0) -> list[dict]:
    """Target orders from a ``latest_signals`` frame (pure function, unit-tested).

    Args:
        signals: columns ``symbol`` and ``action`` (BUY rows are targets).
        market: ``crypto`` or ``us_stocks`` (symbol mapping and time in force).
        equity: account equity in USD.
        positions: current market value per Alpaca symbol (only this market's symbols
            are touched: crypto pairs contain "/", stock tickers do not).
        capital_fraction: share of equity allocated to this market.

    Returns:
        Alpaca order dicts (``symbol``, ``side``, ``notional``, ``type``, ``time_in_force``).
    """
    tif = "gtc" if market == "crypto" else "day"
    buys = [to_alpaca_symbol(s, market) for s in signals.loc[signals["action"] == "BUY", "symbol"]]
    mine = {s: v for s, v in positions.items() if ("/" in s) == (market == "crypto")}
    target = equity * capital_fraction / len(buys) if buys else 0.0
    orders = []
    for sym in sorted(set(mine) - set(buys)):                       # exit unsignalled holdings
        if mine[sym] >= MIN_ORDER_USD:
            orders.append({"symbol": sym, "side": "sell", "notional": round(mine[sym], 2),
                           "type": "market", "time_in_force": tif})
    for sym in buys:                                                # move to the target value
        diff = target - mine.get(sym, 0.0)
        if abs(diff) >= MIN_ORDER_USD:
            orders.append({"symbol": sym, "side": "buy" if diff > 0 else "sell",
                           "notional": round(abs(diff), 2), "type": "market",
                           "time_in_force": tif})
    return orders


def build_orders_from_weights(targets: dict[str, float], market: str, equity: float,
                              positions: dict[str, float], capital_fraction: float = 1.0) -> list[dict]:
    """Orders that move this market's holdings to target WEIGHTS (Strategy v2).

    Args:
        targets: source symbol (``SPY``, ``BTCUSDT``, ...) -> weight of the capital
            given to this market; the rest stays in cash.
        market, equity, positions, capital_fraction: as in ``build_orders``.
    """
    tif = "gtc" if market == "crypto" else "day"
    cap = equity * capital_fraction
    want = {}
    for s, w in targets.items():
        if w > 0:
            a = to_alpaca_symbol(s, market)
            want[a] = want.get(a, 0.0) + cap * w
    mine = {s: v for s, v in positions.items() if ("/" in s) == (market == "crypto")}
    orders = []
    for sym in sorted(set(mine) | set(want)):
        diff = want.get(sym, 0.0) - mine.get(sym, 0.0)
        if abs(diff) >= MIN_ORDER_USD:
            orders.append({"symbol": sym, "side": "buy" if diff > 0 else "sell",
                           "notional": round(abs(diff), 2), "type": "market", "time_in_force": tif})
    return sorted(orders, key=lambda o: o["side"] != "sell")      # sells first


def v2_targets(market: str) -> dict[str, float]:
    """Target weights from ``reports/latest_allocation_<market>.csv`` (cash rows dropped)."""
    a = pd.read_csv(config.PROJECT_DIR / "reports" / f"latest_allocation_{market}.csv")
    a = a[a["component"] != "cash"]
    return a.groupby("symbol")["weight_in_portfolio"].sum().to_dict()


def _log_orders(orders: list[dict], market: str, executed: bool) -> None:
    path = config.PROJECT_DIR / "logs" / "broker_orders.csv"
    path.parent.mkdir(exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["logged_at", "market", "executed", "symbol", "side", "notional"])
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for o in orders:
            w.writerow([now, market, executed, o["symbol"], o["side"], o["notional"]])


def run(market: str, execute: bool = False, capital_fraction: float = 1.0,
        client: PaperClient | None = None, dry_run_equity: float = 10_000.0,
        strategy: str = "v1") -> list[dict]:
    """Build (and with ``execute`` submit) the orders for the latest signals of a market.

    ``strategy="v2"`` uses the target weights of ``reports/latest_allocation_<market>.csv``.
    """
    from src.notify import _load_dotenv
    _load_dotenv()
    if strategy not in ("v1", "v2"):
        raise ValueError(strategy)
    signals = (pd.read_csv(config.PROJECT_DIR / "reports" / f"latest_signals_{market}.csv")
               if strategy == "v1" else None)
    key, secret = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
    if client is None and key and secret:
        client = PaperClient(key, secret)
    if client is not None:
        equity, positions = client.equity(), client.positions()
    else:
        if execute:
            raise SystemExit("ALPACA_API_KEY / ALPACA_SECRET_KEY are not set: cannot --execute")
        equity, positions = dry_run_equity, {}
    if strategy == "v2":
        orders = build_orders_from_weights(v2_targets(market), market, equity, positions,
                                           capital_fraction)
    else:
        orders = build_orders(signals, market, equity, positions, capital_fraction)
    for o in orders:
        print(("SUBMIT " if execute else "DRY RUN ") + f"{o['side']:4s} {o['symbol']:10s} ${o['notional']:,.2f}")
    if not orders:
        print("no orders (no BUY signals and nothing to exit)")
    if execute:
        for o in orders:
            client.submit(o)
    _log_orders(orders, market, executed=execute)
    return orders


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Alpaca PAPER orders from the latest signals")
    ap.add_argument("--market", choices=["crypto", "us_stocks"], required=True)
    ap.add_argument("--execute", action="store_true", help="submit to the PAPER account")
    ap.add_argument("--capital-fraction", type=float, default=1.0)
    ap.add_argument("--strategy", choices=["v1", "v2"], default="v1",
                    help="v1: latest BUY signals (equal weight); v2: regime target weights")
    a = ap.parse_args()
    run(a.market, execute=a.execute, capital_fraction=a.capital_fraction, strategy=a.strategy)
