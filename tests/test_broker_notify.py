"""Order building (Alpaca paper adapter, mocked client) and notification formatting."""

import pandas as pd
import pytest

from src import broker
from src.notify import format_message, send_telegram


def sig(buys, others=()):
    rows = [{"symbol": s, "action": "BUY"} for s in buys] + [{"symbol": s, "action": "no_trade"} for s in others]
    return pd.DataFrame(rows)


def test_symbol_mapping():
    assert broker.to_alpaca_symbol("ETHUSDT", "crypto") == "ETH/USD"
    assert broker.to_alpaca_symbol("BRK-B", "us_stocks") == "BRK.B"


def test_equal_weight_targets_from_cash():
    orders = broker.build_orders(sig(["AAPL", "MSFT"], ["KO"]), "us_stocks", 10_000, {})
    assert orders == [
        {"symbol": "AAPL", "side": "buy", "notional": 5000.0, "type": "market", "time_in_force": "day"},
        {"symbol": "MSFT", "side": "buy", "notional": 5000.0, "type": "market", "time_in_force": "day"},
    ]


def test_rebalance_exits_and_trims_only_own_market():
    positions = {"AAPL": 6000.0, "KO": 2000.0, "BTC/USD": 3000.0}
    orders = broker.build_orders(sig(["AAPL", "MSFT"]), "us_stocks", 10_000, positions,
                                 capital_fraction=0.8)
    by = {(o["symbol"], o["side"]): o["notional"] for o in orders}
    assert by == {("KO", "sell"): 2000.0, ("AAPL", "sell"): 2000.0, ("MSFT", "buy"): 4000.0}
    assert all("/" not in o["symbol"] for o in orders)        # crypto position untouched


def test_crypto_orders_use_pairs_and_gtc():
    orders = broker.build_orders(sig(["SOLUSDT"]), "crypto", 1_000, {"ETH/USD": 500.0})
    assert {(o["symbol"], o["side"], o["time_in_force"]) for o in orders} == \
        {("ETH/USD", "sell", "gtc"), ("SOL/USD", "buy", "gtc")}


def test_no_buys_sells_everything_of_that_market():
    orders = broker.build_orders(sig([], ["AAPL"]), "us_stocks", 10_000, {"AAPL": 100.0})
    assert orders == [{"symbol": "AAPL", "side": "sell", "notional": 100.0, "type": "market",
                       "time_in_force": "day"}]


class FakeClient:
    def __init__(self):
        self.submitted = []

    def equity(self):
        return 2_000.0

    def positions(self):
        return {}

    def submit(self, order):
        self.submitted.append(order)
        return {"id": "x"}


def test_run_dry_run_submits_nothing_and_execute_submits(tmp_path, monkeypatch):
    monkeypatch.setattr(broker.config, "PROJECT_DIR", tmp_path)
    (tmp_path / "reports").mkdir()
    sig(["AAPL"]).to_csv(tmp_path / "reports" / "latest_signals_us_stocks.csv", index=False)
    c = FakeClient()
    orders = broker.run("us_stocks", execute=False, client=c)
    assert orders and c.submitted == []
    broker.run("us_stocks", execute=True, client=c)
    assert c.submitted == [{"symbol": "AAPL", "side": "buy", "notional": 2000.0,
                            "type": "market", "time_in_force": "day"}]
    assert (tmp_path / "logs" / "broker_orders.csv").exists()


def test_paper_endpoint_is_fixed():
    assert broker.PAPER_BASE_URL == "https://paper-api.alpaca.markets"


def test_telegram_dry_run_without_secrets(monkeypatch, capsys):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setattr("src.notify.config.PROJECT_DIR", __import__("pathlib").Path("/nonexistent"))
    msg = format_message({"market": "crypto", "mode": "fast", "status": "ok", "seconds": 3,
                          "latest_bar": "2026-12-05 10:00", "buy": ["ETHUSDT"],
                          "strategy": {"name": "b_stops", "test_total_return": -0.5, "test_sharpe": -1.0}})
    assert "BUY ETHUSDT" in msg and "not investment advice" in msg
    assert send_telegram(msg) is False
    assert "dry run" in capsys.readouterr().out


def test_v2_orders_from_target_weights_sell_first_and_cash_stays():
    from src.broker import build_orders_from_weights
    orders = build_orders_from_weights({"SPY": 0.35, "MRNA": 0.1, "AAPL": 0.0}, "us_stocks",
                                       10_000.0, {"AAPL": 500.0, "SPY": 1000.0, "BTC/USD": 50.0})
    o = {x["symbol"]: (x["side"], x["notional"]) for x in orders}
    assert o == {"AAPL": ("sell", 500.0), "SPY": ("buy", 2500.0), "MRNA": ("buy", 1000.0)}
    assert orders[0]["side"] == "sell"                      # sells first, crypto untouched
    c = build_orders_from_weights({"BTCUSDT": 0.6}, "crypto", 10_000.0, {"SPY": 100.0})
    assert c == [{"symbol": "BTC/USD", "side": "buy", "notional": 6000.0, "type": "market",
                  "time_in_force": "gtc"}]


def test_notify_message_includes_v2_allocation():
    from src.notify import format_message
    msg = format_message({"market": "us_stocks", "mode": "fast", "status": "ok", "seconds": 3,
                          "v2": {"ts": "2026-12-04", "regime": "R1", "regime_name": "calm bull",
                                 "core": 0.7, "satellite": 0.3, "cash": 0.0,
                                 "satellite_names": {"MRNA": 0.06, "SNOW": 0.06}}})
    assert "regime R1 (calm bull)" in msg and "core 70% / satellite 30% / cash 0%" in msg
    assert "MRNA 6%" in msg
    err = format_message({"market": "crypto", "mode": "fast", "status": "ok", "seconds": 1,
                          "v2": {"error": "RuntimeError: no db"}})
    assert "strategy v2: not available" in err
