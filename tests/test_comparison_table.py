"""README §1.1 and the dashboard show the same v1 vs v2 numbers as the stored results.

``src.compare`` reads ``v2_test_metrics.csv`` and ``strategy_metrics.csv``; the README
block between the comparison markers must equal what it generates now. Skipped when
``data/results`` is not present (e.g. in CI).
"""

from pathlib import Path

import pandas as pd
import pytest

import config

ROOT = Path(__file__).resolve().parents[1]
HAVE = all((config.DATA_DIR / "results" / m / f).exists()
           for m in ("crypto", "us_stocks") for f in ("v2_test_metrics.csv", "strategy_metrics.csv"))


@pytest.mark.skipif(not HAVE, reason="stored results not present")
def test_readme_comparison_table_matches_stored_results():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_comparison_table import readme_block
    from src.compare import markdown_block
    assert readme_block((ROOT / "README.md").read_text(encoding="utf-8")) == markdown_block(), \
        "run: python scripts/make_comparison_table.py --write"


@pytest.mark.skipif(not HAVE, reason="stored results not present")
@pytest.mark.parametrize("market", ["crypto", "us_stocks"])
def test_comparison_rows_come_from_the_stored_files(market):
    from src.compare import comparison_table
    from src.strategy_v2 import frozen_cfg
    df = comparison_table(market).set_index("role")
    assert list(df.index) == ["headline", "baseline", "benchmark", "benchmark"]
    res = config.DATA_DIR / "results" / market
    tm = pd.read_csv(res / "v2_test_metrics.csv")
    tm = tm[(tm["cost_mult"] == 1.0) & (tm["extra_delay_bars"] == 0)].set_index("strategy")
    v2 = tm.loc[f"v2_{frozen_cfg(market)['version']}"]
    assert df.loc["headline", "total_return"] == pytest.approx(v2["total_return"], abs=0)
    assert df.loc["baseline", "sharpe"] == pytest.approx(tm.loc["v1_chosen", "sharpe"], abs=0)


def test_console_message_puts_v2_first_and_labels_v1_as_baseline():
    from src.notify import format_message
    msg = format_message({
        "market": "us_stocks", "mode": "fast", "status": "ok", "seconds": 3,
        "latest_bar": "2026-12-04", "buy": [],
        "strategy": {"name": "b_stops", "test_total_return": 0.942, "test_sharpe": 0.76,
                     "benchmark": "SPY buy & hold", "benchmark_total_return": 0.937,
                     "benchmark_sharpe": 0.85},
        "v2": {"ts": "2026-12-04", "regime": "R4", "regime_name": "bear", "core": 0.35,
               "satellite": 0.0, "cash": 0.65, "satellite_names": {},
               "test": {"version": "B", "total_return": 1.41, "sharpe": 1.06,
                        "benchmark": "SPY buy & hold", "benchmark_total_return": 0.937,
                        "benchmark_sharpe": 0.85}}})
    lines = msg.splitlines()
    i_v2 = next(i for i, l in enumerate(lines) if l.startswith("Strategy v2 (main)"))
    i_v1 = next(i for i, l in enumerate(lines) if l.startswith("v1 ML signals (baseline)"))
    assert i_v2 < i_v1
    assert "v2 test: +141.0% vs SPY buy & hold +93.7%" in msg
    assert "v1 b_stops test: +94.2% vs SPY buy & hold +93.7%" in msg
    assert lines[-1] == "Educational project, not investment advice."
