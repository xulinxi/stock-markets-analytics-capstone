"""Telegram notification of a pipeline run (status, new signals, data update summary).

Reads ``TELEGRAM_BOT_TOKEN`` and ``TELEGRAM_CHAT_ID`` from the environment (or a
``.env`` file in the project root). When either is unset the message is only
printed (dry run), so the pipeline never fails because of notifications.
"""

from __future__ import annotations

import os

import requests

import config

TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"


def _load_dotenv() -> None:
    """Minimal .env reader (KEY=VALUE lines); existing environment variables win."""
    path = config.PROJECT_DIR / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def format_message(summary: dict) -> str:
    """Plain-text message for one market's run summary (see ``src.pipeline.run``)."""
    lines = [f"[{summary.get('status', '?').upper()}] {summary['market']} ({summary['mode']} mode, "
             f"{summary.get('seconds', 0):.0f}s)"]
    if "fetch" in summary:
        f = summary["fetch"]
        lines.append("data update: " + ", ".join(f"{k}={v}" for k, v in f.items()
                                                  if isinstance(v, (int, float, str)))[:300])
    if "freshness" in summary:
        fr = summary["freshness"]
        lines.append(f"latest stored bar: {fr['latest_bar']} ({fr['age_hours']}h old)")
    # Strategy v2 is the project's main strategy, so it comes first; the v1 ML signals
    # are the baseline and are shown with their benchmark so the comparison is explicit.
    if "v2" in summary:
        v = summary["v2"]
        if "error" in v:
            lines.append(f"strategy v2: not available ({v['error'][:120]})")
        else:
            names = ", ".join(f"{k} {w:.0%}" for k, w in v.get("satellite_names", {}).items() if w > 0)
            lines.append(f"Strategy v2 (main) @ {v['ts']}: regime {v['regime']} ({v['regime_name']}) -> "
                         f"core {v['core']:.0%} / satellite {v['satellite']:.0%} / cash {v['cash']:.0%}"
                         + (f"; satellite: {names}" if names else ""))
            t = v.get("test") or {}
            if t:
                lines.append(f"  v2 test: {t['total_return']:+.1%} vs {t['benchmark']} "
                             f"{t['benchmark_total_return']:+.1%} (Sharpe {t['sharpe']:.2f} vs "
                             f"{t['benchmark_sharpe']:.2f})")
    if "latest_bar" in summary:
        if summary.get("regime_off"):
            lines.append(f"v1 ML signals (baseline) @ {summary['latest_bar']}: regime filter OFF, "
                         "stay in cash")
        else:
            buys = summary.get("buy", [])
            lines.append(f"v1 ML signals (baseline) @ {summary['latest_bar']}: "
                         f"BUY {', '.join(buys) if buys else 'none'}")
    if "strategy" in summary:
        s = summary["strategy"]
        ev = f" (v1 simulation, {s['evaluation']})" if "evaluation" in s else ""
        line = f"  v1 {s['name']} test{ev}: {s['test_total_return']:+.1%}"
        if "benchmark" in s:
            line += f" vs {s['benchmark']} {s['benchmark_total_return']:+.1%}"
        line += f" (Sharpe {s['test_sharpe']:.2f}"
        if "benchmark_sharpe" in s:
            line += f" vs {s['benchmark_sharpe']:.2f}"
        lines.append(line + ")")
    if "error" in summary:
        lines.append(f"error: {summary['error']}")
    lines.append("Educational project, not investment advice.")
    return "\n".join(lines)


def send_telegram(text: str, timeout: int = 15) -> bool:
    """Send ``text``; returns True when sent, False on dry run or failure (never raises)."""
    _load_dotenv()
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("[telegram dry run]\n" + text)
        return False
    try:
        r = requests.post(TELEGRAM_URL.format(token=token), timeout=timeout,
                          data={"chat_id": chat, "text": text})
        r.raise_for_status()
        return True
    except requests.RequestException as e:
        print(f"[telegram] send failed: {type(e).__name__}")
        return False


def notify_run(summary: dict) -> bool:
    """Format and send (or print) the message for one run summary."""
    return send_telegram(format_message(summary))
