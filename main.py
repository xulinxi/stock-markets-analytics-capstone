"""Pipeline entry point (both markets).

Modes:
    full  incremental download from the APIs, incremental transform, (optional
          retrain with --retrain), refresh predictions for every bar, simulate,
          signals for the newest bar, notification.
    fast  no download / transform / training: uses the files in data/ (restored
          from the snapshot) to score the newest stored bar, rebuild the
          simulation tables and write the signals.

Each run writes reports/latest_signals_<market>.csv and appends a row per market
to the run_log table in data/market.duckdb.

Usage:
    python main.py --market all --mode fast
    python main.py --market crypto --mode full
    python main.py --market us_stocks --mode full --retrain
    python main.py --market crypto --mode full --steps fetch,transform
    python main.py --market us_stocks --steps transform --full-transform   # recompute all features
"""

import argparse
import json
import sys

from src import pipeline


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--market", default="all", choices=["crypto", "us_stocks", "all"])
    ap.add_argument("--mode", default="fast", choices=["full", "fast"])
    ap.add_argument("--steps", default=",".join(pipeline.ALL_STEPS),
                    help="comma-separated subset of: " + ",".join(pipeline.ALL_STEPS))
    ap.add_argument("--retrain", action="store_true", help="retune and refit models (full mode)")
    ap.add_argument("--full-transform", action="store_true",
                    help="only with --steps transform: recompute every feature row")
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = set(steps) - set(pipeline.ALL_STEPS)
    if unknown:
        ap.error(f"unknown steps: {sorted(unknown)}")
    markets = ["crypto", "us_stocks"] if args.market == "all" else [args.market]

    failed = False
    for market in markets:
        print(f"=== {market} ({args.mode}) ===", flush=True)
        if steps == ["transform"] and args.full_transform:          # maintenance shortcut
            print(json.dumps(pipeline.transform(market, full=True), default=str))
            continue
        try:
            summary = pipeline.run(market, mode=args.mode, steps=steps, retrain=args.retrain)
        except RuntimeError as e:
            print(f"FAILED: {e}", file=sys.stderr)
            failed = True
            continue
        show = {k: v for k, v in summary.items() if k not in ("train",)}
        print(json.dumps(show, indent=1, default=str))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
