"""Build ``snapshot/sma_capstone_snapshot.zip``: everything ``main.py --mode fast`` needs.

Contents (paths relative to ``data/``):
  * features_<market>.parquet, predictions_<market>.parquet (already zstd-compressed)
  * volatility_regime_thresholds_<market>.json
  * models/<market>/*  (joblib models + meta.json)
  * results/<market>/* (tuning tables, metrics, sims, walk-forward, equity curves)
  * market.duckdb      (raw tables + run log; skipped with --no-db or if > --max-db-mb)

Files are stored without re-compression (parquet / joblib are already compressed).

``--results-only`` builds the small ``snapshot/sma_capstone_results.zip`` instead
(results tables incl. Strategy v2's, the models' meta.json, the signal and v2 allocation CSVs): enough for the
dashboard, e.g. on Streamlit Community Cloud.

Usage:  python scripts/make_snapshot.py [--no-db] [--max-db-mb 1000] [--results-only]
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

OUT = ROOT / "snapshot" / "sma_capstone_snapshot.zip"
OUT_RESULTS = ROOT / "snapshot" / "sma_capstone_results.zip"
MARKETS = ["crypto", "us_stocks"]


def snapshot_files(include_db: bool, max_db_mb: float) -> list[Path]:
    d = config.DATA_DIR
    files = []
    for m in MARKETS:
        files += [d / f"features_{m}.parquet", d / f"predictions_{m}.parquet",
                  d / f"volatility_regime_thresholds_{m}.json"]
        files += sorted(p for p in (d / "models" / m).glob("*") if p.is_file())
        files += sorted(p for p in (d / "results" / m).glob("*") if p.is_file())
    db = d / "market.duckdb"
    if include_db and db.exists() and db.stat().st_size / 1e6 <= max_db_mb:
        files.append(db)
    missing = [f for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing files (run the pipeline first): {missing}")
    return files


def results_files() -> list[tuple[Path, str]]:
    """(file, archive name) pairs for the dashboard-only snapshot; names relative to the repo."""
    out = []
    for m in MARKETS:
        out += [(p, p.relative_to(ROOT).as_posix())
                for p in sorted((config.DATA_DIR / "results" / m).glob("*"))
                if p.is_file() and p.suffix in (".csv", ".json", ".parquet")
                and p.name not in ("vector_sims_rows.parquet", "walk_forward_probas.parquet",
                                   "v2_ml_scores.parquet")]
        out.append((config.DATA_DIR / "models" / m / "meta.json",
                    (config.DATA_DIR / "models" / m / "meta.json").relative_to(ROOT).as_posix()))
        for name in (f"latest_signals_{m}.csv", f"latest_allocation_{m}.csv"):
            sig = ROOT / "reports" / name
            if sig.exists():
                out.append((sig, sig.relative_to(ROOT).as_posix()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-db", action="store_true")
    ap.add_argument("--max-db-mb", type=float, default=1000)
    ap.add_argument("--results-only", action="store_true")
    a = ap.parse_args()
    if a.results_only:
        pairs = results_files()
        OUT_RESULTS.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(OUT_RESULTS, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for f, name in pairs:
                z.write(f, name)
        print(f"{OUT_RESULTS.relative_to(ROOT)}: {len(pairs)} files, "
              f"{OUT_RESULTS.stat().st_size / 1e6:,.1f} MB (paths relative to the repo root)")
        return
    files = snapshot_files(not a.no_db, a.max_db_mb)
    OUT.parent.mkdir(exist_ok=True)
    tmp = OUT.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for f in files:
            z.write(f, f.relative_to(config.DATA_DIR).as_posix())
    tmp.replace(OUT)
    total = sum(f.stat().st_size for f in files)
    big = sorted(files, key=lambda f: -f.stat().st_size)[:8]
    print(f"{OUT.relative_to(ROOT)}: {len(files)} files, {OUT.stat().st_size / 1e6:,.0f} MB "
          f"(content {total / 1e6:,.0f} MB)")
    for f in big:
        print(f"  {f.relative_to(config.DATA_DIR).as_posix():45s} {f.stat().st_size / 1e6:8.1f} MB")
    print("db included:", any(f.name == "market.duckdb" for f in files))


if __name__ == "__main__":
    main()
