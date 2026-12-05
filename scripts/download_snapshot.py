"""Restore the data snapshot into ``data/`` (the "run from a file on drive" regime).

Source, in order of precedence:
  1. ``--file PATH``: a local copy of ``sma_capstone_snapshot.zip``
  2. ``--url URL``, else the ``SNAPSHOT_URL`` environment variable, else ``config.SNAPSHOT_URL``.
     Google Drive links are downloaded with ``gdown``: a file link, or a shared folder link
     (the zip is then found by name inside the folder). Other URLs use ``requests``.

Usage:
    python scripts/download_snapshot.py                     # uses SNAPSHOT_URL
    python scripts/download_snapshot.py --file snapshot/sma_capstone_snapshot.zip
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

DEST_ZIP = ROOT / "snapshot" / "sma_capstone_snapshot.zip"


def resolve_url(cli_url: str | None) -> str:
    url = cli_url or os.environ.get("SNAPSHOT_URL") or config.SNAPSHOT_URL
    if not url:
        raise SystemExit(
            "No snapshot URL: set the SNAPSHOT_URL environment variable or config.SNAPSHOT_URL "
            "(the link to sma_capstone_snapshot.zip), or pass --file / --url. Without a snapshot, "
            "use full mode: python main.py --mode full --retrain (downloads everything from the APIs).")
    return url


def drive_file_id(url: str, name: str) -> str:
    """File ID from a Google Drive file link, or from a shared folder link by file name."""
    if "/folders/" in url:
        import gdown
        files = gdown.download_folder(url, skip_download=True, quiet=True) or []
        for f in files:
            if Path(f.path).name == name:
                return f.id
        raise SystemExit(f"{name} not found in the shared Drive folder: {url}")
    m = re.search(r"/d/([\w-]+)", url) or re.search(r"[?&]id=([\w-]+)", url)
    if not m:
        raise SystemExit(f"cannot read a Google Drive file ID from: {url}")
    return m.group(1)


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(exist_ok=True)
    if "drive.google.com" in url or "docs.google.com" in url:
        import gdown
        gdown.download(id=drive_file_id(url, dest.name), output=str(dest), quiet=False)
    else:
        import requests
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
    if not dest.exists() or not zipfile.is_zipfile(dest):
        raise SystemExit(f"download failed or not a zip file: {dest}")


def restore(zip_path: Path) -> None:
    """Extract into data/ (only paths inside data/ are accepted)."""
    data = config.DATA_DIR.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            target = (data / name).resolve()
            if data not in target.parents:
                raise SystemExit(f"unsafe path in snapshot: {name}")
        z.extractall(data)
        print(f"restored {len(z.namelist())} files into data/")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path)
    ap.add_argument("--url")
    a = ap.parse_args()
    if a.file:
        src = a.file
    else:
        download(resolve_url(a.url), DEST_ZIP)
        src = DEST_ZIP
    restore(src)


if __name__ == "__main__":
    main()
