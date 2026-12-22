#!/usr/bin/env python3
# Copyright (C) 2024-2025 Viktor Kolbasov <contact@studentdotai.com>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


"""Helpers for the real-data snapshot fixtures in ``tests/data/snapshots/``.

Snapshots are clipped copies of real pipeline output produced by
``scripts/make_snapshots.py`` (see ``tests/data/snapshots/README.md``). This module has no
pytest dependency so the same helpers work from notebooks and ad-hoc scripts.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path

SNAPSHOT_DIR = Path(__file__).resolve().parent / "data" / "snapshots"
GRAPH_GZ = "goldengate_graph_weighted.gpkg.gz"
ROUTES = "goldengate_routes.geojson"
ENC_GZ = "goldengate_enc.gpkg.gz"


def load_manifest() -> dict:
    return json.loads((SNAPSHOT_DIR / "manifest.json").read_text())


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_hashes() -> dict[str, str]:
    """``{path relative to SNAPSHOT_DIR: SHA-256}`` of every data file recorded in the manifest."""
    m = load_manifest()
    hashes = {m[part]["file"]: m[part]["sha256"] for part in ("graph", "routes", "enc")}
    raw = m["raw_s57"]
    hashes.update({f"{raw['dir']}/{name}": meta["sha256"] for name, meta in raw["files"].items()})
    return hashes


def verify_snapshot(name: str) -> Path:
    """Return the path of a snapshot file after checking it against ``manifest.json``.

    Raises FileNotFoundError or ValueError, naming the file, so a damaged download or an accidental
    edit is not mistaken for a change caused by an upgrade.
    """
    expected = snapshot_hashes().get(name)
    if expected is None:
        raise ValueError(f"Snapshot file has no hash in manifest.json: {name}")
    path = SNAPSHOT_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Snapshot file is missing: {name} (expected at {path})")
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"Snapshot file does not match manifest.json: {name} (SHA-256 {actual}, expected {expected})")
    return path


def extract_graph_gpkg(dest_dir: Path) -> Path:
    """Decompress the weighted-graph GeoPackage into ``dest_dir`` and return its path."""
    dest = Path(dest_dir) / GRAPH_GZ.removesuffix(".gz")
    with gzip.open(verify_snapshot(GRAPH_GZ), "rb") as src, open(dest, "wb") as out:
        shutil.copyfileobj(src, out)
    return dest


def extract_enc_gpkg(dest_dir: Path) -> Path:
    """Decompress the ENC layer GeoPackage (``S57Advanced`` output for US5OAKFF + US5OAKFG)."""
    dest = Path(dest_dir) / ENC_GZ.removesuffix(".gz")
    with gzip.open(verify_snapshot(ENC_GZ), "rb") as src, open(dest, "wb") as out:
        shutil.copyfileobj(src, out)
    return dest


def load_routes() -> dict[str, dict]:
    """Return ``{"pass1"|"pass2"|"pass3": {"coords": [(lon, lat), ...], "properties": {...}}}``.

    These are the longest in-bbox runs of the real run's pass1 (scout), pass2 (Dijkstra)
    and pass3 (string-pulled) routes.
    """
    data = json.loads(verify_snapshot(ROUTES).read_text())
    return {
        f["properties"]["pass"]: {
            "coords": [tuple(c) for c in f["geometry"]["coordinates"]],
            "properties": f["properties"],
        }
        for f in data["features"]
    }
