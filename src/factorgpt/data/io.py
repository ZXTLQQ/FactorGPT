"""Versioned file input and stable dataset fingerprints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .schema import normalise_bars


def read_table(path: str | Path) -> pd.DataFrame:
    """Read CSV or Parquet without silently choosing a data schema."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.suffix.lower() == ".parquet":
        return pd.read_parquet(source)
    if source.suffix.lower() == ".csv":
        frame = pd.read_csv(source, dtype={"symbol": "string"})
        if "symbol" in frame:
            frame["symbol"] = frame["symbol"].str.strip()
        return frame
    raise ValueError("only .parquet and .csv inputs are supported")


def load_bars(
    path: str | Path,
    *,
    volume_unit: str,
    amount_unit: str,
    price_adjustment: str,
    vwap_adjustment: str = "none",
) -> pd.DataFrame:
    """Load bars with explicit units and adjustment declarations."""

    return normalise_bars(
        read_table(path),
        volume_unit=volume_unit,
        amount_unit=amount_unit,
        price_adjustment=price_adjustment,
        vwap_adjustment=vwap_adjustment,
    )


def load_announcements(path: str | Path) -> pd.DataFrame:
    frame = read_table(path)
    for column in ("report_date", "ann_date"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="raise").dt.normalize()
    return frame


def load_membership(path: str | Path) -> pd.DataFrame:
    frame = read_table(path)
    for column in ("start_date", "end_date"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="raise").dt.normalize()
    return frame


def dataframe_fingerprint(frame: pd.DataFrame) -> str:
    """Hash values, column names and dtypes in deterministic row order."""

    digest = hashlib.sha256()
    names = list(frame.columns)
    digest.update(json.dumps(names, ensure_ascii=False).encode("utf-8"))
    digest.update(json.dumps([str(frame[name].dtype) for name in names]).encode("utf-8"))
    if len(frame):
        ordered = frame.sort_values(names, kind="mergesort", na_position="first")
        hashed = pd.util.hash_pandas_object(ordered, index=False, categorize=True).to_numpy()
        digest.update(hashed.tobytes())
    return digest.hexdigest()


def write_json(path: str | Path, payload: Any) -> None:
    """Write deterministic UTF-8 JSON through an atomic replacement."""

    from factorgpt.utils import json_default, sanitize_json

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            sanitize_json(payload),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
            default=json_default,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


__all__ = [
    "dataframe_fingerprint",
    "load_announcements",
    "load_bars",
    "load_membership",
    "read_table",
    "write_json",
]
