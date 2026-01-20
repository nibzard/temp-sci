#!/usr/bin/env python3
"""Clean and merge Leeds road traffic accident data for 2017-2019."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_FILE = OUT_DIR / "accidents_2017_2019_clean.csv"

RAW_FILES = {
    2017: RAW_DIR / "traffic_accidents_2017_leeds.csv",
    2018: RAW_DIR / "traffic_accidents_2018_leeds.csv",
    2019: RAW_DIR / "traffic_accidents_2019_leeds.csv",
}


def normalize_column_name(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z]+", "_", name.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def parse_time_value(value: object) -> tuple[str | None, int | None, int | None]:
    if pd.isna(value):
        return None, None, None

    if isinstance(value, int):
        raw = f"{value}"
    elif isinstance(value, float) and value.is_integer():
        raw = f"{int(value)}"
    else:
        raw = str(value).strip()

    if not raw:
        return None, None, None

    if raw.endswith(".0"):
        raw = raw[:-2]

    if not raw.isdigit():
        return None, None, None

    raw = raw.zfill(4)
    hour = int(raw[:2])
    minute = int(raw[2:])

    if hour > 23 or minute > 59:
        return None, None, None

    return f"{hour:02d}:{minute:02d}", hour, minute


def load_year(year: int, path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"Reference Number": "string"})
    df.columns = [normalize_column_name(col) for col in df.columns]

    if "date" not in df.columns or "time" not in df.columns:
        raise ValueError(f"Missing date/time columns in {path}")

    date_parsed = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df["date"] = date_parsed.dt.strftime("%Y-%m-%d")

    parsed_time = df["time"].map(parse_time_value)
    df["time"] = parsed_time.map(lambda parts: parts[0])
    df["hour"] = parsed_time.map(lambda parts: parts[1]).astype("Int64")
    df["minute"] = parsed_time.map(lambda parts: parts[2]).astype("Int64")

    df["year"] = date_parsed.dt.year.astype("Int64")
    df["year"] = df["year"].fillna(year).astype("Int64")

    return df


def main() -> None:
    frames = []
    for year, path in RAW_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file: {path}")
        frames.append(load_year(year, path))

    combined = pd.concat(frames, ignore_index=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT_FILE, index=False)

    counts = combined["year"].value_counts(dropna=False).sort_index()
    print("Wrote", OUT_FILE)
    print("Rows by year:")
    print(counts.to_string())


if __name__ == "__main__":
    main()
