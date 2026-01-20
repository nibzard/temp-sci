#!/usr/bin/env python3
"""Clean and merge Leeds road traffic accident data for 2017-2019."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_FILE = OUT_DIR / "accidents_2017_2019_clean.csv"
QA_DIR = Path("data/metadata")
QA_FILE = QA_DIR / "qa_2017_2019.md"

RAW_FILES = {
    2017: RAW_DIR / "traffic_accidents_2017_leeds.csv",
    2018: RAW_DIR / "traffic_accidents_2018_leeds.csv",
    2019: RAW_DIR / "traffic_accidents_2019_leeds.csv",
}

KEY_COLUMNS = [
    "reference_number",
    "date",
    "time",
    "hour",
    "minute",
    "casualty_severity",
    "casualty_class",
    "sex_of_casualty",
    "age_of_casualty",
    "weather_conditions",
    "lighting_conditions",
    "road_surface_description",
]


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


def write_quality_report(
    path: Path,
    *,
    raw_rows: int,
    dropped_missing_ref: int,
    max_non_null_missing_ref: int,
    df: pd.DataFrame,
) -> None:
    key_columns = [col for col in KEY_COLUMNS if col in df.columns]
    missing_counts = df[key_columns].isna().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)

    duplicate_rows = int(df["reference_number"].duplicated(keep=False).sum())
    unique_refs = int(df["reference_number"].nunique(dropna=False))

    ages = pd.to_numeric(df.get("age_of_casualty"), errors="coerce")
    age_missing = int(ages.isna().sum())
    age_min = int(ages.min()) if pd.notna(ages.min()) else None
    age_max = int(ages.max()) if pd.notna(ages.max()) else None

    hours = df.get("hour")
    minutes = df.get("minute")
    invalid_hour = 0
    invalid_minute = 0
    if hours is not None:
        invalid_hour = int(((hours < 0) | (hours > 23)).fillna(False).sum())
    if minutes is not None:
        invalid_minute = int(((minutes < 0) | (minutes > 59)).fillna(False).sum())

    lines = [
        "# Data quality summary (2017-2019)",
        "",
        f"- Raw rows combined: {raw_rows}",
        f"- Dropped rows missing reference_number: {dropped_missing_ref}",
        f"- Max non-null fields in dropped rows: {max_non_null_missing_ref}",
        f"- Final rows: {len(df)}",
        "",
        "## Missingness after cleaning",
    ]
    for col in key_columns:
        lines.append(f"- {col}: {missing_counts[col]} ({missing_pct[col]}%)")

    lines.extend(
        [
            "",
            "## Duplicates and ranges",
            f"- Duplicate reference_number rows: {duplicate_rows}",
            f"- Unique reference_number values: {unique_refs}",
            f"- Age missing/invalid: {age_missing}",
            f"- Age range: {age_min} to {age_max}",
            f"- Invalid hour values: {invalid_hour}",
            f"- Invalid minute values: {invalid_minute}",
            "",
            "## Cleaning decisions",
            "- Dropped rows missing reference_number (rows were otherwise empty).",
            "- Retained duplicate reference_number rows because data is casualty-level.",
        ]
    )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    frames = []
    for year, path in RAW_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file: {path}")
        frames.append(load_year(year, path))

    combined = pd.concat(frames, ignore_index=True)

    raw_rows = len(combined)
    missing_ref = combined["reference_number"].isna()
    dropped_missing_ref = int(missing_ref.sum())
    max_non_null_missing_ref = (
        int(combined.loc[missing_ref].notna().sum(axis=1).max())
        if dropped_missing_ref
        else 0
    )
    combined = combined.loc[~missing_ref].copy()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT_FILE, index=False)
    write_quality_report(
        QA_FILE,
        raw_rows=raw_rows,
        dropped_missing_ref=dropped_missing_ref,
        max_non_null_missing_ref=max_non_null_missing_ref,
        df=combined,
    )

    counts = combined["year"].value_counts(dropna=False).sort_index()
    print("Wrote", OUT_FILE)
    print("Wrote", QA_FILE)
    print("Rows by year:")
    print(counts.to_string())


if __name__ == "__main__":
    main()
