#!/usr/bin/env python3
"""Prepare a modeling dataset and train/test split for 2017-2019 Leeds data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path("data/processed/accidents_2017_2019_clean.csv")
MAPPING_FILE = Path("data/metadata/guidance_mappings.json")
OUT_DIR = Path("data/processed")
META_DIR = Path("data/metadata")

OUT_FILE = OUT_DIR / "modeling_dataset.csv"
TRAIN_FILE = OUT_DIR / "modeling_train.csv"
TEST_FILE = OUT_DIR / "modeling_test.csv"
SUMMARY_FILE = META_DIR / "modeling_dataset.md"

UNKNOWN_LABEL = "Unknown"
SEVERE_LABELS = {"Fatal", "Serious"}
SEED = 42
TEST_SIZE = 0.2


def normalize_column_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in name.strip().lower())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_")


def load_mappings() -> dict[str, dict[str, str]]:
    raw = json.loads(MAPPING_FILE.read_text(encoding="utf-8"))
    fields = raw["guidance_fields"]
    return {
        "road_class": fields["1st Road Class"]["codes"],
        "road_surface": fields["Road Surface"]["codes"],
        "lighting": fields["Lighting Conditions"]["codes"],
        "weather": fields["Weather Conditions"]["codes"],
        "casualty_class": fields["Casualty Class"]["codes"],
        "sex": fields["Sex of Casualty"]["codes"],
        "severity": fields["Casualty Severity"]["codes"],
        "vehicle_type": fields["Type of Vehicle"]["codes"],
    }


def map_code(
    value: object,
    codes: dict[str, str],
    *,
    unknown_label: str | None = UNKNOWN_LABEL,
    drop_zero: bool = False,
) -> str | None:
    if pd.isna(value):
        return unknown_label
    try:
        code_int = int(value)
    except (TypeError, ValueError):
        return unknown_label
    if code_int == 0:
        return None if drop_zero else unknown_label
    return codes.get(str(code_int), unknown_label)


def map_series(series: pd.Series, codes: dict[str, str]) -> pd.Series:
    return series.map(lambda value: map_code(value, codes, unknown_label=UNKNOWN_LABEL))


def map_vehicle_code(value: object, codes: dict[str, str]) -> str | None:
    if pd.isna(value):
        return None
    try:
        code_int = int(value)
    except (TypeError, ValueError):
        return UNKNOWN_LABEL
    if code_int == 0:
        return None
    return codes.get(str(code_int), UNKNOWN_LABEL)


def build_vehicle_counts(
    df: pd.DataFrame, codes: dict[str, str]
) -> pd.DataFrame:
    vehicle_cols = [f"type_of_vehicle_{i}" for i in range(1, 11)]
    vehicle_cols = [col for col in vehicle_cols if col in df.columns]
    if not vehicle_cols:
        return pd.DataFrame(index=df.index)

    def map_vehicle(series: pd.Series) -> pd.Series:
        return series.map(lambda value: map_vehicle_code(value, codes))

    label_frame = df[vehicle_cols].apply(map_vehicle)
    stacked = label_frame.stack(future_stack=True).dropna()
    if stacked.empty:
        return pd.DataFrame(index=df.index)

    dummies = pd.get_dummies(stacked)
    counts = dummies.groupby(level=0).sum()
    counts = counts.reindex(df.index, fill_value=0)
    counts = counts.rename(columns=lambda col: f"vehicle_type__{col}")
    return counts


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    new_cols = [normalize_column_name(col) for col in df.columns]
    if len(set(new_cols)) != len(new_cols):
        raise ValueError("Column name collision after normalization.")
    df = df.copy()
    df.columns = new_cols
    return df


def stratified_split(
    df: pd.DataFrame,
    *,
    target_col: str,
    test_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for label in sorted(df[target_col].unique()):
        indices = df.index[df[target_col] == label].to_numpy()
        rng.shuffle(indices)
        split_point = int(round(len(indices) * (1 - test_size)))
        split_point = min(max(split_point, 1), max(len(indices) - 1, 1))
        train_idx.extend(indices[:split_point])
        test_idx.extend(indices[split_point:])

    train_df = df.loc[train_idx].sample(frac=1, random_state=seed).reset_index(
        drop=True
    )
    test_df = df.loc[test_idx].sample(frac=1, random_state=seed).reset_index(drop=True)
    return train_df, test_df


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Missing cleaned dataset: {DATA_FILE}")
    if not MAPPING_FILE.exists():
        raise FileNotFoundError(f"Missing guidance mappings: {MAPPING_FILE}")

    df = pd.read_csv(DATA_FILE)
    mappings = load_mappings()

    df["severity_label"] = map_series(df["casualty_severity"], mappings["severity"])
    unknown_severity = df["severity_label"] == UNKNOWN_LABEL
    dropped_unknown = int(unknown_severity.sum())
    df = df.loc[~unknown_severity].copy()
    df["target_severe"] = df["severity_label"].isin(SEVERE_LABELS).astype(int)

    date_parsed = pd.to_datetime(df["date"], errors="coerce")
    day_of_week = date_parsed.dt.day_name()
    month = date_parsed.dt.month_name()

    categorical = pd.DataFrame(
        {
            "road_class": map_series(df["road_class"], mappings["road_class"]),
            "road_surface_description": map_series(
                df["road_surface_description"], mappings["road_surface"]
            ),
            "lighting_conditions": map_series(
                df["lighting_conditions"], mappings["lighting"]
            ),
            "weather_conditions": map_series(
                df["weather_conditions"], mappings["weather"]
            ),
            "casualty_class": map_series(
                df["casualty_class"], mappings["casualty_class"]
            ),
            "sex_of_casualty": map_series(df["sex_of_casualty"], mappings["sex"]),
            "day_of_week": day_of_week,
            "month": month,
        }
    ).fillna(UNKNOWN_LABEL)

    categorical_dummies = pd.get_dummies(
        categorical,
        prefix=categorical.columns,
        prefix_sep="__",
    )

    numeric = pd.DataFrame(
        {
            "number_of_vehicles": df["number_of_vehicles"],
            "casualty_number": df["casualty_number"],
            "age_of_casualty": df["age_of_casualty"],
            "hour": df["hour"],
            "year": df["year"],
        }
    ).apply(pd.to_numeric, errors="coerce")

    missing_numeric = numeric.isna().sum().to_dict()
    numeric_medians = numeric.median()
    numeric = numeric.fillna(numeric_medians)

    vehicle_counts = build_vehicle_counts(df, mappings["vehicle_type"])

    features = pd.concat([numeric, categorical_dummies, vehicle_counts], axis=1)
    features = normalize_columns(features)

    features["target_severe"] = df["target_severe"].values

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUT_FILE, index=False)

    train_df, test_df = stratified_split(
        features,
        target_col="target_severe",
        test_size=TEST_SIZE,
        seed=SEED,
    )
    train_df.to_csv(TRAIN_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)

    total = len(features)
    severe_total = int(features["target_severe"].sum())
    severe_share = severe_total / total if total else 0

    train_severe = int(train_df["target_severe"].sum())
    test_severe = int(test_df["target_severe"].sum())
    train_share = train_severe / len(train_df) if len(train_df) else 0
    test_share = test_severe / len(test_df) if len(test_df) else 0

    lines = [
        "# Modeling dataset summary (2017-2019)",
        "",
        f"- Source: {DATA_FILE}",
        f"- Rows after dropping unknown severity: {total}",
        (
            "- Target: target_severe "
            "(1 = Fatal or Serious, 0 = Slight)"
        ),
        f"- Severe share: {severe_total} ({severe_share * 100:.1f}%)",
        f"- Dropped rows with unknown severity: {dropped_unknown}",
        (
            f"- Train/test split: {int((1 - TEST_SIZE) * 100)}%/"
            f"{int(TEST_SIZE * 100)}% stratified (seed={SEED})"
        ),
        (
            f"- Train rows: {len(train_df)} "
            f"(severe {train_severe}, {train_share * 100:.1f}%)"
        ),
        (
            f"- Test rows: {len(test_df)} "
            f"(severe {test_severe}, {test_share * 100:.1f}%)"
        ),
        "",
        "## Feature notes",
        "- Numeric: number_of_vehicles, casualty_number, age_of_casualty, hour, year",
        (
            "- Categorical (one-hot): road_class, road_surface_description, "
            "lighting_conditions, weather_conditions, casualty_class, "
            "sex_of_casualty, day_of_week, month"
        ),
        "- Vehicle features: counts per vehicle_type across slots 1-10",
        "",
        "## Missing numeric values filled (median)",
    ]

    for col, count in missing_numeric.items():
        median_value = numeric_medians.get(col)
        lines.append(f"- {col}: {int(count)} (median {median_value})")

    lines.extend(
        [
            "",
            "## Outputs",
            f"- Full dataset: {OUT_FILE}",
            f"- Train split: {TRAIN_FILE}",
            f"- Test split: {TEST_FILE}",
        ]
    )

    SUMMARY_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {OUT_FILE}")
    print(f"Wrote {TRAIN_FILE}")
    print(f"Wrote {TEST_FILE}")
    print(f"Wrote {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
