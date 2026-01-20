#!/usr/bin/env python3
"""Aggregate casualty-level Leeds accident data to accident-level records."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

IN_FILE = Path("data/processed/accidents_2017_2019_clean.csv")
OUT_FILE = Path("data/processed/accidents_2017_2019_accident_level.csv")

SEVERITY_LABELS = {
    1: "Fatal",
    2: "Serious",
    3: "Slight",
}

BASE_COLUMNS = [
    "date",
    "time",
    "hour",
    "minute",
    "year",
    "number_of_vehicles",
    "road_class",
    "road_surface_description",
    "lighting_conditions",
    "weather_conditions",
    "type_of_vehicle_1",
    "type_of_vehicle_2",
    "type_of_vehicle_3",
    "type_of_vehicle_4",
    "type_of_vehicle_5",
    "type_of_vehicle_6",
    "type_of_vehicle_7",
    "type_of_vehicle_8",
    "type_of_vehicle_9",
    "type_of_vehicle_10",
]


def main() -> None:
    if not IN_FILE.exists():
        raise FileNotFoundError(f"Missing cleaned data: {IN_FILE}")

    df = pd.read_csv(IN_FILE)
    required = {"reference_number", "casualty_severity"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    severity = pd.to_numeric(df["casualty_severity"], errors="coerce")
    df = df.assign(severity_num=severity)
    df["is_fatal"] = df["severity_num"].eq(1).astype(int)
    df["is_serious"] = df["severity_num"].eq(2).astype(int)
    df["is_slight"] = df["severity_num"].eq(3).astype(int)
    df["is_severe"] = df["severity_num"].isin([1, 2]).astype(int)

    base_cols = [col for col in BASE_COLUMNS if col in df.columns]
    grouped = df.groupby("reference_number", dropna=False)

    agg_spec = {col: "first" for col in base_cols}
    accidents = grouped.agg(agg_spec)
    accidents["casualties_total"] = grouped.size()
    accidents["casualties_fatal"] = grouped["is_fatal"].sum().astype(int)
    accidents["casualties_serious"] = grouped["is_serious"].sum().astype(int)
    accidents["casualties_slight"] = grouped["is_slight"].sum().astype(int)
    accidents["casualties_severe"] = grouped["is_severe"].sum().astype(int)
    accidents["accident_severity"] = grouped["severity_num"].min().astype("Int64")
    accidents["accident_severity_label"] = accidents["accident_severity"].map(
        SEVERITY_LABELS
    )

    accidents = accidents.reset_index()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    accidents.to_csv(OUT_FILE, index=False)

    print("Wrote", OUT_FILE)
    print("Accidents:", len(accidents))
    print("Accident severity counts:")
    print(accidents["accident_severity_label"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
