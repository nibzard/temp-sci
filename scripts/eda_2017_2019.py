#!/usr/bin/env python3
"""Run exploratory analysis summaries for 2017-2019 Leeds accident data."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATA_FILE = Path("data/processed/accidents_2017_2019_clean.csv")
MAPPING_FILE = Path("data/metadata/guidance_mappings.json")
OUT_DIR = Path("data/metadata")
DIST_FILE = OUT_DIR / "eda_2017_2019_distributions.csv"
SEVERE_FILE = OUT_DIR / "eda_2017_2019_severe_share.csv"
SUMMARY_FILE = OUT_DIR / "eda_2017_2019.md"

SEVERITY_ORDER = ["Fatal", "Serious", "Slight"]
DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
MONTH_ORDER = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
AGE_BINS = [0, 15, 24, 34, 44, 54, 64, 74, 200]
AGE_LABELS = [
    "0-15",
    "16-24",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65-74",
    "75+",
]
UNKNOWN_LABEL = "Unknown / not stated"


def load_mappings() -> dict[str, dict[str, str]]:
    raw = json.loads(MAPPING_FILE.read_text(encoding="utf-8"))
    fields = raw["guidance_fields"]
    return {
        "road_surface_description": fields["Road Surface"]["codes"],
        "lighting_conditions": fields["Lighting Conditions"]["codes"],
        "weather_conditions": fields["Weather Conditions"]["codes"],
        "sex_of_casualty": fields["Sex of Casualty"]["codes"],
        "casualty_severity": fields["Casualty Severity"]["codes"],
        "vehicle_type": fields["Type of Vehicle"]["codes"],
    }


def map_codes(
    series: pd.Series,
    codes: dict[str, str],
    *,
    unknown_label: str | None = UNKNOWN_LABEL,
    drop_zero: bool = False,
) -> pd.Series:
    def convert(value: object) -> str | None:
        if pd.isna(value):
            return unknown_label
        try:
            code_int = int(value)
        except (TypeError, ValueError):
            return unknown_label
        if code_int == 0:
            if drop_zero:
                return None
            return unknown_label
        return codes.get(str(code_int), f"Unknown ({code_int})")

    return series.map(convert)


def unique_list(values: list[object]) -> list[object]:
    seen = set()
    unique = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def extend_order(order: list[object] | None, categories: pd.Series) -> list[object] | None:
    if order is None:
        return None
    ordered = unique_list(list(order))
    for value in categories.dropna().unique():
        if value not in ordered:
            ordered.append(value)
    return ordered


def build_distribution(
    df: pd.DataFrame,
    dimension: str,
    *,
    order: list[object] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    subset = df.dropna(subset=[dimension]).copy()
    grouped = (
        subset.groupby([dimension, "severity_label"])
        .size()
        .reset_index(name="count")
    )
    grouped["total"] = grouped.groupby(dimension)["count"].transform("sum")
    grouped["share"] = (grouped["count"] / grouped["total"]).round(4)
    grouped["dimension"] = dimension
    grouped = grouped.rename(
        columns={dimension: "category", "severity_label": "severity"}
    )

    ordered = extend_order(order, grouped["category"])
    if ordered is not None:
        cat_type = pd.CategoricalDtype(ordered, ordered=True)
        grouped["category"] = grouped["category"].astype(cat_type)

    grouped["severity"] = grouped["severity"].astype(
        pd.CategoricalDtype(SEVERITY_ORDER, ordered=True)
    )
    grouped = grouped.sort_values(["category", "severity"]).reset_index(drop=True)

    severe = (
        subset.groupby(dimension)["severe_flag"]
        .agg(total="size", severe_count="sum")
        .reset_index()
    )
    severe["severe_share"] = (severe["severe_count"] / severe["total"]).round(4)
    severe["dimension"] = dimension
    severe = severe.rename(columns={dimension: "category"})
    if ordered is not None:
        severe["category"] = severe["category"].astype(cat_type)
        severe = severe.sort_values("category")
    else:
        severe = severe.sort_values("category")
    severe = severe.reset_index(drop=True)

    return grouped, severe


def format_top_rows(rows: pd.DataFrame, *, dimension: str) -> list[str]:
    entries = []
    for _, row in rows.iterrows():
        category = row["category"]
        if dimension == "hour":
            try:
                category = f"{int(category):02d}:00"
            except (TypeError, ValueError):
                pass
        entries.append(
            f"{category} ({row['severe_share'] * 100:.1f}%, n={int(row['total'])})"
        )
    return entries


def top_severe(
    severe_df: pd.DataFrame,
    *,
    dimension: str,
    min_total: int,
    top_n: int,
) -> list[str]:
    subset = severe_df[severe_df["dimension"] == dimension].copy()
    subset = subset[subset["total"] >= min_total]
    subset = subset.sort_values(
        ["severe_share", "total"], ascending=[False, False]
    )
    return format_top_rows(subset.head(top_n), dimension=dimension)


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Missing cleaned dataset: {DATA_FILE}")
    if not MAPPING_FILE.exists():
        raise FileNotFoundError(f"Missing guidance mappings: {MAPPING_FILE}")

    df = pd.read_csv(DATA_FILE)
    mappings = load_mappings()

    df["severity_label"] = map_codes(
        df["casualty_severity"], mappings["casualty_severity"], unknown_label="Unknown"
    )
    df["severe_flag"] = df["severity_label"].isin(["Fatal", "Serious"])

    df["road_surface"] = map_codes(
        df["road_surface_description"], mappings["road_surface_description"]
    )
    df["lighting"] = map_codes(
        df["lighting_conditions"], mappings["lighting_conditions"]
    )
    df["weather"] = map_codes(
        df["weather_conditions"], mappings["weather_conditions"]
    )
    df["sex"] = map_codes(df["sex_of_casualty"], mappings["sex_of_casualty"])

    date_parsed = pd.to_datetime(df["date"], errors="coerce")
    df["day_of_week"] = date_parsed.dt.day_name()
    df["month"] = date_parsed.dt.month_name()
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce")

    ages = pd.to_numeric(df["age_of_casualty"], errors="coerce")
    age_band = pd.cut(
        ages,
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=True,
        right=True,
    )
    df["age_band"] = age_band.astype("object").fillna("Unknown")

    vehicle_cols = [f"type_of_vehicle_{i}" for i in range(1, 11)]
    vehicle_long = df[["severity_label", "severe_flag", *vehicle_cols]].melt(
        id_vars=["severity_label", "severe_flag"],
        value_vars=vehicle_cols,
        var_name="vehicle_slot",
        value_name="vehicle_code",
    )
    vehicle_long = vehicle_long.dropna(subset=["vehicle_code"])
    vehicle_long = vehicle_long[vehicle_long["vehicle_code"] != 0]
    vehicle_long["vehicle_type"] = map_codes(
        vehicle_long["vehicle_code"], mappings["vehicle_type"], drop_zero=True
    )
    vehicle_long = vehicle_long.dropna(subset=["vehicle_type"])

    distributions = []
    severe_shares = []

    def add_dimension(frame: pd.DataFrame, dimension: str, order: list[object] | None):
        dist, severe = build_distribution(frame, dimension, order=order)
        distributions.append(dist)
        severe_shares.append(severe)

    add_dimension(df, "hour", order=list(range(24)))
    add_dimension(df, "day_of_week", order=DAY_ORDER)
    add_dimension(df, "month", order=MONTH_ORDER)

    road_surface_order = list(mappings["road_surface_description"].values()) + [
        UNKNOWN_LABEL
    ]
    lighting_order = list(mappings["lighting_conditions"].values()) + [UNKNOWN_LABEL]
    weather_order = list(mappings["weather_conditions"].values()) + [UNKNOWN_LABEL]
    sex_order = list(mappings["sex_of_casualty"].values()) + [UNKNOWN_LABEL]

    add_dimension(df, "lighting", order=lighting_order)
    add_dimension(df, "weather", order=weather_order)
    add_dimension(df, "road_surface", order=road_surface_order)
    add_dimension(df, "age_band", order=AGE_LABELS + ["Unknown"])
    add_dimension(df, "sex", order=sex_order)

    vehicle_order = list(mappings["vehicle_type"].values())
    add_dimension(vehicle_long, "vehicle_type", order=vehicle_order)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dist_all = pd.concat(distributions, ignore_index=True)
    severe_all = pd.concat(severe_shares, ignore_index=True)
    dist_all.to_csv(DIST_FILE, index=False)
    severe_all.to_csv(SEVERE_FILE, index=False)

    overall = df["severity_label"].value_counts().reindex(SEVERITY_ORDER)
    overall_total = int(overall.sum())
    fatal = int(overall.get("Fatal", 0))
    serious = int(overall.get("Serious", 0))
    slight = int(overall.get("Slight", 0))
    severe_total = fatal + serious
    severe_share = severe_total / overall_total if overall_total else 0

    lines = [
        "# Exploratory analysis summary (2017-2019)",
        "",
        f"Total casualties: {overall_total}",
        (
            "Overall severity: "
            f"Fatal {fatal} ({fatal / overall_total * 100:.1f}%), "
            f"Serious {serious} ({serious / overall_total * 100:.1f}%), "
            f"Slight {slight} ({slight / overall_total * 100:.1f}%)."
        ),
        f"Severe share (Fatal+Serious): {severe_total} ({severe_share * 100:.1f}%).",
        "",
        "## Time patterns (severe share, min counts)",
        "- Hour (n>=50): "
        + ", ".join(top_severe(severe_all, dimension="hour", min_total=50, top_n=3)),
        "- Day of week (n>=200): "
        + ", ".join(
            top_severe(severe_all, dimension="day_of_week", min_total=200, top_n=3)
        ),
        "- Month (n>=200): "
        + ", ".join(top_severe(severe_all, dimension="month", min_total=200, top_n=3)),
        "",
        "## Conditions (severe share, min counts)",
        "- Lighting (n>=100): "
        + ", ".join(
            top_severe(severe_all, dimension="lighting", min_total=100, top_n=3)
        ),
        "- Weather (n>=100): "
        + ", ".join(
            top_severe(severe_all, dimension="weather", min_total=100, top_n=3)
        ),
        "- Road surface (n>=100): "
        + ", ".join(
            top_severe(severe_all, dimension="road_surface", min_total=100, top_n=3)
        ),
        "",
        "## Demographics (severe share, min counts)",
        "- Age band (n>=100): "
        + ", ".join(
            top_severe(severe_all, dimension="age_band", min_total=100, top_n=3)
        ),
        "- Sex (n>=100): "
        + ", ".join(
            top_severe(severe_all, dimension="sex", min_total=100, top_n=2)
        ),
        "",
        "## Vehicle mix (severe share, min counts)",
        "- Vehicle type (n>=200): "
        + ", ".join(
            top_severe(
                severe_all, dimension="vehicle_type", min_total=200, top_n=5
            )
        ),
        "",
        "## Outputs",
        f"- Distributions: {DIST_FILE}",
        f"- Severe-share table: {SEVERE_FILE}",
    ]

    SUMMARY_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {DIST_FILE}")
    print(f"Wrote {SEVERE_FILE}")
    print(f"Wrote {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
