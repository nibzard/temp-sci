#!/usr/bin/env python3
"""Generate summary charts for 2017-2019 Leeds accident severity patterns."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA_FILE = Path("data/processed/accidents_2017_2019_clean.csv")
MAPPING_FILE = Path("data/metadata/guidance_mappings.json")
OUT_DIR = Path("outputs/figures")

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


def compute_severe_share(
    df: pd.DataFrame,
    dimension: str,
    *,
    order: list[object] | None = None,
    min_total: int = 0,
    drop_unknown: bool = False,
) -> pd.DataFrame:
    subset = df.dropna(subset=[dimension]).copy()
    grouped = (
        subset.groupby(dimension)["severe_flag"]
        .agg(total="size", severe_count="sum")
        .reset_index()
    )
    grouped["severe_share"] = grouped["severe_count"] / grouped["total"]

    if drop_unknown:
        grouped = grouped[grouped[dimension] != UNKNOWN_LABEL]
    if min_total:
        grouped = grouped[grouped["total"] >= min_total]
    if order is not None:
        grouped[dimension] = grouped[dimension].astype(
            pd.CategoricalDtype(order, ordered=True)
        )
        grouped = grouped.sort_values(dimension)
    return grouped.reset_index(drop=True)


def save_chart(fig: plt.Figure, filename: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_hour(df: pd.DataFrame) -> None:
    hourly = compute_severe_share(df, "hour", order=list(range(24)))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(
        hourly["hour"],
        hourly["severe_share"] * 100,
        marker="o",
        linewidth=2,
        color="#1f77b4",
    )
    ax.set_title("Severe share by hour (Fatal + Serious)")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Severe share (%)")
    ax.set_xticks(list(range(0, 24, 2)))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    save_chart(fig, "severity_share_by_hour.png")


def plot_day(df: pd.DataFrame) -> None:
    daily = compute_severe_share(df, "day_of_week", order=DAY_ORDER)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(daily["day_of_week"], daily["severe_share"] * 100, color="#4575b4")
    ax.set_title("Severe share by day of week")
    ax.set_ylabel("Severe share (%)")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    save_chart(fig, "severity_share_by_day.png")


def plot_lighting(df: pd.DataFrame) -> None:
    lighting = compute_severe_share(
        df,
        "lighting",
        min_total=100,
        drop_unknown=True,
    ).sort_values("severe_share")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(lighting["lighting"], lighting["severe_share"] * 100, color="#74add1")
    ax.set_title("Severe share by lighting (n>=100)")
    ax.set_xlabel("Severe share (%)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    save_chart(fig, "severity_share_by_lighting.png")


def plot_weather(df: pd.DataFrame) -> None:
    weather = compute_severe_share(
        df,
        "weather",
        min_total=100,
        drop_unknown=True,
    ).sort_values("severe_share")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(weather["weather"], weather["severe_share"] * 100, color="#f46d43")
    ax.set_title("Severe share by weather (n>=100)")
    ax.set_xlabel("Severe share (%)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    save_chart(fig, "severity_share_by_weather.png")


def plot_age_band(df: pd.DataFrame) -> None:
    age = compute_severe_share(
        df,
        "age_band",
        order=AGE_LABELS,
        min_total=100,
        drop_unknown=True,
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(age["age_band"], age["severe_share"] * 100, color="#66c2a5")
    ax.set_title("Severe share by age band (n>=100)")
    ax.set_ylabel("Severe share (%)")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    save_chart(fig, "severity_share_by_age_band.png")


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Missing cleaned dataset: {DATA_FILE}")
    if not MAPPING_FILE.exists():
        raise FileNotFoundError(f"Missing guidance mappings: {MAPPING_FILE}")

    plt.style.use("seaborn-v0_8")

    df = pd.read_csv(DATA_FILE)
    mappings = load_mappings()

    df["severity_label"] = map_codes(
        df["casualty_severity"], mappings["casualty_severity"], unknown_label="Unknown"
    )
    df["severe_flag"] = df["severity_label"].isin(["Fatal", "Serious"]).astype(int)

    df["lighting"] = map_codes(
        df["lighting_conditions"], mappings["lighting_conditions"]
    )
    df["weather"] = map_codes(
        df["weather_conditions"], mappings["weather_conditions"]
    )

    date_parsed = pd.to_datetime(df["date"], errors="coerce")
    df["day_of_week"] = date_parsed.dt.day_name()
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce").astype("Int64")

    ages = pd.to_numeric(df["age_of_casualty"], errors="coerce")
    age_band = pd.cut(
        ages,
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=True,
        right=True,
    )
    df["age_band"] = age_band.astype("object").fillna(UNKNOWN_LABEL)

    plot_hour(df)
    plot_day(df)
    plot_lighting(df)
    plot_weather(df)
    plot_age_band(df)

    print(f"Wrote charts to {OUT_DIR}")


if __name__ == "__main__":
    main()
