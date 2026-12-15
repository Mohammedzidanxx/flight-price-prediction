"""
Precompute the aggregates the app's Insights tab draws.

The dataset is 24 MB. Reading it on every Streamlit rerun would be slow on Community Cloud,
so the charts are drawn from models/insights.json, a small file written once by this script.

Usage:  python build_insights.py
"""

import json
import pathlib

import numpy as np
import pandas as pd

DATA_PATH = pathlib.Path("airlines_flights_data.csv")
OUT_PATH = pathlib.Path("models/insights.json")

PRICE_BINS = 40
LOG_BINS = 40
DURATION_STEP = 3.0
DURATION_CAP = 24.0


def histogram(values: pd.Series, bins: int) -> list[dict]:
    counts, edges = np.histogram(values, bins=bins)
    return [
        {"x0": round(float(edges[i]), 4), "x1": round(float(edges[i + 1]), 4), "count": int(counts[i])}
        for i in range(len(counts))
    ]


def main() -> None:
    OUT_PATH.parent.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    rows_raw = len(df)
    df = df.drop(columns=["index", "flight"]).dropna(subset=["price"])
    df = df.drop_duplicates().reset_index(drop=True)

    price = df["price"]

    # Cabin class
    class_stats = (
        df.groupby("class")["price"]
        .agg(count="size", mean="mean", median="median")
        .reset_index()
        .sort_values("mean", ascending=False)
    )

    # Airline
    airline_stats = (
        df.groupby("airline")["price"]
        .agg(count="size", mean="mean", median="median")
        .reset_index()
        .sort_values("mean", ascending=False)
    )

    # Days before departure
    days_stats = (
        df.groupby("days_left")["price"]
        .agg(count="size", mean="mean")
        .reset_index()
        .sort_values("days_left")
    )

    # Duration bands
    banded = df.copy()
    banded["band_lo"] = (banded["duration"] // DURATION_STEP) * DURATION_STEP
    banded["band_lo"] = banded["band_lo"].clip(upper=DURATION_CAP)
    duration_stats = (
        banded.groupby("band_lo")["price"]
        .agg(count="size", mean="mean", median="median")
        .reset_index()
        .sort_values("band_lo")
    )
    duration_rows = []
    for _, row in duration_stats.iterrows():
        lo = float(row["band_lo"])
        hi = lo + DURATION_STEP
        label = f"{lo:.0f}-{hi:.0f}" if lo < DURATION_CAP else f"{DURATION_CAP:.0f}+"
        duration_rows.append(
            {"band": label, "lo": lo, "count": int(row["count"]), "mean": round(float(row["mean"]), 2)}
        )

    # Cabin mix, so the airline and stops averages can be read against it
    business_share = (
        df.assign(is_business=(df["class"] == "Business").astype(int))
        .groupby("airline")["is_business"]
        .mean()
        .to_dict()
    )
    business_share_stops = (
        df.assign(is_business=(df["class"] == "Business").astype(int))
        .groupby("stops")["is_business"]
        .mean()
        .to_dict()
    )

    # Stops
    stops_stats = (
        df.groupby("stops")["price"]
        .agg(count="size", mean="mean", median="median")
        .reset_index()
        .sort_values("mean", ascending=False)
    )

    corr_columns = ["duration", "days_left", "price"]
    corr = df[corr_columns].corr()

    insights = {
        "source": DATA_PATH.name,
        "rows_raw": rows_raw,
        "rows_used": int(len(df)),
        "duplicates_removed": rows_raw - int(len(df)),
        "price": {
            "bins": histogram(price, PRICE_BINS),
            "log_bins": histogram(np.log1p(price), LOG_BINS),
            "mean": round(float(price.mean()), 2),
            "median": round(float(price.median()), 2),
            "skew": round(float(price.skew()), 3),
            "log_skew": round(float(np.log1p(price).skew()), 3),
            "p10": round(float(price.quantile(0.10)), 2),
            "p90": round(float(price.quantile(0.90)), 2),
            "share_under_10000": round(float((price < 10000).mean()), 4),
            "min": int(price.min()),
            "max": int(price.max()),
        },
        "class": [
            {
                "class": row["class"],
                "count": int(row["count"]),
                "mean": round(float(row["mean"]), 2),
                "median": round(float(row["median"]), 2),
            }
            for _, row in class_stats.iterrows()
        ],
        "airline": [
            {
                "airline": row["airline"],
                "count": int(row["count"]),
                "mean": round(float(row["mean"]), 2),
                "median": round(float(row["median"]), 2),
                "business_share": round(float(business_share[row["airline"]]), 4),
            }
            for _, row in airline_stats.iterrows()
        ],
        "days_left": [
            {"days": int(row["days_left"]), "count": int(row["count"]), "mean": round(float(row["mean"]), 2)}
            for _, row in days_stats.iterrows()
        ],
        "duration_bands": duration_rows,
        "stops": [
            {
                "stops": row["stops"],
                "count": int(row["count"]),
                "mean": round(float(row["mean"]), 2),
                "median": round(float(row["median"]), 2),
                "business_share": round(float(business_share_stops[row["stops"]]), 4),
            }
            for _, row in stops_stats.iterrows()
        ],
        "correlation": {
            "labels": corr_columns,
            "matrix": [[round(float(v), 4) for v in row] for row in corr.to_numpy()],
        },
    }

    OUT_PATH.write_text(json.dumps(insights, indent=1) + "\n")

    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"wrote {OUT_PATH} ({size_kb:.1f} KB) from {rows_raw:,} rows, {len(df):,} used")

    print("\n--- numbers for the written takeaways ---")
    print(f"price mean {insights['price']['mean']:,.0f} | median {insights['price']['median']:,.0f} | skew {insights['price']['skew']}")
    print(f"share under 10k {insights['price']['share_under_10000']:.1%} | p10 {insights['price']['p10']:,.0f} | p90 {insights['price']['p90']:,.0f}")
    for row in insights["class"]:
        print(f"class {row['class']:9s} n={row['count']:6d} mean={row['mean']:9,.0f} median={row['median']:9,.0f}")
    for row in insights["airline"]:
        print(f"airline {row['airline']:10s} n={row['count']:6d} mean={row['mean']:9,.0f} median={row['median']:9,.0f} business={row['business_share']:.1%}")
    for row in insights["stops"]:
        print(f"stops {row['stops']:12s} n={row['count']:6d} mean={row['mean']:9,.0f} median={row['median']:9,.0f} business={row['business_share']:.1%}")
    print("log skew:", insights["price"]["log_skew"])
    days = insights["days_left"]
    cheapest = min(days, key=lambda r: r["mean"])
    dearest = max(days, key=lambda r: r["mean"])
    print(f"days_left cheapest day {cheapest['days']} (mean {cheapest['mean']:,.0f}) | dearest day {dearest['days']} (mean {dearest['mean']:,.0f})")
    print("days_left means for 1,2,3,7,15,30,45,49:", [(r["days"], round(r["mean"])) for r in days if r["days"] in (1,2,3,7,15,30,45,49)])
    bands = insights["duration_bands"]
    print("duration bands:", [(b["band"], round(b["mean"]), b["count"]) for b in bands])
    print("correlation:", insights["correlation"])


if __name__ == "__main__":
    main()
