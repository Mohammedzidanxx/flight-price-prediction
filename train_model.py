"""
Train the Flight Price Prediction model.

Reads airlines_flights_data.csv and writes models/flight_price_pipeline.joblib plus
metrics.json. The saved artifact is a single scikit-learn Pipeline: it takes a DataFrame
of raw dataset columns and returns a price, so the app cannot drift out of sync with
the training columns or their encoding.
"""

import json
import os
import pathlib
import tempfile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = pathlib.Path("airlines_flights_data.csv")
MODEL_DIR = pathlib.Path("models")
MODEL_PATH = MODEL_DIR / "flight_price_pipeline.joblib"
METRICS_PATH = pathlib.Path("metrics.json")

TARGET = "price"

# index is a row id. flight is a flight code such as SG-8709: an identifier of a
# specific service, not a property of the trip. Keeping it lets the model memorise
# routes instead of learning from airline, route, class, duration and days_left.
DROP_COLUMNS = ["index", "flight"]

CATEGORICAL = [
    "airline",
    "source_city",
    "departure_time",
    "stops",
    "arrival_time",
    "destination_city",
    "class",
]
NUMERIC = ["duration", "days_left"]
FEATURES = CATEGORICAL + NUMERIC

# A model this large cannot be pushed to GitHub (100 MB file limit) or loaded
# comfortably on Streamlit Community Cloud, so it is reported but not shipped.
MAX_SHIPPED_MB = 50.0


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
            ("numeric", StandardScaler(), NUMERIC),
        ],
        remainder="drop",
    )


def candidate_models() -> dict:
    return {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=60, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=900,
            learning_rate=0.05,
            max_leaf_nodes=127,
            min_samples_leaf=20,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30,
            random_state=42,
        ),
    }


def artifact_size_mb(obj) -> float:
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as handle:
        path = handle.name
    try:
        joblib.dump(obj, path)
        return os.path.getsize(path) / 1e6
    finally:
        os.unlink(path)


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    df = df.dropna(subset=[TARGET])
    rows_raw = len(df)

    # Exact duplicate rows would otherwise land in both train and test and inflate
    # the score, so they are removed before splitting.
    df = df.drop_duplicates().reset_index(drop=True)
    rows_dedup = len(df)

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"rows={rows_raw:,} after_dedupe={rows_dedup:,} train={len(X_train):,} test={len(X_test):,}", flush=True)

    baseline_pred = np.full(len(y_test), y_train.mean())
    baseline = {
        "r2": round(float(r2_score(y_test, baseline_pred)), 4),
        "mae": round(float(mean_absolute_error(y_test, baseline_pred)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, baseline_pred))), 2),
    }

    results, fitted, sizes = {}, {}, {}
    for name, estimator in candidate_models().items():
        pipe = Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = {
            "r2": round(float(r2_score(y_test, pred)), 4),
            "mae": round(float(mean_absolute_error(y_test, pred)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
        }
        fitted[name] = pipe
        sizes[name] = round(artifact_size_mb(pipe), 1)
        print(f"{name}: {results[name]} artifact={sizes[name]} MB", flush=True)

    shippable = [n for n in results if sizes[n] <= MAX_SHIPPED_MB]
    best_name = max(shippable, key=lambda n: results[n]["r2"])
    best = fitted[best_name]
    print(f"shipping={best_name}", flush=True)

    bundle = {
        "pipeline": best,
        "model_name": best_name,
        "features": {"categorical": CATEGORICAL, "numeric": NUMERIC},
        "options": {c: sorted(df[c].astype(str).unique().tolist()) for c in CATEGORICAL},
        "ranges": {c: [float(df[c].min()), float(df[c].max())] for c in NUMERIC},
        "target": TARGET,
        "currency": "INR",
        "metrics": results[best_name],
        "baseline": baseline,
        "all_models": results,
        "artifact_sizes_mb": sizes,
        "rows_raw": rows_raw,
        "rows_after_dedupe": rows_dedup,
        "rows_train": int(len(X_train)),
        "rows_test": int(len(X_test)),
        "versions": {
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"saved {MODEL_PATH} ({artifact_size_mb(bundle):.1f} MB)", flush=True)

    METRICS_PATH.write_text(
        json.dumps(
            {
                "dataset_rows": rows_raw,
                "rows_after_dedupe": rows_dedup,
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "features": FEATURES,
                "dropped_columns": DROP_COLUMNS,
                "baseline_mean_predictor": baseline,
                "models": results,
                "artifact_sizes_mb": sizes,
                "shipped_model": best_name,
                "test_split": "20% hold-out, random_state=42",
                "versions": bundle["versions"],
            },
            indent=2,
        )
        + "\n"
    )

    reloaded = joblib.load(MODEL_PATH)
    sample = X_test.head(4)
    print(sample.to_string())
    print("actual   ", y_test.head(4).tolist())
    print("predicted", [round(float(v)) for v in reloaded["pipeline"].predict(sample)])


if __name__ == "__main__":
    main()
