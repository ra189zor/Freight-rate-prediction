"""Stage 5: models, changing one thing at a time.

All models predict log(price) and we turn it back with exp().
Working in logs means a 10% miss counts the same on a $300 trip and a $5,000 trip.
quote_signal is never used (agreed in Stage 2).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

START = pd.Timestamp("2025-01-01")
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]


def add_features(df):
    """Extra columns built only from inputs (never from the price)."""
    df = df.copy()
    df["log_distance"] = np.log(df["distance"])
    df["inv_distance"] = 1 / df["distance"]          # fixed cost per trip spread over the miles
    df["day_number"] = (df["date"] - START).dt.days  # time trend
    df["day_of_week"] = df["date"].dt.dayofweek
    return df


def linear_model(numeric):
    """Ridge regression: numbers are scaled, truck type is one-hot encoded."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("eq", OneHotEncoder(categories=[EQUIPMENT]), ["equipment"]),
    ])
    return make_pipeline(prep, Ridge(alpha=1.0))


def tree_model(numeric, cities=False, kind="hgb"):
    """Tree model. Truck type (and city names if asked) become category codes.
    Cities never seen in training get code -1 and are treated as unknown."""
    cats = ["equipment"] + (["pickup", "delivery"] if cities else [])
    prep = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats),
        ("num", "passthrough", numeric),
    ])
    if kind == "rf":
        model = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0)
    else:
        model = HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, categorical_features=list(range(len(cats))), random_state=0)
    return make_pipeline(prep, model)


def fit_predict_factory(make_model, columns, recent_days=None):
    """Wrap a model so run_cv can use it: learn log(price), predict price.

    recent_days: if set, shift all predictions to the most recent price level:
    the median log-miss over the last `recent_days` days of training is added back.
    (Trees cannot follow a trend, so this tells them "prices are now at this level".)
    """
    def fit_predict(train, test):
        train, test = add_features(train), add_features(test)
        model = make_model()
        y = np.log(train["posted_rate"])
        model.fit(train[columns], y)
        shift = 0.0
        if recent_days:
            recent = train["date"] > train["date"].max() - pd.Timedelta(days=recent_days)
            shift = np.median(y[recent] - model.predict(train.loc[recent, columns]))
        return np.exp(model.predict(test[columns]) + shift)
    fit_predict.model_info = (make_model, columns, recent_days)
    return fit_predict


BASE = ["log_distance", "inv_distance"]
COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def experiments():
    """(step name, what changed, model factory, columns). Each step changes one thing."""
    E = []

    def add(name, change, make, numeric, cats=("equipment",)):
        E.append((name, change, make, numeric + list(cats), None))

    # Linear ladder
    add("L1", "linear: distance + truck type", lambda: linear_model(BASE), BASE)
    add("L2", "+ weight", lambda: linear_model(BASE + ["weight"]), BASE + ["weight"])
    add("L3", "+ market_index", lambda: linear_model(BASE + ["weight", "market_index"]),
        BASE + ["weight", "market_index"])
    add("L4", "+ coordinates", lambda: linear_model(BASE + ["weight", "market_index"] + COORDS),
        BASE + ["weight", "market_index"] + COORDS)
    add("L5", "+ time trend", lambda: linear_model(BASE + ["weight", "market_index"] + COORDS + ["day_number"]),
        BASE + ["weight", "market_index"] + COORDS + ["day_number"])

    # Tree ladder (gradient boosting)
    f1 = BASE + ["weight"] + COORDS
    add("T1", "trees: distance, truck, weight, coordinates", lambda: tree_model(f1), f1)
    f2 = f1 + ["market_index"]
    add("T2", "+ market_index", lambda: tree_model(f2), f2)
    add("T3", "+ city names", lambda: tree_model(f2, cities=True), f2, ("equipment", "pickup", "delivery"))
    add("T4", "T2 + time trend", lambda: tree_model(f2 + ["day_number"]), f2 + ["day_number"])
    add("T5", "T2 + day of week", lambda: tree_model(f2 + ["day_of_week"]), f2 + ["day_of_week"])
    add("RF", "T2 features, random forest instead", lambda: tree_model(f2, kind="rf"), f2)

    # Recent price level: same models, predictions shifted to the last 28 days' level
    E.append(("T1+R", "T1 + recent price level", lambda: tree_model(f1), f1 + ["equipment"], 28))
    E.append(("T2+R", "T2 + recent price level", lambda: tree_model(f2), f2 + ["equipment"], 28))
    l4 = BASE + ["weight", "market_index"] + COORDS
    E.append(("L4+R", "L4 + recent price level", lambda: linear_model(l4), l4 + ["equipment"], 28))
    return E


if __name__ == "__main__":
    import sys

    from baseline import grouped_baseline
    from clean import load
    from evaluate import run_cv

    pd.set_option("display.width", 220)
    data = load("data/train_test.csv")
    only = sys.argv[1:]  # optional: run only some steps, e.g. python src/models.py L1 T2

    rows = [{"step": "B3", "change": "baseline", **run_cv(
        data, lambda tr, te: grouped_baseline(tr, te, ["equipment", "band"]))[0].iloc[-1].drop("fold").to_dict()}]
    for name, change, make, cols, recent in experiments():
        if only and name not in only:
            continue
        table, _ = run_cv(data, fit_predict_factory(make, cols, recent))
        per_fold = table["MAE"].iloc[:-1].round(1).tolist()
        rows.append({"step": name, "change": change, **table.iloc[-1].drop("fold").to_dict(), "MAE per fold": per_fold})
        print(name, "done", flush=True)

    results = pd.DataFrame(rows)
    print(results.round(1).to_string(index=False))
    Path("report").mkdir(exist_ok=True)
    results.round(2).to_csv("report/results_table.csv", index=False)
