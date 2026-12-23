"""Stage 4: simple price-per-mile baselines.

Each baseline learns a typical price per mile from the training months,
then predicts: price = typical price per mile x distance.
"""
import numpy as np
import pandas as pd

from clean import distance_band


def rate_per_mile(df):
    return df["posted_rate"] / df["distance"]


def overall_baseline(train, test):
    """One price per mile for every trip (median of training)."""
    return rate_per_mile(train).median() * test["distance"]


def grouped_baseline(train, test, keys):
    """Median price per mile for each group (e.g. truck type + distance band).
    Groups not seen in training fall back to the overall median."""
    tr = train.assign(band=distance_band(train["distance"]), rpm=rate_per_mile(train))
    te = test.assign(band=distance_band(test["distance"]))
    table = tr.groupby(keys, observed=True)["rpm"].median().rename("typical")
    typical = te.join(table, on=keys)["typical"].fillna(tr["rpm"].median())
    return typical * te["distance"]


BASELINES = {
    "B1 one price per mile": overall_baseline,
    "B2 per truck type": lambda tr, te: grouped_baseline(tr, te, ["equipment"]),
    "B3 per truck type + distance band": lambda tr, te: grouped_baseline(tr, te, ["equipment", "band"]),
}


if __name__ == "__main__":
    from clean import load
    from evaluate import run_cv

    pd.set_option("display.width", 200)
    data = load("data/train_test.csv")
    summary = []
    for name, fn in BASELINES.items():
        table, _ = run_cv(data, fn)
        print(f"\n{name}\n{table.round(1).to_string(index=False)}")
        summary.append({"baseline": name, **table.iloc[-1].drop("fold").to_dict()})
    print("\nAVERAGE OVER 3 FOLDS")
    print(pd.DataFrame(summary).round(1).to_string(index=False))
