"""Stage 5: where do the best models make mistakes?

Breaks the time-split test errors down by month, distance, truck type,
and checks "new city" trips by hiding some cities from training.
"""
import numpy as np
import pandas as pd

from clean import Cleaner, load
from evaluate import run_cv, scores
from models import experiments, fit_predict_factory

MODELS = ["T2+R", "L4+R"]


def breakdown(preds, by):
    g = preds.groupby(by, observed=True)
    return pd.DataFrame({
        "rows": g.size(),
        "MAE": g.apply(lambda d: np.mean(np.abs(d.posted_rate - d.pred)), include_groups=False),
        "MAE_normal": g.apply(lambda d: np.mean(np.abs(d.posted_rate - d.pred)[~d.wrong_price]), include_groups=False),
        "MAPE_normal": g.apply(lambda d: 100 * np.mean((np.abs(d.posted_rate - d.pred) / d.posted_rate)[~d.wrong_price]),
                               include_groups=False),
    }).round(1)


def new_city_test(data, fit_predict, n_cities=8, seed=0):
    """Last fold (Jan-Aug -> Sep-Oct), but 8 random cities are removed from training.
    Compare errors on test trips that touch those cities vs all other test trips."""
    cities = sorted(set(data["pickup"]) | set(data["delivery"]))
    hidden = list(np.random.default_rng(seed).choice(cities, n_cities, replace=False))
    month = data["date"].dt.month
    train, test = data[month <= 8], data[month >= 9]
    train = train[~train["pickup"].isin(hidden) & ~train["delivery"].isin(hidden)]
    cleaner = Cleaner().fit(train)
    pred = fit_predict(cleaner.clean_training(train), cleaner.transform(test))
    normal = ~cleaner.wrong_price_mask(test)
    touches = (test["pickup"].isin(hidden) | test["delivery"].isin(hidden))
    out = {}
    for label, m in [("trips with a NEW city", touches & normal), ("trips with known cities", ~touches & normal)]:
        s = scores(test["posted_rate"][m], np.asarray(pred)[m.to_numpy()])
        out[label] = {"rows": int(m.sum()), "MAE_normal": round(s["MAE"], 1), "MAPE_normal": round(s["MAPE"], 1)}
    return hidden, pd.DataFrame(out).T


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    data = load("data/train_test.csv")
    E = {e[0]: e for e in experiments()}
    for name in MODELS:
        _, make, cols, recent = E[name][1:]
        fp = fit_predict_factory(make, cols, recent)
        _, preds = run_cv(data, fp)
        preds["month"] = preds["date"].dt.month
        preds["distance band"] = pd.cut(preds["distance"], [0, 250, 500, 1000, 1500, 2000, 10_000])
        print(f"\n================ {name}")
        for by in ["month", "distance band", "equipment"]:
            print(f"\nBy {by}:\n{breakdown(preds, by).to_string()}")
        print("\nWrong-price test rows: share of all MAE =",
              f"{(np.abs(preds.posted_rate - preds.pred)[preds.wrong_price].sum() / np.abs(preds.posted_rate - preds.pred).sum()) * 100:.0f}%",
              f"(they are {preds.wrong_price.mean() * 100:.1f}% of rows)")
        hidden, table = new_city_test(data, fp)
        print(f"\nNew-city test (hidden from training: {', '.join(hidden)}):\n{table.to_string()}")
