"""Stage 4: show why a random split gives scores that look too good.

The same models are tested two ways:
  - time split (our choice B): learn from earlier months, test on the next two
  - random split: 3 folds of randomly mixed trips from Jan-Oct
"""
import numpy as np
import pandas as pd

from baseline import grouped_baseline
from clean import Cleaner, load
from evaluate import run_cv, scores

MODELS = {
    "B3 per truck type + distance band": lambda tr, te: grouped_baseline(tr, te, ["equipment", "band"]),
    # Adds the month: this can only help if the test month was seen in training
    "B3 + month": lambda tr, te: grouped_baseline(
        tr.assign(month=tr["date"].dt.month), te.assign(month=te["date"].dt.month),
        ["equipment", "band", "month"]),
}


def random_cv(data, fit_predict, n_folds=3, seed=0):
    folds = np.random.default_rng(seed).integers(0, n_folds, len(data))
    maes = []
    for k in range(n_folds):
        train, test = data[folds != k], data[folds == k]
        cleaner = Cleaner().fit(train)
        pred = np.asarray(fit_predict(cleaner.clean_training(train), cleaner.transform(test)), float)
        maes.append(scores(test["posted_rate"], pred)["MAE"])
    return float(np.mean(maes))


if __name__ == "__main__":
    data = load("data/train_test.csv")
    rows = []
    for name, fn in MODELS.items():
        time_mae = run_cv(data, fn)[0].iloc[-1]["MAE"]
        rows.append({"model": name, "MAE time split": time_mae, "MAE random split": random_cv(data, fn)})
    out = pd.DataFrame(rows)
    out["random looks better by"] = out["MAE time split"] - out["MAE random split"]
    print(out.round(1).to_string(index=False))
