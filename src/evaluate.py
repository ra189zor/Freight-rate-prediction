"""Stage 3: honest testing with time-based folds.

Each fold learns from earlier months and is tested on the months right after,
the same way the real task learns from Jan-Oct and predicts Nov-Dec.
The cleaner is fitted again inside every fold on the training months only.
Wrong prices are removed from the training months only; test months are kept
as they are, because the real Nov-Dec data will contain wrong prices too.
"""
import numpy as np
import pandas as pd

from clean import Cleaner

# Split options: each fold is (training months, test months)
SPLITS = {
    # A: 4 folds, test one month at a time (Jul, Aug, Sep, Oct)
    "A_one_month": [(list(range(1, m)), [m]) for m in [7, 8, 9, 10]],
    # B (CHOSEN): 3 folds, test two months at a time, like predicting Nov-Dec.
    # Main score: MAE. RMSE and MAPE are reported too.
    "B_two_months": [(list(range(1, m)), [m, m + 1]) for m in [5, 7, 9]],
    # C: one single test on the last two months
    "C_single": [(list(range(1, 9)), [9, 10])],
}


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mape(y, p):
    return float(np.mean(np.abs(y - p) / y) * 100)


def scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "MAPE": mape(y, p)}


def make_folds(data, split="B_two_months"):
    """Yield (fold name, raw training rows, raw test rows)."""
    month = data["date"].dt.month
    for train_months, test_months in SPLITS[split]:
        name = f"train {_names(train_months)} -> test {_names(test_months)}"
        yield name, data[month.isin(train_months)], data[month.isin(test_months)]


def run_cv(data, fit_predict, split="B_two_months"):
    """Run a model through every fold.

    fit_predict(clean_train, clean_test) must return predicted prices for clean_test.
    Returns a table with one row per fold plus the average, and all test predictions.
    """
    rows, all_preds = [], []
    for name, train, test in make_folds(data, split):
        cleaner = Cleaner().fit(train)              # learned from training months only
        clean_train = cleaner.clean_training(train)  # wrong prices removed here only
        clean_test = cleaner.transform(test)         # every test row kept
        pred = np.asarray(fit_predict(clean_train, clean_test), float)

        bad = cleaner.wrong_price_mask(test).to_numpy()  # for the "normal rows only" view
        s = scores(test["posted_rate"], pred)
        s_clean = scores(test["posted_rate"][~bad], pred[~bad])
        rows.append({"fold": name, **s, "MAE_normal_rows": s_clean["MAE"], "MAPE_normal_rows": s_clean["MAPE"]})
        all_preds.append(clean_test.assign(pred=pred, wrong_price=bad))

    table = pd.DataFrame(rows)
    avg = table.drop(columns="fold").mean().to_dict()
    table.loc[len(table)] = {"fold": "AVERAGE", **avg}
    return table, pd.concat(all_preds)


def _names(months):
    abbr = pd.date_range("2025-01-01", periods=12, freq="MS").strftime("%b")
    return abbr[months[0] - 1] if len(months) == 1 else f"{abbr[months[0] - 1]}-{abbr[months[-1] - 1]}"


if __name__ == "__main__":
    from clean import load

    data = load("data/train_test.csv")
    for split in SPLITS:
        print(split)
        for name, train, test in make_folds(data, split):
            print(f"  {name:28s} train rows {len(train):6,d}   test rows {len(test):6,d}")
