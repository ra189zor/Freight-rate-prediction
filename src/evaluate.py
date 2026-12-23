import numpy as np
import pandas as pd

from clean import Cleaner

SPLITS = {
    "A_one_month": [(list(range(1, m)), [m]) for m in [7, 8, 9, 10]],
    "B_two_months": [(list(range(1, m)), [m, m + 1]) for m in [5, 7, 9]],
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
    month = data["date"].dt.month
    for train_months, test_months in SPLITS[split]:
        name = f"train {_names(train_months)} -> test {_names(test_months)}"
        yield name, data[month.isin(train_months)], data[month.isin(test_months)]


def run_cv(data, fit_predict, split="B_two_months"):
    rows, all_preds = [], []
    for name, train, test in make_folds(data, split):
        cleaner = Cleaner().fit(train)
        clean_train = cleaner.clean_training(train)
        clean_test = cleaner.transform(test)
        pred = np.asarray(fit_predict(clean_train, clean_test), float)

        bad = cleaner.wrong_price_mask(test).to_numpy()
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
