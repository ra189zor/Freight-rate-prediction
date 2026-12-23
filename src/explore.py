"""Stage 1: explore the data and save charts to report/figures/.

Run from the project folder:  python src/explore.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path("data")
FIG = Path("report/figures")
FIG.mkdir(parents=True, exist_ok=True)

# Colours: one fixed colour per truck type, used in every chart
COLORS = {"Dry Van": "#257de0", "Reefer": "#f47230", "Flatbed": "#00b894"}
MAIN = "#257de0"
INK, INK2 = "#191919", "#666666"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlecolor": INK,
    "figure.dpi": 130,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIG / name)


train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
val = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
train["rate_per_mile"] = train["posted_rate"] / train["distance"]
train["month"] = train["date"].dt.month
val["month"] = val["date"].dt.month

# Expected rate per mile for each truck type and distance band (median),
# so we can see how far each load is from "normal"
bands = [0, 250, 500, 1000, 1500, 2000, 4000]
train["band"] = pd.cut(train["distance"], bands)
typical = train.groupby(["equipment", "band"], observed=True)["rate_per_mile"].transform("median")
train["ratio_to_typical"] = train["rate_per_mile"] / typical
normal = train["ratio_to_typical"].between(0.5, 2.0)

# 1. Price against distance (log scale so the odd prices are visible)
fig, ax = plt.subplots(figsize=(8, 5))
for eq, color in COLORS.items():
    d = train[train["equipment"] == eq]
    ax.scatter(d["distance"], d["posted_rate"], s=3, alpha=0.25, color=color, label=eq, linewidths=0)
ax.set_yscale("log")
ax.set_xlabel("Distance (miles)")
ax.set_ylabel("Posted rate ($, log scale)")
ax.set_title("Price grows with distance; a few loads sit far above or below the main band")
ax.legend(markerscale=4, frameon=False)
save(fig, "01_rate_vs_distance.png")

# 2. How far each load is from the typical rate per mile
fig, ax = plt.subplots(figsize=(8, 4.5))
bins = np.logspace(np.log10(0.1), np.log10(8), 80)
ax.hist(train["ratio_to_typical"], bins=bins, color=MAIN)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([0.2, 0.33, 0.5, 1, 2, 3, 5])
ax.set_xticklabels(["0.2x", "0.33x", "0.5x", "1x", "2x", "3x", "5x"])
ax.set_xlabel("Rate per mile divided by typical rate per mile (same truck type and distance band)")
ax.set_ylabel("Number of loads (log scale)")
ax.set_title("Odd prices form two separate groups: about 0.2-0.5x and 2-6x normal")
save(fig, "02_outlier_ratio.png")

# 3. Rate per mile by month (normal loads only)
monthly = train[normal].groupby("month")["rate_per_mile"].median()
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(monthly.index, monthly.values, color=MAIN, linewidth=2, marker="o", markersize=6)
ax.set_xticks(range(1, 11))
ax.set_xticklabels(pd.date_range("2025-01-01", periods=10, freq="MS").strftime("%b"))
ax.set_ylabel("Median rate per mile ($)")
ax.set_title("Rate per mile peaks in June, dips in August (normal loads only)")
save(fig, "03_rate_per_mile_by_month.png")

# 4. Rate per mile by truck type and distance band
fig, ax = plt.subplots(figsize=(8, 4.5))
grid = train[normal].groupby(["band", "equipment"], observed=True)["rate_per_mile"].median().unstack()
labels = ["0-250", "250-500", "500-1k", "1k-1.5k", "1.5k-2k", "2k+"]
for eq, color in COLORS.items():
    ax.plot(labels, grid[eq].values, color=color, linewidth=2, marker="o", markersize=6, label=eq)
ax.set_xlabel("Distance band (miles)")
ax.set_ylabel("Median rate per mile ($)")
ax.set_title("Short loads cost more per mile; Reefer > Flatbed > Dry Van")
ax.legend(frameon=False)
save(fig, "04_rate_per_mile_by_band_equipment.png")

# 5. market_index by month, training and validation periods
mi = pd.concat([train.groupby("month")["market_index"].mean(), val.groupby("month")["market_index"].mean()])
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(mi.index[:10], mi.values[:10], color=MAIN, linewidth=2, marker="o", markersize=6, label="Training (labelled)")
ax.plot(mi.index[9:], mi.values[9:], color=MAIN, linewidth=2, linestyle="--", marker="o", markersize=6,
        label="Validation (no labels)")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(pd.date_range("2025-01-01", periods=12, freq="MS").strftime("%b"))
ax.set_ylabel("Mean market_index")
ax.set_title("market_index swings much more than prices do")
ax.legend(frameon=False)
save(fig, "05_market_index_by_month.png")

# 6. Correlation between quote_signal and rate per mile, month by month
corr = train[normal].groupby("month").apply(
    lambda d: d["rate_per_mile"].corr(d["quote_signal"]), include_groups=False)
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(corr.index, corr.values, color=MAIN, width=0.6)
ax.axhline(0, color=INK2, linewidth=1)
ax.set_xticks(range(1, 11))
ax.set_xticklabels(pd.date_range("2025-01-01", periods=10, freq="MS").strftime("%b"))
ax.set_ylim(-1, 1)
ax.set_ylabel("Correlation with rate per mile")
ax.set_title("quote_signal tracks price per mile almost exactly, but its sign flips by month")
save(fig, "06_quote_signal_corr_by_month.png")

# 7. Weight distribution, including negative values
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(train["weight"].dropna(), bins=100, color=MAIN)
ax.set_xlabel("Weight (lb)")
ax.set_ylabel("Number of loads")
ax.set_title("Weights: a small group is negative, and many are capped at 47,500 lb")
save(fig, "07_weight_distribution.png")

# Short text summary of the main numbers
new_cities = sorted((set(val["pickup"]) | set(val["delivery"])) - (set(train["pickup"]) | set(train["delivery"])))
touches_new = val["pickup"].isin(new_cities) | val["delivery"].isin(new_cities)
print("\nSUMMARY")
print("negative weights  train:", (train["weight"] < 0).sum(), " val:", (val["weight"] < 0).sum())
print("missing weights   train:", train["weight"].isna().sum(), " val:", val["weight"].isna().sum())
print("missing market_index train:", train["market_index"].isna().sum(), " val:", val["market_index"].isna().sum())
print("weights at 47,500 (abs) train:", (train["weight"].abs() == 47500).sum())
print("odd prices: below 0.5x typical", (train["ratio_to_typical"] < 0.5).sum(),
      " above 2x typical", (train["ratio_to_typical"] > 2).sum())
print("new cities in validation:", new_cities, "-> rows:", touches_new.sum())
print("quote_signal correlation by month:", corr.round(2).to_dict())
