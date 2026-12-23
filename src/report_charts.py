"""Stage 8: charts for the report (saved to report/figures/).

Needs report/results_table.csv, so run src/models.py first.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from clean import load
from evaluate import SPLITS, run_cv
from final_model import chosen_fit_predict
from random_vs_time import MODELS, random_cv

FIG = Path("report/figures")
FIG.mkdir(parents=True, exist_ok=True)
MAIN, SECOND, GREY, INK, INK2 = "#257de0", "#f47230", "#c8c8c8", "#191919", "#666666"
MONTHS = pd.date_range("2025-01-01", periods=12, freq="MS").strftime("%b")
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlecolor": INK, "figure.dpi": 130,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIG / name)


data = load("data/train_test.csv")

# 08. The three time-based folds (split B) plus the real task
fig, ax = plt.subplots(figsize=(8, 3))
rows = [(f"Fold {i + 1}", tr, te) for i, (tr, te) in enumerate(SPLITS["B_two_months"])]
rows.append(("Final", list(range(1, 11)), [11, 12]))
for y, (label, tr, te) in enumerate(reversed(rows)):
    ax.barh(y, len(tr), left=0.5, color=MAIN, height=0.6)
    ax.barh(y, len(te), left=te[0] - 0.5, color=SECOND, height=0.6)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in reversed(rows)])
ax.set_xticks(range(1, 13))
ax.set_xticklabels(MONTHS)
handles = [Patch(color=MAIN, label="Learn from"), Patch(color=SECOND, label="Test on (Final = Nov-Dec, no labels)")]
ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
ax.set_title("Time-based testing: learn from earlier months, test on the next two")
save(fig, "08_split_diagram.png")

# 09. Results table as a chart (MAE, all test rows)
res = pd.read_csv("report/results_table.csv")
fig, ax = plt.subplots(figsize=(8, 5))
colors = [MAIN if s == "T2+R" else (INK2 if s == "B3" else GREY) for s in res["step"]]
ax.barh(res["step"][::-1], res["MAE"][::-1], color=colors[::-1], height=0.6)
for y, v in enumerate(res["MAE"][::-1]):
    ax.text(v + 2, y, f"${v:.0f}", va="center", color=INK2, fontsize=9)
ax.axvline(res.loc[res.step == "B3", "MAE"].iloc[0], color=INK2, linestyle="--", linewidth=1)
ax.set_xlabel("MAE ($), average of 3 time-based folds (lower is better)")
ax.set_title("Each step changes one thing; T2+R (chosen) is best")
ax.grid(axis="x", color="#e6e6e6")
save(fig, "09_model_results.png")

# 10. Random split vs time split
rows = []
for name, fn in MODELS.items():
    rows.append((name, run_cv(data, fn)[0].iloc[-1]["MAE"], random_cv(data, fn)))
fig, ax = plt.subplots(figsize=(8, 3.5))
y = np.arange(len(rows))
ax.barh(y + 0.2, [r[1] for r in rows], height=0.4, color=MAIN, label="Time split (honest)")
ax.barh(y - 0.2, [r[2] for r in rows], height=0.4, color=SECOND, label="Random split")
for i, r in enumerate(rows):
    ax.text(r[1] + 2, i + 0.2, f"${r[1]:.0f}", va="center", color=INK2, fontsize=9)
    ax.text(r[2] + 2, i - 0.2, f"${r[2]:.0f}", va="center", color=INK2, fontsize=9)
ax.set_yticks(y)
ax.set_yticklabels([r[0].replace(" per truck type + distance band", "") for r in rows])
ax.set_xlabel("MAE ($)")
ax.legend(frameon=False)
ax.set_title("Random split flatters the month model; time split shows the truth")
ax.grid(axis="x", color="#e6e6e6")
save(fig, "10_random_vs_time.png")

# 11. Chosen model: % error by test month (normal rows)
_, preds = run_cv(data, chosen_fit_predict())
p = preds[~preds["wrong_price"]]
by_month = p.groupby(p["date"].dt.month).apply(
    lambda d: 100 * np.mean(np.abs(d.posted_rate - d.pred) / d.posted_rate), include_groups=False)
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.bar([MONTHS[m - 1] for m in by_month.index], by_month.values, color=MAIN, width=0.6)
for i, v in enumerate(by_month.values):
    ax.text(i, v + 0.05, f"{v:.1f}%", ha="center", color=INK2, fontsize=9)
ax.set_ylabel("MAPE, normal rows (%)")
ax.set_title("Chosen model: errors are larger in months where prices moved (Jun, Sep)")
ax.grid(axis="y", color="#e6e6e6")
save(fig, "11_error_by_month.png")
