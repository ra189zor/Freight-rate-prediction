"""Build report/report.pdf from the charts and the measured numbers.

Run after the other steps (it reads report/figures/, report/results_table.csv
and scorer_results/candidate_december.png):  python src/make_report.py
All numbers below were produced by the scripts in src/ (see README).
"""
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

FIG = "report/figures/"
OUT = "report/report.pdf"
BLUE = colors.HexColor("#257de0")
INK2 = colors.HexColor("#666666")

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6, textColor=BLUE,
                    keepWithNext=1)
BODY = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10, leading=14, spaceAfter=5)
BULLET = ParagraphStyle("Bullet", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2)
CAPTION = ParagraphStyle("Caption", parent=BODY, fontSize=8.5, textColor=INK2, alignment=TA_CENTER, spaceAfter=10)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8.5, leading=11, spaceAfter=0)

story = []
W = A4[0] - 4 * cm  # usable width


def h(text):
    story.append(Paragraph(text, H1))


def p(text):
    story.append(Paragraph(text, BODY))


def bullets(items):
    for it in items:
        story.append(Paragraph(it, BULLET, bulletText="-"))
    story.append(Spacer(1, 4))


def figure(name, caption, width=W * 0.7):
    img = Image(name if "/" in name else FIG + name)
    img.drawWidth, img.drawHeight = width, width * img.imageHeight / img.imageWidth
    story.append(KeepTogether([img, Paragraph(caption, CAPTION)]))


def table(rows, widths, bold_row=None):
    data = [[Paragraph(str(c), CELL) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9f2fc")),
             ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if bold_row is not None:
        style.append(("BACKGROUND", (0, bold_row), (-1, bold_row), colors.HexColor("#fff3d6")))
    t.setStyle(TableStyle(style))
    story.append(t)
    story.append(Spacer(1, 8))


# ---------------------------------------------------------------- title
story.append(Paragraph("Freight Rate Prediction", styles["Title"]))
story.append(Paragraph("Predicting truck load prices for November-December 2025", CAPTION))
p("<b>Summary.</b> I predict <i>posted_rate</i> from distance, truck type, weight, city locations and "
  "<i>market_index</i>. Models are tested the way they will be used: learn from earlier months, predict the "
  "next two. The final model (gradient-boosted trees plus a recent price level adjustment) is off by "
  "<b>$114</b> per load on average (MAE), against <b>$159</b> for a simple price-per-mile baseline. On loads "
  "without data-entry errors the miss is <b>$61 (2.55%)</b>. <i>quote_signal</i> was left out because it "
  "leaks the price.")

# ---------------------------------------------------------------- 1. data
h("1. The data")
bullets([
    "48,000 labelled loads (Jan-Oct 2025) to learn from; 12,000 unlabelled loads (Nov-Dec 2025) to predict; "
    "31 December days for one fixed route (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb).",
    "Distance drives the price. Short trips cost more per mile: $2.63-2.96 under 250 miles vs $1.84-2.08 "
    "over 2,000 miles. Reefer costs more than Flatbed, which costs more than Dry Van, at every distance.",
    "The price level moves over time: median rate per mile was $2.03 in January, peaked at $2.25 in June, "
    "dipped to $2.12 in August and was $2.16 in October.",
])
figure("01_rate_vs_distance.png", "Figure 1. Price against distance (log scale). A small group sits far above "
       "or below the main band.", W * 0.68)
figure("04_rate_per_mile_by_band_equipment.png", "Figure 2. Median rate per mile by distance band and truck type.",
       W * 0.68)

# ---------------------------------------------------------------- 2. cleaning
h("2. Data problems and fixes")
p("Every fill value and cut-off is learned from training rows only, and learned again inside each test fold, "
  "so the test months never leak into training.")
table([
    ["Problem", "Rows (train / validation)", "Fix"],
    ["Wrong prices: under 0.5x or over 2x the usual rate per mile for the same truck type and distance band",
     "677 (337 low, 340 high) / unknown", "Removed from the learning data only. Kept in test months."],
    ["Negative weight", "292 / 145", "Treated as missing"],
    ["Missing weight", "300 / 165", "Training median weight (31,494 lb)"],
    ["Missing market_index", "374 / 249", "Average market_index of other loads on the same day (inputs only)"],
    ["quote_signal", "all rows", "Not used (see below)"],
    ["Cities not in training (8 cities)", "0 / 1,447", "Model uses coordinates, not city names"],
], [W * 0.42, W * 0.22, W * 0.36])
p("<b>Wrong prices.</b> Normal loads sit between 0.8x and 1.25x the usual rate per mile; the wrong ones sit "
  "at 0.15-0.5x or 2-6x, with no loads in between (Figure 3). That gap makes the cut-offs safe.")
figure("02_outlier_ratio.png", "Figure 3. Rate per mile divided by the usual rate per mile. Two separate error "
       "groups.", W * 0.68)
p("<b>quote_signal leaks the target.</b> On normal loads it equals the rate per mile (fitted slope 1.000) in "
  "Jan, Feb, Mar, Jun and Sep; it equals 4.15 minus the rate per mile in Apr, May, Jul and Oct; and it is "
  "noise in August. A model using it would score very well in testing and could fail on Nov-Dec, whose coding "
  "is unknown; it is also missing from the December file.")
figure("06_quote_signal_corr_by_month.png", "Figure 4. Correlation of quote_signal with rate per mile, by month.",
       W * 0.68)

# ---------------------------------------------------------------- 3. validation
h("3. Validation and split approach")
p("The final model learns from January-October and predicts November-December: months it has never seen. "
  "The tests copy this. Each of 3 folds learns from all earlier months and is tested on the next two months "
  "(an expanding window).")
table([
    ["Fold", "Learn from", "Test on", "Train rows", "Test rows"],
    ["1", "Jan-Apr", "May-Jun", "19,110", "9,696"],
    ["2", "Jan-Jun", "Jul-Aug", "28,806", "9,671"],
    ["3", "Jan-Aug", "Sep-Oct", "38,477", "9,523"],
], [W * 0.1, W * 0.22, W * 0.22, W * 0.23, W * 0.23])
figure("08_split_diagram.png", "Figure 5. The three test folds and the final Nov-Dec prediction.", W * 0.68)
bullets([
    "<b>Main metric: MAE</b> (average dollars wrong). RMSE and MAPE are also reported, plus MAE and MAPE on "
    "\"normal rows\" (test rows without a wrong price).",
    "<b>Wrong prices stay in the test months</b>, because the real Nov-Dec data will contain them too. They are "
    "1.4% of test rows but cause about 48% of total MAE, and they keep RMSE near $630 for every model.",
    "<b>Why not a random split?</b> A model that uses the month looks best with a random split ($131) but is "
    "the worst with the time split ($249): it memorises month price levels that do not exist for future months "
    "(Figure 6).",
])
figure("10_random_vs_time.png", "Figure 6. The same models scored with a random split and with the time split.",
       W * 0.68)

# ---------------------------------------------------------------- 4. baseline and models
h("4. Baseline and models")
p("<b>Baseline (B3):</b> median rate per mile for each truck type and distance band, times distance. "
  "MAE $159, RMSE $645, MAPE 6.9%; on normal rows MAE $106 and MAPE 4.6%. Every model must beat it.")
p("All models predict log(price), so a 10% miss counts the same on a cheap and an expensive load. "
  "Each step changes one thing:")
res = pd.read_csv("report/results_table.csv")
rows = [["Step", "Change", "MAE", "RMSE", "MAPE", "MAE normal", "MAPE normal"]]
for _, r in res.iterrows():
    rows.append([r["step"], r["change"], f"${r['MAE']:.0f}", f"${r['RMSE']:.0f}", f"{r['MAPE']:.2f}%",
                 f"${r['MAE_normal_rows']:.0f}", f"{r['MAPE_normal_rows']:.2f}%"])
chosen = int(res.index[res["step"] == "T2+R"][0]) + 1
table(rows, [W * 0.09, W * 0.37, W * 0.09, W * 0.1, W * 0.1, W * 0.12, W * 0.13], bold_row=chosen)
bullets([
    "Weight, market_index and city coordinates each help. City names add nothing once coordinates are used.",
    "<b>Tree models cannot extrapolate a time trend</b>: adding a time trend to the trees changed nothing (T4). "
    "They can only repeat price levels seen in training.",
    "<b>Recent price level (R):</b> after fitting, the median log error over the last 28 days of training is "
    "added to every prediction, moving it to the current price level. This was the biggest single gain "
    "($128 to $114).",
    "T2+R (trees) and L4+R (linear) are almost tied. Many versions were compared on the same folds, so a $2 gap "
    "may be luck; the trees were chosen because they handle new cities better (next section).",
])
figure("09_model_results.png", "Figure 7. MAE of every model (dashed line = baseline).", W * 0.68)

# ---------------------------------------------------------------- 5. error analysis
h("5. Where the chosen model makes mistakes")
table([
    ["Check", "Result (normal rows)"],
    ["By month (MAPE)", "May 1.8%, Jun 3.7%, Jul 1.9%, Aug 1.8%, Sep 3.4%, Oct 2.6%: larger when the price level moved"],
    ["By distance (MAPE)", "About 2.5% for every band from 250 miles up; 3.5% under 250 miles"],
    ["By truck type (MAPE)", "Dry Van 2.3%, Reefer 2.7%, Flatbed 3.1%"],
    ["New cities (8 cities hidden from training)", "Trees: $80 MAE on trips touching them vs $72 for known cities. "
     "Linear: $91 vs $71"],
], [W * 0.32, W * 0.68])
figure("11_error_by_month.png", "Figure 8. Chosen model: MAPE by test month (normal rows).", W * 0.68)

# ---------------------------------------------------------------- 6. December
h("6. December chart")
p("The December file has no coordinates and no market_index. Coordinates are looked up, because every city "
  "has one fixed location in the data. market_index is the average market_index of that day in "
  "validation.csv (about 200 loads per day; inputs only, never prices). Rejected options: one value for the "
  "month gives a flat $825 line; the training median gives a flat $835 line at the wrong market level.")
figure("scorer_results/candidate_december.png", "Figure 9. December predictions for the fixed route "
       "(chart made by score.py).", W * 0.95)
bullets([
    "<b>Range $818-$834, mean $826.</b> The model has no date input, so day-to-day changes come only from "
    "market_index.",
    "<b>Weekly wave:</b> lowest on Sunday/Monday, highest on Thursday. Training prices show the same weekday "
    "pattern (about 1% below and above average), so the wave is real. The whole range is only $16 (2%); the "
    "y-axis is zoomed in. Nothing was smoothed or adjusted by hand.",
    "<b>Sanity check:</b> this route's Dry Van history (21 loads) has a median of $804 per 360 miles; all Dry "
    "Van trips of 300-420 miles in Sep-Oct have a median of $850. The prediction sits in between.",
    "<b>Limits:</b> there is no December in the training data, so holiday effects cannot be learned, and the "
    "model shows no trend within the month.",
])

# ---------------------------------------------------------------- 7. looking ahead
h("7. Looking ahead")
p("A behaviour check on made-up trips for Jan-Mar 2026 (no real prices, so this is not an accuracy test; "
  "market_index set to the Nov-Dec weekday average):")
bullets([
    "Same route every day: about $825 in every month. The model repeats the current price level and cannot "
    "foresee changes.",
    "Price rises with distance ($274 at 100 miles to $5,250 at 3,000 miles) while rate per mile falls; "
    "Dry Van $834 < Flatbed $912 < Reefer $940; heavier loads cost slightly more ($798 to $858); a city never "
    "seen in training (Chicago) gets a normal price.",
    "Recommendation: retrain every month with new prices, watch the error over time, and add a prediction "
    "range.",
])

# ---------------------------------------------------------------- 8. deliverables
h("8. Deliverables and reproducibility")
bullets([
    "validation_predictions.csv: 12,000 rows (load_id, predicted_rate), $207-$6,857, median $2,046.",
    "december_predictions.csv: 31 rows. Both files pass score.py.",
    "A fresh environment built from requirements.txt reproduced byte-identical output files. Run steps are in "
    "README.md.",
])

SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                  bottomMargin=1.8 * cm, title="Freight Rate Prediction").build(story)
print("saved", OUT)
