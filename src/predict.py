"""Stage 7: train the chosen model on ALL labelled data and write the two output files.

  validation_predictions.csv : load_id,predicted_rate for the 12,000 validation loads
  december_predictions.csv   : december_chart_inputs.csv with predicted_rate filled in

Run from the project folder:  python src/predict.py
"""
import numpy as np
import pandas as pd

from clean import Cleaner, load
from december import add_coordinates, city_coordinates
from final_model import chosen_fit_predict

labelled = load("data/train_test.csv")
validation = load("data/validation.csv")
template = pd.read_csv("data/validation_predictions_template.csv")
december_raw = pd.read_csv("data/december_chart_inputs.csv")  # kept as-is for the output

# Fit cleaning values and the model on all labelled data (Jan-Oct)
cleaner = Cleaner().fit(labelled)
clean_train = cleaner.clean_training(labelled)
fit_predict = chosen_fit_predict()

# 1. Validation predictions, in the template's order
val_pred = np.asarray(fit_predict(clean_train, cleaner.transform(validation)))
val_out = pd.DataFrame({"load_id": validation["load_id"], "predicted_rate": val_pred.round(2)})
val_out = template[["load_id"]].merge(val_out, on="load_id", how="left")
assert len(val_out) == 12_000 and val_out["predicted_rate"].notna().all() and (val_out["predicted_rate"] > 0).all()
val_out.to_csv("validation_predictions.csv", index=False)
print("Saved validation_predictions.csv:", len(val_out), "rows;",
      f"predicted_rate ${val_out.predicted_rate.min():,.0f}-${val_out.predicted_rate.max():,.0f},",
      f"median ${val_out.predicted_rate.median():,.0f}")

# 2. December chart: look up coordinates; market_index = same-day average from validation.csv (option A)
dec = load("data/december_chart_inputs.csv")
dec = add_coordinates(dec, city_coordinates(labelled, validation))
daily_mi = validation.groupby("date")["market_index"].mean()
dec["market_index"] = dec["date"].map(daily_mi)
assert dec[["pickup_lat", "delivery_lat", "market_index"]].notna().all().all()
dec_pred = np.asarray(fit_predict(clean_train, cleaner.transform(dec)))

december_raw["predicted_rate"] = dec_pred.round(2)
december_raw.to_csv("december_predictions.csv", index=False)
print("Saved december_predictions.csv: 31 rows;",
      f"${dec_pred.min():.0f}-${dec_pred.max():.0f}, mean ${dec_pred.mean():.0f}")
