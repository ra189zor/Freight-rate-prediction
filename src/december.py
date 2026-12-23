"""Stage 6: December chart inputs.

The December file has no coordinates and no market_index.
  - Coordinates: each city always has the same coordinates in the data,
    so we look them up from the labelled file (Lexington and Fort Wayne are both there).
  - market_index: compared options are below (the agreed one is used in Stage 7).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from clean import load
from final_model import train_and_predict


def city_coordinates(*frames):
    """One (lat, lon) per city, taken from pickup and delivery columns."""
    parts = []
    for f in frames:
        parts.append(f[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        parts.append(f[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    coords = pd.concat(parts).drop_duplicates()
    assert not coords["city"].duplicated().any(), "a city has more than one coordinate"
    return coords.set_index("city")


def add_coordinates(df, coords):
    df = df.copy()
    for side in ["pickup", "delivery"]:
        df[f"{side}_lat"] = df[side].map(coords["lat"])
        df[f"{side}_lon"] = df[side].map(coords["lon"])
    return df


def market_index_options(dec, labelled, validation):
    """Three ways to fill market_index for each December day."""
    daily_val = validation.groupby("date")["market_index"].mean()
    return {
        "A same-day average from validation.csv": dec["date"].map(daily_val),
        "B one value: December average from validation.csv": pd.Series(
            validation.loc[validation["date"].dt.month == 12, "market_index"].mean(), index=dec.index),
        "C one value: training median": pd.Series(labelled["market_index"].median(), index=dec.index),
    }


if __name__ == "__main__":
    labelled = load("data/train_test.csv")
    validation = load("data/validation.csv")
    dec = load("data/december_chart_inputs.csv")
    coords = city_coordinates(labelled, validation)
    dec = add_coordinates(dec, coords)
    print("Coordinates used:", coords.loc[["Lexington", "Fort Wayne"]].to_dict("index"))

    results = {}
    for name, mi in market_index_options(dec, labelled, validation).items():
        pred = train_and_predict(labelled, dec.assign(market_index=mi.to_numpy()))
        results[name] = pred
        print(f"\n{name}\n  market_index range {mi.min():.3f}-{mi.max():.3f}"
              f"\n  predicted ${pred.min():.0f}-${pred.max():.0f}, mean ${pred.mean():.0f},"
              f" biggest day-to-day jump ${np.abs(np.diff(pred)).max():.0f}")
    out = pd.DataFrame(results, index=dec["date"].dt.strftime("%m-%d")).round(0)
    Path("report").mkdir(exist_ok=True)
    out.to_csv("report/december_options.csv")
    print("\n", out.to_string())
