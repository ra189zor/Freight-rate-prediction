"""Stage 6: behaviour check on MADE-UP trips (Jan-Mar 2026).

There are no real prices for these trips, so this is NOT an accuracy test.
It only checks that the model behaves sensibly.
Assumption: market_index for 2026 is unknown, so each day gets the average
market_index for its weekday from Nov-Dec 2025 (validation.csv).
"""
import numpy as np
import pandas as pd

from clean import Cleaner, load
from december import add_coordinates, city_coordinates
from final_model import chosen_fit_predict


def make_trip(**kw):
    base = dict(pickup="Lexington", delivery="Fort Wayne", distance=360.0, equipment="Dry Van",
                weight=32000.0, date=pd.Timestamp("2026-01-15"))
    base.update(kw)
    return base


if __name__ == "__main__":
    labelled = load("data/train_test.csv")
    validation = load("data/validation.csv")
    coords = city_coordinates(labelled, validation)
    weekday_mi = validation.groupby(validation["date"].dt.dayofweek)["market_index"].mean()

    # Train once, then predict any made-up table
    cleaner = Cleaner().fit(labelled)
    clean_train = cleaner.clean_training(labelled)
    fit_predict = chosen_fit_predict()

    def predict(rows):
        df = add_coordinates(pd.DataFrame(rows), coords)
        df["market_index"] = df["date"].dt.dayofweek.map(weekday_mi)
        return np.asarray(fit_predict(clean_train, cleaner.transform(df)))

    # 1. Same trip every day, Jan-Mar 2026
    days = pd.date_range("2026-01-01", "2026-03-31")
    p = predict([make_trip(date=d) for d in days])
    monthly = pd.Series(p, index=days).groupby(days.month).mean()
    print("1. Lexington -> Fort Wayne, 360 mi, Dry Van, every day Jan-Mar 2026")
    print(f"   range ${p.min():.0f}-${p.max():.0f}; monthly mean Jan ${monthly[1]:.0f}, Feb ${monthly[2]:.0f}, Mar ${monthly[3]:.0f}")

    # 2. Distance: price should go up, price per mile should go down
    dists = [100, 250, 500, 1000, 1500, 2000, 2500, 3000]
    p = predict([make_trip(distance=float(d)) for d in dists])
    print("\n2. Distance (same cities and day, only distance changes)")
    for d, v in zip(dists, p):
        print(f"   {d:5d} mi -> ${v:6.0f}  (${v / d:.2f}/mile)")
    print("   price always rises with distance:", bool(np.all(np.diff(p) > 0)))

    # 3. Truck type
    p = predict([make_trip(equipment=e) for e in ["Dry Van", "Flatbed", "Reefer"]])
    print("\n3. Truck type: Dry Van ${:.0f}, Flatbed ${:.0f}, Reefer ${:.0f}".format(*p))

    # 4. Weight
    weights = [5000, 15000, 25000, 32000, 40000, 47500]
    p = predict([make_trip(weight=float(w)) for w in weights])
    print("\n4. Weight:", ", ".join(f"{w:,} lb ${v:.0f}" for w, v in zip(weights, p)))

    # 5. A city never seen in the labelled data (it exists in validation.csv with coordinates)
    p = predict([make_trip(pickup="Chicago", distance=160.0), make_trip(pickup="Chicago", delivery="Lexington", distance=370.0)])
    print(f"\n5. New city: Chicago -> Fort Wayne (160 mi) ${p[0]:.0f}; Chicago -> Lexington (370 mi) ${p[1]:.0f}")
