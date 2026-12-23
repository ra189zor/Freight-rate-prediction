"""Stage 2: data cleaning.

Choices (agreed):
  1A  Remove wrong prices from the LEARNING data only: price per mile under 0.5x
      or over 2x the usual price per mile for the same truck type and distance band.
  2B  Negative weight -> treated as missing.
  3A  Missing weight -> median weight learned from the training data.
  4A  Missing market_index -> average market_index of other loads on the same day
      (inputs only, never prices). If a day has none, use the training median.
  5A  quote_signal is never used as a feature (it leaks the price).

Every value used to fill or filter is learned in fit() from training rows only,
so it can be fitted again inside each time-based fold.
"""
import pandas as pd

DISTANCE_BANDS = [0, 250, 500, 1000, 1500, 2000, 10_000]
LOW, HIGH = 0.5, 2.0  # limits for "wrong price", as a multiple of the usual price per mile


def load(path):
    return pd.read_csv(path, parse_dates=["date"])


def distance_band(distance):
    return pd.cut(distance, DISTANCE_BANDS)


class Cleaner:
    def fit(self, train):
        """Learn the fill values and the usual price per mile from training rows."""
        weight = train["weight"].where(train["weight"] > 0)  # negative counts as missing
        self.weight_median = weight.median()
        self.market_index_median = train["market_index"].median()

        rate_per_mile = train["posted_rate"] / train["distance"]
        self.usual_rate_per_mile = rate_per_mile.groupby(
            [train["equipment"], distance_band(train["distance"])], observed=True).median()
        return self

    def transform(self, df):
        """Fix weight and market_index. Works on any file (training, test or validation)."""
        df = df.copy()

        # 2B + 3A: negative or missing weight -> training median
        df["weight"] = df["weight"].astype(float)
        df["weight_was_bad"] = df["weight"].isna() | (df["weight"] <= 0)
        df.loc[df["weight_was_bad"], "weight"] = self.weight_median

        # 4A: missing market_index -> same-day average, else training median
        if "market_index" in df:
            same_day = df.groupby("date")["market_index"].transform("mean")
            df["market_index"] = df["market_index"].fillna(same_day).fillna(self.market_index_median)
        return df

    def price_ratio(self, train):
        """Price per mile divided by the usual price per mile for similar trips."""
        keys = pd.MultiIndex.from_arrays([train["equipment"], distance_band(train["distance"])])
        usual = self.usual_rate_per_mile.reindex(keys).to_numpy()
        return pd.Series((train["posted_rate"] / train["distance"]).to_numpy() / usual, index=train.index)

    def wrong_price_mask(self, train):
        """True for rows whose price is far from the usual price for similar trips."""
        ratio = self.price_ratio(train)
        return (ratio < LOW) | (ratio > HIGH)

    def clean_training(self, train):
        """Fix inputs and drop wrong prices. Use only on the data the model learns from."""
        keep = ~self.wrong_price_mask(train)
        return self.transform(train[keep])


if __name__ == "__main__":
    # Quick check on the full files
    train = load("data/train_test.csv")
    val = load("data/validation.csv")
    cleaner = Cleaner().fit(train)

    ratio = cleaner.price_ratio(train)
    print("Training rows:", len(train))
    print("  wrong prices removed:", ((ratio < LOW) | (ratio > HIGH)).sum(),
          f"(too low: {(ratio < LOW).sum()}, too high: {(ratio > HIGH).sum()})")
    print("  negative weights:", (train["weight"] < 0).sum(), " missing weights:", train["weight"].isna().sum())
    print("  missing market_index:", train["market_index"].isna().sum())
    print("Fill values learned from training: weight median =", cleaner.weight_median,
          " market_index median =", round(cleaner.market_index_median, 4))

    clean_train = cleaner.clean_training(train)
    clean_val = cleaner.transform(val)
    print("\nAfter cleaning: training rows", len(clean_train), " validation rows", len(clean_val))
    for name, d in [("training", clean_train), ("validation", clean_val)]:
        print(f"  {name}: min weight {d['weight'].min():,.0f}, missing weight {d['weight'].isna().sum()},"
              f" missing market_index {d['market_index'].isna().sum()}, weights filled {d['weight_was_bad'].sum()}")
    rpm = clean_train["posted_rate"] / clean_train["distance"]
    print(f"  training price per mile now ranges ${rpm.min():.2f} to ${rpm.max():.2f}")
    print(f"  training mean price: before ${train.posted_rate.mean():,.0f}, after ${clean_train.posted_rate.mean():,.0f}")
