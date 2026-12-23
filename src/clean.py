import pandas as pd

DISTANCE_BANDS = [0, 250, 500, 1000, 1500, 2000, 10_000]
LOW, HIGH = 0.5, 2.0


def load(path):
    return pd.read_csv(path, parse_dates=["date"])


def distance_band(distance):
    return pd.cut(distance, DISTANCE_BANDS)


class Cleaner:
    def fit(self, train):
        weight = train["weight"].where(train["weight"] > 0)
        self.weight_median = weight.median()
        self.market_index_median = train["market_index"].median()

        rate_per_mile = train["posted_rate"] / train["distance"]
        self.usual_rate_per_mile = rate_per_mile.groupby(
            [train["equipment"], distance_band(train["distance"])], observed=True).median()
        return self

    def transform(self, df):
        df = df.copy()

        df["weight"] = df["weight"].astype(float)
        df["weight_was_bad"] = df["weight"].isna() | (df["weight"] <= 0)
        df.loc[df["weight_was_bad"], "weight"] = self.weight_median

        if "market_index" in df:
            same_day = df.groupby("date")["market_index"].transform("mean")
            df["market_index"] = df["market_index"].fillna(same_day).fillna(self.market_index_median)
        return df

    def price_ratio(self, train):
        keys = pd.MultiIndex.from_arrays([train["equipment"], distance_band(train["distance"])])
        usual = self.usual_rate_per_mile.reindex(keys).to_numpy()
        return pd.Series((train["posted_rate"] / train["distance"]).to_numpy() / usual, index=train.index)

    def wrong_price_mask(self, train):
        ratio = self.price_ratio(train)
        return (ratio < LOW) | (ratio > HIGH)

    def clean_training(self, train):
        keep = ~self.wrong_price_mask(train)
        return self.transform(train[keep])


if __name__ == "__main__":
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
