"""The chosen model (Stage 5, option A = "T2+R"), trained on all labelled data.

Trees on log(price) with: distance (log and 1/distance), weight, pickup/delivery
coordinates, market_index and truck type; predictions are then shifted to the
price level of the last 28 days of training.
"""
from clean import Cleaner
from models import experiments, fit_predict_factory

CHOSEN = "T2+R"


def chosen_fit_predict():
    name, _, make, cols, recent = {e[0]: e for e in experiments()}[CHOSEN]
    return fit_predict_factory(make, cols, recent)


def train_and_predict(labelled, new_rows):
    """Clean with values learned from the labelled data, fit, and predict new_rows."""
    cleaner = Cleaner().fit(labelled)
    clean_train = cleaner.clean_training(labelled)
    clean_new = cleaner.transform(new_rows)
    return chosen_fit_predict()(clean_train, clean_new)
