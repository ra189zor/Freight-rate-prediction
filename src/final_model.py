from clean import Cleaner
from models import experiments, fit_predict_factory

CHOSEN = "T2+R"


def chosen_fit_predict():
    name, _, make, cols, recent = {e[0]: e for e in experiments()}[CHOSEN]
    return fit_predict_factory(make, cols, recent)


def train_and_predict(labelled, new_rows):
    cleaner = Cleaner().fit(labelled)
    clean_train = cleaner.clean_training(labelled)
    clean_new = cleaner.transform(new_rows)
    return chosen_fit_predict()(clean_train, clean_new)
