"""Load the official Bank Marketing sample and reproduce the project split."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).with_name("data") / "bank.csv"
SEED = 42


def load_bank_data():
    return pd.read_csv(DATA_PATH, sep=";")


def split_bank_data(data):
    return train_test_split(data, test_size=0.2, random_state=SEED, stratify=data["y"])


def prepare_features(data):
    features = data.drop(columns=["y", "duration"]).copy()
    # The campaign field includes the recorded call. Use only earlier attempts.
    features["prior_campaign_calls"] = features.pop("campaign") - 1
    # Preserve the distinction between no prior contact and zero elapsed days.
    features["contacted_before"] = features["pdays"].ne(-1).map({True: "yes", False: "no"})
    features["pdays"] = features["pdays"].where(features["pdays"].ne(-1), 0)
    return features
