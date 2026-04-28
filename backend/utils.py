import joblib
import pickle
import json


def load_joblib(path: str):
    return joblib.load(path)


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)