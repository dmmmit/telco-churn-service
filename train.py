"""Обучение модели и создание двух версий с разными порогами."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SOURCE = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract", "InternetService", "TechSupport", "PaymentMethod", "PaperlessBilling"]
FIELDS = NUMERIC + CATEGORICAL
SEED = 42


def read_data(path):
    frame = pd.read_csv(path, dtype={"customerID": str})
    frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    frame = frame.drop_duplicates()
    if frame["customerID"].isna().any() or frame["customerID"].duplicated().any():
        raise ValueError("В исходных данных повторяется или отсутствует идентификатор клиента")
    if set(frame["Churn"]) != {"Yes", "No"}:
        raise ValueError("В столбце Churn допустимы только Yes и No и должны присутствовать оба класса")
    return frame.reset_index(drop=True)


def split_data(frame):
    target = frame["Churn"].eq("Yes").astype(int)
    train, remaining = train_test_split(frame.index, test_size=0.4, stratify=target, random_state=SEED)
    val, test = train_test_split(remaining, test_size=0.5, stratify=target.loc[remaining], random_state=SEED)
    return target, {"train": train, "validation": val, "test": test}


def make_pipeline():
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    encoder = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prepare", encoder), ("classify", LogisticRegression(max_iter=1000, random_state=SEED))])


def measure(y, scores, threshold):
    classes = np.asarray(scores) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, classes, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, classes, zero_division=0)),
        "recall": float(recall_score(y, classes, zero_division=0)),
        "f1": float(f1_score(y, classes, zero_division=0)),
        "average_precision": float(average_precision_score(y, scores)),
        "flagged_share": float(classes.mean()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def experiment(frame):
    target, split = split_data(frame)
    train = split["train"]
    val = split["validation"]
    metrics = {}
    for part in ("validation", "test"):
        idx = split[part]
        x, y = frame.loc[idx, FIELDS], target.loc[idx]
        rule = (x["Contract"].eq("Month-to-month") & x["tenure"].le(12)).astype(float)
        metrics[part] = {
            "majority": measure(y, np.zeros(len(x)), 0.5),
            "rule": measure(y, rule, 0.5),
        }

    pipe = make_pipeline().fit(frame.loc[train, FIELDS], target.loc[train])
    valid_scores = pipe.predict_proba(frame.loc[val, FIELDS])[:, 1]
    sweep = [measure(target.loc[val], valid_scores, round(t, 2)) for t in np.arange(0.10, 0.81, 0.01)]
    feasible = [m for m in sweep if m["flagged_share"] <= 0.30 and m["precision"] >= 0.55]
    if not feasible:
        raise ValueError("На проверочной части нет порога в пределах заданных условий")
    chosen = max(feasible, key=lambda m: (m["recall"], m["precision"], m["threshold"]))
    for part in ("validation", "test"):
        idx = split[part]
        scores = pipe.predict_proba(frame.loc[idx, FIELDS])[:, 1]
        metrics[part]["default"] = measure(target.loc[idx], scores, 0.5)
        metrics[part]["selected"] = measure(target.loc[idx], scores, chosen["threshold"])
    sizes = {k: {"rows": len(v), "positive": int(target.loc[v].sum())} for k, v in split.items()}
    return pipe, split, sizes, metrics, sweep


def put_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export_versions(frame, data_path, output):
    pipe, split, sizes, metrics, sweep = experiment(frame)
    holdout = frame.loc[split["test"], FIELDS]
    scores = pipe.predict_proba(holdout)[:, 1]
    chosen = metrics["validation"]["selected"]["threshold"]
    varying = np.flatnonzero((scores >= 0.5) != (scores >= chosen))
    sample_indexes = ([int(varying[0])] if varying.size else []) + [
        int(np.argmin(abs(scores - q))) for q in (0.03, 0.20, 0.62, 0.85)
    ]
    if len(set(sample_indexes)) < 5:
        sample_indexes = list(dict.fromkeys(sample_indexes + list(range(len(holdout)))))[:5]
    for version, key in [("1.0.0", "default"), ("1.1.0", "selected")]:
        directory = output / version
        directory.mkdir(parents=True, exist_ok=True)
        threshold = metrics["validation"][key]["threshold"]
        joblib.dump(pipe, directory / "pipeline.joblib", compress=3)
        meta = {
            "model_version": version, "algorithm": "logistic_regression",
            "threshold": threshold, "features": FIELDS, "seed": SEED,
            "source": SOURCE, "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            "sklearn_version": sklearn.__version__, "splits": sizes,
            "validation": metrics["validation"][key], "test": metrics["test"][key],
        }
        put_json(directory / "meta.json", meta)
        etalon = []
        for i in sample_indexes:
            x = holdout.iloc[[i]].to_json(orient="records", double_precision=15)
            etalon.append({"request": json.loads(x)[0], "probability": float(scores[i]),
                           "prediction": int(scores[i] >= threshold)})
        put_json(directory / "etalon.json", etalon)
    put_json(output / "experiment.json", {"splits": sizes, "metrics": metrics})
    pd.DataFrame(sweep).to_csv(output / "thresholds.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/Telco-Customer-Churn.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    export_versions(read_data(args.data), args.data, args.out)


if __name__ == "__main__":
    main()
