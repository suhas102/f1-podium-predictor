"""
Trains and evaluates classifiers to answer the research question: can
pre-race and qualifying data predict whether a driver finishes on the
podium?

Compares Logistic Regression (interpretable baseline) against Random
Forest and Gradient Boosting (capture non-linear interactions, e.g.
"strong quali position only matters if the car is also reliable this
season"), using a season-based train/test split — NOT a random split —
because randomly shuffling races across the season would let the model
"see the future" (a car's mid-season form leaking into predicting an
earlier race). Training on earlier races and testing on later ones is the
only split that matches how this model would actually be used.

Usage:
    python train_model.py --data f1_synthetic_race_data.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLUMNS, TARGET_COLUMN


@dataclass
class ModelResult:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    report: str
    feature_importance: dict[str, float] | None = None


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df


def season_based_split(df: pd.DataFrame, test_seasons: list[int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on earlier season(s), test on the most recent — avoids the
    look-ahead bias a random split would introduce (see module docstring)."""
    seasons = sorted(df["season"].unique())
    if test_seasons is None:
        test_seasons = [seasons[-1]]
    train_df = df[~df["season"].isin(test_seasons)]
    test_df = df[df["season"].isin(test_seasons)]
    if train_df.empty or test_df.empty:
        raise ValueError("Season-based split produced an empty train or test set — check `seasons` in the data.")
    return train_df, test_df


def evaluate_model(name: str, model, X_train, y_train, X_test, y_test, feature_names: list[str]) -> ModelResult:
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else preds

    importance = None
    if hasattr(model, "feature_importances_"):
        importance = dict(zip(feature_names, model.feature_importances_))
    elif hasattr(model, "coef_"):
        importance = dict(zip(feature_names, model.coef_[0]))

    return ModelResult(
        name=name,
        accuracy=accuracy_score(y_test, preds),
        precision=precision_score(y_test, preds, zero_division=0),
        recall=recall_score(y_test, preds, zero_division=0),
        f1=f1_score(y_test, preds, zero_division=0),
        roc_auc=roc_auc_score(y_test, probs) if len(set(y_test)) > 1 else float("nan"),
        report=classification_report(y_test, preds, zero_division=0),
        feature_importance=importance,
    )


def run(data_path: str, test_seasons: list[int] | None = None) -> list[ModelResult]:
    df = load_dataset(data_path)
    train_df, test_df = season_based_split(df, test_seasons)

    X_train_raw, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test_raw, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=42),
    }

    results = []
    for name, model in models.items():
        # Tree ensembles don't need scaling, but using the same scaled
        # input everywhere keeps the comparison simple and doesn't hurt them.
        result = evaluate_model(name, model, X_train, y_train, X_test, y_test, FEATURE_COLUMNS)
        results.append(result)
    return results


def print_results(results: list[ModelResult], train_seasons, test_seasons) -> None:
    train_seasons = [int(s) for s in train_seasons]
    test_seasons = [int(s) for s in test_seasons]
    print(f"Train seasons: {train_seasons}  |  Test season(s): {test_seasons}\n")
    for r in results:
        print(f"=== {r.name} ===")
        print(f"Accuracy:  {r.accuracy:.3f}")
        print(f"Precision: {r.precision:.3f}  (of predicted podiums, how many were real)")
        print(f"Recall:    {r.recall:.3f}  (of real podiums, how many were caught)")
        print(f"F1:        {r.f1:.3f}")
        print(f"ROC-AUC:   {r.roc_auc:.3f}")
        if r.feature_importance:
            top = sorted(r.feature_importance.items(), key=lambda kv: -abs(kv[1]))[:5]
            print("Top features:", ", ".join(f"{k} ({v:.3f})" for k, v in top))
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="f1_synthetic_race_data.csv")
    parser.add_argument("--test-seasons", type=int, nargs="+", default=None)
    args = parser.parse_args()

    df = load_dataset(args.data)
    all_seasons = sorted(df["season"].unique())
    test_seasons = args.test_seasons or [all_seasons[-1]]
    train_seasons = [s for s in all_seasons if s not in test_seasons]

    results = run(args.data, test_seasons)
    print_results(results, train_seasons, test_seasons)
