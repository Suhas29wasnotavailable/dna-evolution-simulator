"""Survival prediction: an analytical extension of the simulation, not a replacement.

Fitness_Score is excluded from the feature set: Survival_Status is exactly
Fitness_Score >= 55 in this dataset, so including it would only rediscover that rule.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.analysis.dataset_analysis import estimate_effects
from src.utils.data_loader import build_processed_dataset, longest_run

CATEGORICAL = ["Mutation_Type", "Species", "Environment", "Interaction_Type"]
NUMERIC = ["Mutation_Count", "Mutation_Position", "GC_Content", "Critical_Region_Hit",
           "Frac_A", "Frac_T", "Frac_G", "Frac_C", "Longest_Homopolymer"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "Survival_Status"
TEST_FRACTION = 0.25


@dataclass
class MLResult:
    cv_table: pd.DataFrame
    test_table: pd.DataFrame
    best_model: str
    best_params: dict
    confusion: np.ndarray
    importance: pd.Series
    class_balance: dict
    leakage: dict
    transfer: dict | None
    test_size: int
    roc_points: dict
    additive_r2: float


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("numeric", StandardScaler(), NUMERIC),
    ])


def _models(seed: int) -> dict[str, tuple[object, dict]]:
    """Each model with a small grid; the dataset is too small to justify a wide search."""
    return {
        "Baseline (majority class)": (DummyClassifier(strategy="most_frequent"), {}),
        "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced"),
                                {"model__C": [0.1, 1.0, 10.0]}),
        "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=seed),
                          {"model__max_depth": [3, 5, None]}),
        "Random Forest": (RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed),
                          {"model__max_depth": [4, None]}),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=seed),
                              {"model__n_estimators": [100, 200], "model__max_depth": [2, 3]}),
    }


def _test_metrics(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    predicted = pipeline.predict(X)
    scores = pipeline.predict_proba(X)[:, 1]
    return {
        "Accuracy": accuracy_score(y, predicted), "Precision": precision_score(y, predicted, zero_division=0),
        "Recall": recall_score(y, predicted, zero_division=0), "F1": f1_score(y, predicted, zero_division=0),
        "ROC_AUC": roc_auc_score(y, scores),
    }


def _transfer_test(history: pd.DataFrame, data: pd.DataFrame, best: Pipeline) -> dict | None:
    """Train on the first simulated generations and score on the dataset (never trained on)."""
    early = history[history["Generation"] <= 5]
    if early.empty or early[TARGET].nunique() < 2:
        return None
    processed = early.copy()
    sequence = processed["DNA_Sequence"]
    for base in "ATGC":
        processed[f"Frac_{base}"] = sequence.str.count(base) / sequence.str.len()
    processed["Longest_Homopolymer"] = sequence.map(longest_run)
    model = clone(best).fit(processed[FEATURES], processed[TARGET])
    return {"train_rows": len(processed), **_test_metrics(model, data[FEATURES], data[TARGET])}


def run_ml_analysis(frame: pd.DataFrame, seed: int = 42, history: pd.DataFrame | None = None) -> MLResult:
    data = build_processed_dataset(frame)
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_FRACTION, stratify=y, random_state=seed)

    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=seed)
    fitted: dict[str, Pipeline] = {}
    cv_rows, test_rows = [], []
    for name, (estimator, grid) in _models(seed).items():
        pipeline = Pipeline([("prep", _preprocessor()), ("model", estimator)])
        searcher = GridSearchCV(pipeline, grid, cv=inner, scoring="roc_auc", n_jobs=-1) if grid else pipeline
        # Tuning happens inside each outer fold, so the CV estimate is not optimistically biased.
        scores = cross_validate(searcher, X_train, y_train, cv=outer, n_jobs=-1,
                                scoring=["accuracy", "f1", "roc_auc"])
        cv_rows.append({"Model": name, "CV_Accuracy": scores["test_accuracy"].mean(),
                        "CV_F1": scores["test_f1"].mean(), "CV_ROC_AUC": scores["test_roc_auc"].mean(),
                        "CV_ROC_AUC_SD": scores["test_roc_auc"].std()})
        searcher.fit(X_train, y_train)
        fitted[name] = searcher.best_estimator_ if grid else searcher
        test_rows.append({"Model": name, **_test_metrics(fitted[name], X_test, y_test)})

    cv_table = pd.DataFrame(cv_rows).sort_values("CV_ROC_AUC", ascending=False).reset_index(drop=True)
    test_table = pd.DataFrame(test_rows).set_index("Model").loc[cv_table["Model"]].reset_index()
    best_name = cv_table.loc[cv_table["Model"] != "Baseline (majority class)", "Model"].iloc[0]
    best = fitted[best_name]

    importance = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                        n_repeats=20, random_state=seed)
    leakage_tree = DecisionTreeClassifier(max_depth=1, random_state=seed)
    leakage_tree.fit(data[["Fitness_Score"]], y)
    fpr, tpr, _ = roc_curve(y_test, best.predict_proba(X_test)[:, 1])
    return MLResult(
        cv_table=cv_table, test_table=test_table, best_model=best_name,
        best_params={k.replace("model__", ""): v for k, v in best.get_params().items()
                     if k in _models(seed)[best_name][1]},
        confusion=confusion_matrix(y_test, best.predict(X_test)),
        importance=pd.Series(importance.importances_mean, index=FEATURES).sort_values(ascending=False),
        class_balance={"survived": int(y.sum()), "not_survived": int((1 - y).sum()),
                       "survived_pct": float(y.mean() * 100)},
        leakage={"accuracy_fitness_only": float(leakage_tree.score(data[["Fitness_Score"]], y)),
                 "split_at": float(leakage_tree.tree_.threshold[0])},
        transfer=_transfer_test(history, data, best) if history is not None and not history.empty else None,
        test_size=len(y_test), roc_points={"fpr": fpr, "tpr": tpr},
        additive_r2=estimate_effects(frame)[1],
    )
