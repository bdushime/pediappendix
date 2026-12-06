"""PediAppendixProject: runs the whole project from raw file to saved model.

Composition: this class OWNS a DataLoader, a DataValidator, a Preprocessor, a ModelFactory
and an Evaluator, and calls them in order. Each one can be changed or tested on its own.
"""
import os
from datetime import datetime

import joblib
import pandas as pd
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)

from src.data_loader import DataLoader
from src.evaluation import Evaluator
from src.models import ModelFactory
from src.preprocessing import MODEL_FEATURES, Preprocessor
from src.validator import DataValidator

MODEL_VERSION = "1.0.0"
SCORING = ["f1", "recall", "precision", "roc_auc", "accuracy"]


class PediAppendixProject:
    def __init__(self, data_path="data/raw/pediatric_appendicitis.csv",
                 model_path="models/final_model.joblib", output_dir="data/processed",
                 random_state=42, test_size=0.2):
        self.loader = DataLoader(data_path)
        self.validator = DataValidator()
        self.preprocessor = Preprocessor()
        self.factory = ModelFactory(random_state)
        self.evaluator = Evaluator(min_recall=0.80, random_state=random_state)
        self.model_path = model_path
        self.output_dir = output_dir
        self.random_state = random_state
        self.test_size = test_size
        self.cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    # 1. Load and validate ---------------------------------------------------------
    def load_and_validate(self):
        report = self.validator.validate(self.loader.read_rows())   # core Python
        self.validator.print_report(report)
        return self.loader.read_dataframe(), report                 # pandas for modelling

    # 2. Split ----------------------------------------------------------------------
    def split(self, df):
        X, y = self.preprocessor.split_features_target(df)
        return train_test_split(X, y, test_size=self.test_size,
                                random_state=self.random_state, stratify=y)

    # 3. Tune every model with 5-fold CV on the training set ------------------------
    def tune(self, X_train, y_train):
        best, rows = {}, []
        for name, (pipe, grid) in self.factory.candidates().items():
            search = GridSearchCV(pipe, grid, cv=self.cv, scoring="f1", n_jobs=1)
            search.fit(X_train, y_train)
            res = cross_validate(search.best_estimator_, X_train, y_train, cv=self.cv,
                                 scoring=SCORING)
            row = {"model": name, **{m: res["test_" + m].mean() for m in SCORING},
                   **{m + "_std": res["test_" + m].std() for m in SCORING},
                   "best_params": search.best_params_}
            rows.append(row)
            best[name] = search.best_estimator_
            print(f"{name:20s} CV F1={row['f1']:.3f}±{row['f1_std']:.3f} "
                  f"recall={row['recall']:.3f}±{row['recall_std']:.3f} "
                  f"ROC-AUC={row['roc_auc']:.3f}±{row['roc_auc_std']:.3f} {search.best_params_}")
        table = pd.DataFrame(rows).set_index("model").sort_values("f1", ascending=False)
        return best, table

    def select_model(self, cv_table):
        """Same two goals as the success criterion: among models whose CV recall is at least
        80%, take the highest CV F1. If no model reaches 80% recall, take the highest CV F1."""
        ok = cv_table[cv_table["recall"] >= self.evaluator.min_recall]
        pool = ok if len(ok) else cv_table
        return pool["f1"].idxmax()

    # 4. Whole run --------------------------------------------------------------------
    def run(self):
        df, report = self.load_and_validate()
        X_train, X_test, y_train, y_test = self.split(df)
        print(f"Train: {len(X_train)} children | Test: {len(X_test)} children")

        best_models, cv_table = self.tune(X_train, y_train)
        best_name = self.select_model(cv_table)
        final_model = best_models[best_name]

        # Threshold from out-of-fold training predictions (the test set is not used)
        oof_proba = cross_val_predict(final_model, X_train, y_train, cv=self.cv,
                                      method="predict_proba")[:, 1]
        threshold, _ = self.evaluator.choose_threshold(y_train, oof_proba)

        # Final test, used once
        final_model.fit(X_train, y_train)
        test_proba = final_model.predict_proba(X_test)[:, 1]
        test_pred = (test_proba >= threshold).astype(int)
        alv_pred, alv_score = self.evaluator.alvarado_rule(X_test)
        test_table = pd.DataFrame({
            best_name: self.evaluator.scores(y_test, test_pred, test_proba),
            "Alvarado rule": self.evaluator.scores(y_test, alv_pred, alv_score)}).T
        ci = self.evaluator.bootstrap(y_test, test_pred, alv_pred)

        print(f"\nBest model: {best_name} | threshold: {threshold}")
        print(test_table.round(3))
        for label, pred in [(best_name, test_pred), ("Alvarado rule", alv_pred)]:
            print(f"\nConfusion matrix, {label} (test set, {len(y_test)} children):")
            print(self.evaluator.confusion_table(y_test, pred))
        print(ci.round(3))
        success = (test_table.loc[best_name, "f1"] > test_table.loc["Alvarado rule", "f1"]
                   and test_table.loc[best_name, "recall"] >= 0.80)
        print("Success criterion met:", success)

        metadata = {
            "model_name": best_name,
            "version": MODEL_VERSION,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "threshold": threshold,
            "cv_f1": round(float(cv_table.loc[best_name, "f1"]), 3),
            "cv_recall": round(float(cv_table.loc[best_name, "recall"]), 3),
            "test_f1": round(float(test_table.loc[best_name, "f1"]), 3),
            "test_recall": round(float(test_table.loc[best_name, "recall"]), 3),
            "best_params": cv_table.loc[best_name, "best_params"],
            "n_train": len(X_train),
            "raw_features": self.preprocessor.features,
            "model_features": MODEL_FEATURES,
        }
        self.save(final_model, metadata)
        self._save_tables(cv_table, test_table, ci)
        return final_model, metadata

    # 5. Save ---------------------------------------------------------------------------
    def save(self, model, metadata):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump({"pipeline": model, "metadata": metadata}, self.model_path)
        print(f"Saved to {self.model_path}")

    def _save_tables(self, cv_table, test_table, ci):
        os.makedirs(self.output_dir, exist_ok=True)
        cv_table.to_csv(os.path.join(self.output_dir, "cv_results.csv"))
        test_table.to_csv(os.path.join(self.output_dir, "test_results.csv"))
        ci.to_csv(os.path.join(self.output_dir, "bootstrap_ci.csv"))
