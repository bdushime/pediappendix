"""Evaluator: scores, threshold choice, the Alvarado baseline and bootstrap intervals."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)


class Evaluator:
    def __init__(self, min_recall=0.80, random_state=42):
        self.min_recall = min_recall
        self._random_state = random_state

    @staticmethod
    def scores(y_true, y_pred, y_score):
        return {"f1": f1_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "accuracy": accuracy_score(y_true, y_pred),
                "roc_auc": roc_auc_score(y_true, y_score)}

    @staticmethod
    def confusion_table(y_true, y_pred):
        """2x2 table of counts: rows = what really happened, columns = what was predicted."""
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        return pd.DataFrame(cm, index=["actual conservative", "actual surgery"],
                            columns=["predicted conservative", "predicted surgery"])

    @staticmethod
    def alvarado_rule(X, cutoff=7):
        """Baseline: surgery if Alvarado_Score >= 7. A missing score counts as 'no surgery'."""
        score = pd.to_numeric(X["Alvarado_Score"], errors="coerce")
        return (score >= cutoff).astype(int), score.fillna(0)

    def choose_threshold(self, y_true, proba):
        """Best F1 among thresholds whose recall is at least min_recall (training data only).
        If none reaches it, take the threshold with the highest recall."""
        rows = []
        for t in np.arange(0.20, 0.71, 0.05):
            pred = (proba >= t).astype(int)
            rows.append({"threshold": round(float(t), 2),
                         "f1": f1_score(y_true, pred, zero_division=0),
                         "recall": recall_score(y_true, pred, zero_division=0)})
        table = pd.DataFrame(rows)
        ok = table[table["recall"] >= self.min_recall]
        best = ok.loc[ok["f1"].idxmax()] if len(ok) else table.loc[table["recall"].idxmax()]
        return float(best["threshold"]), table

    def bootstrap(self, y_true, model_pred, baseline_pred, n=2000):
        """95% intervals for model F1, model recall and the F1 gain over the baseline."""
        y_true, model_pred, baseline_pred = map(np.asarray, (y_true, model_pred, baseline_pred))
        rng = np.random.default_rng(self._random_state)
        rows = []
        for _ in range(n):
            idx = rng.integers(0, len(y_true), len(y_true))
            m_f1 = f1_score(y_true[idx], model_pred[idx], zero_division=0)
            b_f1 = f1_score(y_true[idx], baseline_pred[idx], zero_division=0)
            rows.append({"model_f1": m_f1,
                         "model_recall": recall_score(y_true[idx], model_pred[idx], zero_division=0),
                         "f1_gain_over_alvarado": m_f1 - b_f1})
        ci = pd.DataFrame(rows).quantile([0.025, 0.975]).T
        ci.columns = ["lower_95", "upper_95"]
        return ci
