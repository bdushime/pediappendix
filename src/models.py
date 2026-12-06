"""ModelFactory: builds the four candidate pipelines and their search grids.

Every pipeline has the same front part:
    ClinicalCleaner (fixed rules) -> SimpleImputer(median) [-> StandardScaler] -> model
Because the imputer sits INSIDE the pipeline, GridSearchCV refits the medians on the
training folds only, so the validation fold never leaks into them.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import ClinicalCleaner


class ModelFactory:
    def __init__(self, random_state=42):
        self._random_state = random_state

    def _pipeline(self, model, scale):
        steps = [("clean", ClinicalCleaner()),
                 ("impute", SimpleImputer(strategy="median"))]
        if scale:  # distance- and coefficient-based models need features on the same scale
            steps.append(("scale", StandardScaler()))
        steps.append(("model", model))
        return Pipeline(steps)

    def candidates(self):
        """name -> (pipeline, parameter grid). Grid keys use the 'model__' prefix."""
        rs = self._random_state
        return {
            "Logistic Regression": (
                self._pipeline(LogisticRegression(max_iter=2000), scale=True),
                {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]}),
            "kNN": (
                self._pipeline(KNeighborsClassifier(), scale=True),
                {"model__n_neighbors": [3, 5, 9, 15, 21, 31],
                 "model__weights": ["uniform", "distance"]}),
            "Decision Tree": (
                self._pipeline(DecisionTreeClassifier(random_state=rs), scale=False),
                {"model__max_depth": [2, 3, 4, 5, 7, None], "model__min_samples_leaf": [1, 5, 10, 20],
                 "model__class_weight": [None, "balanced"]}),
            "Random Forest": (
                self._pipeline(RandomForestClassifier(n_estimators=200, random_state=rs), scale=False),
                {"model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 3, 5],
                 "model__class_weight": [None, "balanced"]}),
        }
