"""Construct estimators with scaling inside each cross-validation fold."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_models(random_state):
    classifiers = {
        "svm": SVC(class_weight="balanced"),
        "random_forest": RandomForestClassifier(random_state=random_state, class_weight="balanced", n_jobs=1),
        "knn": KNeighborsClassifier(),
    }
    return {
        name: Pipeline([("scaler", StandardScaler()), ("classifier", estimator)])
        for name, estimator in classifiers.items()
    }
