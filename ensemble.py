import pickle
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version

if tuple(int(part) for part in sklearn_version.split(".")[:2]) < (1, 1):
    raise RuntimeError("Staged training requires scikit-learn>=1.1.3. "
                       "Run: python -m pip install -r requirements.txt")

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


META_LOGISTIC_SETTINGS = {
    "penalty": "l2", "C": 0.05, "solver": "lbfgs", "max_iter": 1000,
    "class_weight": "balanced",
}


FUSION_SETTINGS = {
    "method": "record_entropy_softmax", "temperature": 1.0,
    "entropy_log_base": "natural", "weight_order": ["mean", "meta"],
}


def probability_matrix(values, name):
    probabilities = np.asarray(values, dtype=np.float64)
    if (probabilities.ndim != 2 or probabilities.shape[1] != 2 or not len(probabilities)
            or not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or np.any(probabilities > 1) or not np.allclose(probabilities.sum(1), 1, atol=1e-5)):
        raise ValueError(name + " requires normalized HC/PD probabilities, shape (N, 2)")
    return probabilities / probabilities.sum(1, keepdims=True)


def entropy_weighted_fusion(mean_probabilities, meta_probabilities):
    mean = probability_matrix(mean_probabilities, "Mean path")
    meta = probability_matrix(meta_probabilities, "Meta path")
    if mean.shape != meta.shape:
        raise ValueError("Mean and Meta probability shapes must match")
    tiny = np.finfo(np.float64).tiny
    entropies = np.column_stack([
        -(probabilities * np.log(np.maximum(probabilities, tiny))).sum(1)
        for probabilities in (mean, meta)])
    scores = -entropies
    scores -= scores.max(1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(1, keepdims=True)
    weights[:, 1] = 1 - weights[:, 0]
    combined = weights[:, :1] * mean + weights[:, 1:] * meta
    return combined, weights, entropies


def validate_saved_fusion(saved):
    if saved.get("ensemble_mode") == "combined" and saved.get("probability_fusion") != FUSION_SETTINGS:
        raise ValueError("Saved threshold was not selected for the current entropy-weighted fusion. "
                         "Re-evaluate the inner validation subset and save its new threshold before testing; "
                         "do not reuse an equal-weight-fusion threshold.")


class StagedEnsemble:
    def __init__(self, feature_dim=18, seed=42):
        self.feature_dim = feature_dim
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("logistic", LogisticRegression(random_state=seed, **META_LOGISTIC_SETTINGS))])

    def _features(self, features):
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.feature_dim or len(x) == 0:
            raise ValueError("Meta features must have shape (N, {})".format(self.feature_dim))
        if not np.isfinite(x).all():
            raise ValueError("Meta features must be finite")
        return x

    def fit(self, features, labels):
        x = self._features(features)
        y = np.asarray(labels)
        if y.shape != (len(x),) or set(y.tolist()) != {0, 1}:
            raise ValueError("Meta training requires aligned binary labels, including both classes")
        self.pipeline.fit(x, y)
        return self

    def predict_paths(self, features, mean_probabilities):
        x = self._features(features)
        check_is_fitted(self.pipeline.named_steps["logistic"], "coef_")
        mean = probability_matrix(mean_probabilities, "Mean path")
        if mean.shape[0] != len(x):
            raise ValueError("Mean probabilities must match the Meta feature record count")
        logistic = self.pipeline.named_steps["logistic"]
        if not np.array_equal(logistic.classes_, [0, 1]):
            raise ValueError("Expected class order [HC=0, PD=1]")
        meta = probability_matrix(self.pipeline.predict_proba(x), "Meta path")
        combined, _, _ = entropy_weighted_fusion(mean, meta)
        return {"mean": mean, "meta": meta, "combined": combined}

    @property
    def parameter_count(self):
        check_is_fitted(self.pipeline.named_steps["logistic"], "coef_")
        estimator = self.pipeline.named_steps["logistic"]
        return int(estimator.coef_.size + estimator.intercept_.size)

    def save(self, path):
        with Path(path).open("wb") as stream:
            pickle.dump(self, stream, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path):
        with Path(path).open("rb") as stream:
            model = pickle.load(stream)
        if not isinstance(model, StagedEnsemble):
            raise ValueError("Expected a staged ensemble artifact")
        return model
