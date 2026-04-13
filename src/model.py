import numpy as np
import joblib
from sklearn.base import clone


class TLearner:
    def __init__(self, base_model):
        self.model_t = clone(base_model)
        self.model_c = clone(base_model)

    def fit(self, X, y, treatment):
        mask = treatment == 1
        self.model_t.fit(X[mask],  y[mask])
        self.model_c.fit(X[~mask], y[~mask])
        return self

    def predict_ite(self, X):
        return self.model_t.predict(X) - self.model_c.predict(X)

    def save(self, path): joblib.dump(self, path)

    @staticmethod
    def load(path): return joblib.load(path)


class SLearner:
    def __init__(self, base_model):
        self.model = clone(base_model)

    def fit(self, X, y, treatment):
        X_aug = np.column_stack([X, treatment])
        self.model.fit(X_aug, y)
        return self

    def predict_ite(self, X):
        n = len(X)
        return (self.model.predict(np.column_stack([X, np.ones(n)])) -
                self.model.predict(np.column_stack([X, np.zeros(n)])))

    def save(self, path): joblib.dump(self, path)

    @staticmethod
    def load(path): return joblib.load(path)
