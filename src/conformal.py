import numpy as np
import joblib


def pseudo_ite(y, treatment):
    """Modified outcome: treated → +y, control → -y."""
    return np.where(treatment == 1, y, -y)


class ConformalUplift:
    def __init__(self, uplift_model, alpha=0.10):
        self.model = uplift_model
        self.alpha = alpha
        self.q_hat = None

    def fit(self, X_calib, y_calib, t_calib):
        ite_pred   = self.model.predict_ite(X_calib)
        scores     = np.abs(pseudo_ite(y_calib, t_calib) - ite_pred)
        n          = len(scores)
        level      = min(np.ceil((n + 1) * (1 - self.alpha)) / n, 1.0)
        self.q_hat = float(np.quantile(scores, level))
        return self

    def predict_interval(self, X):
        ite = self.model.predict_ite(X)
        return ite - self.q_hat, ite + self.q_hat

    def save(self, path): joblib.dump({"q_hat": self.q_hat, "alpha": self.alpha}, path)

    @staticmethod
    def load(path): return joblib.load(path)
