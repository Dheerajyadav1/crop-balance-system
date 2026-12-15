"""A transparent MAE-oriented historical crop baseline."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted


class CropMedianRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, crop_count):
        self.crop_count = crop_count

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if self.crop_count < 1 or self.crop_count > X.shape[1]:
            raise ValueError("Invalid crop encoding width")
        self.n_features_in_ = X.shape[1]
        groups = X[:, :self.crop_count].argmax(axis=1)
        self.medians_ = np.array([np.median(y[groups == crop]) for crop in range(self.crop_count)])
        if not np.isfinite(self.medians_).all():
            raise ValueError("Every encoded crop must have training observations")
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = np.asarray(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count differs from training")
        return self.medians_[X[:, :self.crop_count].argmax(axis=1)]
