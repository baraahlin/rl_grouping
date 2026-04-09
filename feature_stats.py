import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import MinMaxScaler

class FeatureStats:
    def __init__(self, eps=1e-8, random_state=42):
        self.eps = eps
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.n_samples_, self.n_features_ = X.shape

        # 1) relevance
        mi = mutual_info_classif(
            X, y, discrete_features='auto', random_state=self.random_state
        )
        self.relevance_ = self._minmax(mi)

        # 2) absolute correlation matrix
        corr = np.corrcoef(X, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        abs_corr = np.abs(corr)
        np.fill_diagonal(abs_corr, 0.0)
        self.abs_corr_ = abs_corr

        # 3) imbalance-aware contribution
        classes, counts = np.unique(y, return_counts=True)
        minority_class = classes[np.argmin(counts)]
        majority_class = classes[np.argmax(counts)]

        X_min = X[y == minority_class]
        X_maj = X[y == majority_class]

        mu_min = X_min.mean(axis=0)
        mu_maj = X_maj.mean(axis=0)
        sd_min = X_min.std(axis=0)
        sd_maj = X_maj.std(axis=0)

        pooled = np.sqrt((sd_min ** 2 + sd_maj ** 2) / 2.0) + self.eps
        d = np.abs(mu_min - mu_maj) / pooled

        w_min = len(X_maj) / max(1, len(X_min))
        contrib = d * w_min
        self.class_contrib_ = self._minmax(contrib)

        # 4) feature profile vectors for task compatibility
        self.feature_profiles_ = self.abs_corr_.copy()

        return self

    def _minmax(self, arr):
        arr = np.asarray(arr).reshape(-1, 1)
        scaled = MinMaxScaler().fit_transform(arr).ravel()
        return scaled