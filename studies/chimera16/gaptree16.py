"""Nonlinear pair forecasts on exactly the gapdual16 folds and features."""

from gapdual16 import main
from sklearn.ensemble import HistGradientBoostingClassifier


def trees(x, y, a, b):
    model = HistGradientBoostingClassifier(
        max_iter=36,
        max_leaf_nodes=9,
        min_samples_leaf=80,
        l2_regularization=10,
        max_bins=63,
        learning_rate=0.09,
        early_stopping=False,
        random_state=16,
    )
    model.fit(x[a], y[a])
    return model.predict_proba(x[b])[:, 1]


if __name__ == "__main__":
    main(trees, "gaptree")
