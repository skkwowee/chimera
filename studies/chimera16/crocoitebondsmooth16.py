"""Alternative dependence link. Preserve marginal risks with an odds
ratio between conditional risks, avoiding structural zeros at the bounds."""

import numpy as np
from scipy.special import expit, logit


def odds(base, risk, lo, hi, k, factor):
    t = risk[:, None]
    diff = (logit(hi.clip(1e-6, 1 - 1e-6)) - logit(lo.clip(1e-6, 1 - 1e-6))) * factor
    diff[k] = 0
    center = logit(base.clip(1e-12, 1 - 1e-12))
    # Solve the one-dimensional intercept condition on each slot.
    lower = center - np.maximum(diff, 0) - 1
    upper = center - np.minimum(diff, 0) + 1
    for _ in range(36):
        mid = (lower + upper) / 2
        left = (1 - t) * expit(mid) + t * expit(mid + diff) < base
        lower = np.where(left, mid, lower)
        upper = np.where(left, upper, mid)
    a = np.where(base > 0, expit(mid), 0)
    b = np.where(base > 0, expit(mid + diff), 0)
    a[k] = 0
    b[k] = 1
    return a, b, risk
