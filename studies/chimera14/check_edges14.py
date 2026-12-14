"""Test invariance of aggregate route features and sensitivity to partner changes."""

import numpy as np
from edges14 import features

rng = np.random.default_rng(14)
x = rng.uniform(0.1, 2, (20, 5, 5, 5))
live = rng.random((20, 10)) > 0.3
live[:, [0, 5]] = True
a, b = rng.permutation(5), rng.permutation(5)
base = features(x, live)
other = features(x[:, :, a][:, :, :, b], live[:, np.r_[a, 5 + b]])
for u, v in zip(base, other, strict=True):
    np.testing.assert_allclose(u, v, atol=1e-6)
mask = live[:, None, :5, None] & live[:, None, None, 5:]
other = features(np.where(mask, x, 9), live)
for u, v in zip(base, other, strict=True):
    np.testing.assert_array_equal(u, v)
x[:] = x[:, :1].copy()
live[:] = True
still = features(x, live)
x[:, 0] = x[:, 0, :, ::-1]
changed = features(x, live)
np.testing.assert_array_equal(still[0], changed[0])
assert np.max(abs(still[1])) < 1e-6 and changed[1][:, -1].min() > 0
print("Order, inactive masks and partner changes passed")
