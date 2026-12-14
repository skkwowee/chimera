"""Verify map shape invariance, disconnection handling and expanded player inputs."""

import numpy as np
import torch
from topology14 import RECIPES, describe

rng = np.random.default_rng(14)
x = rng.normal(size=(150, 3)) * 300
paths = np.linalg.norm(x[:, None] - x[None], axis=-1) * 1.2
paths[0, :] = np.inf
paths[:, 0] = np.inf
features = describe(x, paths)
assert features.shape == (150, 24) and not features[0].any()
rotated = x[:, [1, 0, 2]] * [-1, 1, 1] + [500, 100, 200]
np.testing.assert_allclose(features, describe(rotated, paths), atol=1e-6)
model = RECIPES["shape"]["model_factory"]("pool", 105, 55).eval()
v = torch.randn(2, 5, 10, 105)
alive = torch.ones(2, 10, dtype=torch.bool)
c = torch.randn(2, 55)
msg = model.messages(v, alive)
pred = model(c, v, alive)[0]
v[..., 76:100] = 0
torch.testing.assert_close(msg, model.messages(v, alive))
assert not torch.equal(pred, model(c, v, alive)[0])
print("Shape and route isolation checks passed")
