"""Check the count distribution, outcome signs, gradients and training-only successor labels."""

import numpy as np
import torch
from features14 import development
from roster14 import Roster, balance, labels

torch.manual_seed(14)
torch.set_num_threads(1)
p = torch.zeros(4, 10)
p[0, 0] = 1
p[1, [0, 5]] = 1
p[2, 5] = 1
p[3, [0, 5]] = 0.5
torch.testing.assert_close(balance(p), torch.tensor([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [0.25, 0.5, 0.25]]))
x = torch.randn(4, 5, 10, 81)
c = torch.randn(4, 55)
live = torch.ones(4, 10, dtype=torch.bool)
model = Roster("pool", 81, 55, horizons=True, mix=0).eval()
a, _ = model(c, x, live)
model.mix = 0.35
b, _ = model(c, x, live)
torch.testing.assert_close(a[:, 1:].softmax(1)[:, 3:], b[:, 1:].softmax(1)[:, 3:])
b[:, 1].sum().backward()
assert model.player[-1].weight.grad[-1].abs().sum() > 0
d, h, r, y = development()
rows = np.flatnonzero(d.fold != 0)
lab = labels(d, h, rows)
assert (lab[d.fold == 0] == -1).all()
ok = (lab[:, :, -1] >= 0).any(1)
lost = (lab[ok, :, -1] == 1).reshape(-1, 2, 5).sum(2)
np.testing.assert_array_equal(1 + np.sign(lost[:, 1] - lost[:, 0]), y[ok])
print("Verified successors", ok.sum(), "of", len(rows))
