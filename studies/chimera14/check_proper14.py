"""Check per-round normalization and binary versus multiclass scoring conventions."""

import numpy as np
import pandas as pd
import torch
from joint14 import direction_weights, quadratic_loss


def main():
    d = pd.DataFrame(dict(series=1, demo=["a"] * 6 + ["b"] * 2, round=[1, 1, 1, 2, 2, 3, 1, 1]))
    y = np.array([0, 2, 1, 2, 3, 4, 0, -1])
    w = direction_weights(d, y, "cpu")
    torch.testing.assert_close(w, torch.tensor([0.5, 0.5, 0, 1, 0, 0, 1, 0]))
    z = torch.zeros((5, 6), requires_grad=True)
    a, b = quadratic_loss(z, torch.ones(5), torch.arange(5))
    torch.testing.assert_close(a, torch.full((5,), 0.25))
    torch.testing.assert_close(b, torch.full((5,), 0.8))
    (a + b).sum().backward()
    assert torch.isfinite(z.grad).all()
    print("Eligible-round weights, Brier conventions and gradients passed")


if __name__ == "__main__":
    main()
