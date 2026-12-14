"""Check signed activity durations, roster symmetry and time ordering."""

import numpy as np
import pandas as pd
import torch
from rhythm14 import changes
from rhythm_trees14 import blocks


def main():
    x = torch.zeros(2, 17, 10, 35)
    x[..., 14] = 1
    x[..., 3] = 1
    x[:, 5:9, 0, 18] = 1
    x[:, 7:, 3, 14] = 0
    z = changes(x)
    torch.testing.assert_close(z[:, :8], changes(x[:, :8]))
    torch.testing.assert_close(z[0, [0, 4, 5, 8, 9, 16], 0, 0] * 16, torch.tensor([0.0, -4.0, 1.0, 4.0, -1.0, -8.0]))
    assert z[0, 16, 0, 5].item() == torch.tensor(2 / 15).item()
    assert not z[:, 7:, 3].count_nonzero()
    order = [1, 4, 3, 2, 0, 6, 5, 9, 7, 8]
    torch.testing.assert_close(z[:, :, order], changes(x[:, :, order]))
    torch.testing.assert_close(z[:, :, :5, 12:].sum(2), torch.zeros_like(z[:, :, 0, 12:]))
    d = pd.DataFrame(dict(map=["mirage"] * 2, seconds=[10, 15]))
    h = np.zeros((2, 17, 10, 14), dtype=np.float32)
    h[..., 5] = 100
    h[0, -1, :5, 0] = 250
    h[1, -1, 0, 0] = 200
    a = blocks(d, h)
    assert a["quiet"].shape == (2, 98)
    assert not a["quiet"][0, :49].any()
    assert a["quiet"][1, 0] == 5
    for k, b in blocks(d, h[:, :, order]).items():
        np.testing.assert_allclose(a[k], b, atol=1e-6)
    print("Activity durations, transitions, prefixes, centering and permutations passed")


if __name__ == "__main__":
    main()
