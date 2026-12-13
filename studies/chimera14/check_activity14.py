"""Synthetic activity feature and temporal alignment checks."""

import torch
from activity14 import trailing


def main():
    x = torch.zeros(2, 17, 10, 54)
    x[..., 14] = 1.0
    x[..., 0] = torch.arange(17)[None, :, None] * 0.03
    x[:, 1:, :, 18] = 0.5
    x[:, 13:, :, 11] = 1.0
    x[:, 10:, 3, 14] = 0.0
    z = trailing(x)
    assert z.shape == (2, 17, 10, 22)
    assert not z[:, 10:, 3].count_nonzero()
    torch.testing.assert_close(z[:, :13], trailing(x[:, :13]))
    torch.testing.assert_close(
        z[:, -1, 0, [3, 6, 7, 14, 17, 18]], torch.tensor([[1.0, 0.24, 1.0, 0.25, 0.96, 1.0]]).expand(2, -1)
    )
    print("Activity prefix, inactive mask and movement summaries passed")


if __name__ == "__main__":
    main()
