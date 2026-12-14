"""Ensure history ablations preserve the advertised observations."""

import torch
from identity14 import transform


def main():
    torch.manual_seed(14)
    x = torch.randn(6, 17, 10, 76)
    x[..., 14] = 1
    x[:, 5:, 2, 14] = 0
    x[:, 8:, 6:9, 14] = 0
    x = x * x[..., 14:15]
    z = transform(x, "shuffle")
    torch.testing.assert_close(z[:, -1], x[:, -1])
    torch.testing.assert_close(z[..., 14], x[..., 14])
    assert not torch.equal(z, x)
    for side in [slice(0, 5), slice(5, 10)]:
        torch.testing.assert_close(z[:, :, side].sort(2).values, x[:, :, side].sort(2).values)
        torch.testing.assert_close(transform(x, "average")[:, :, side].sum(2), x[:, :, side].sum(2))
    static = transform(x, "static")
    torch.testing.assert_close(static[:, 0], static[:, -1])
    torch.testing.assert_close(static[:, -1, :, :15], x[:, -1, :, :15])
    assert not static[..., 54:].count_nonzero()
    print("Roster masks, within-side sets and static controls passed")


if __name__ == "__main__":
    main()
