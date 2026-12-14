"""Verify invariance to translation, map indicator and joint horizontal rotation."""

import torch
from relative14 import localize


def main():
    torch.manual_seed(14)
    c = torch.randn(3, 55)
    x = torch.randn(3, 17, 10, 76)
    a, b = localize(c, x)
    assert a[:, 20:28].count_nonzero() == 0
    assert b[..., :3].count_nonzero() == 0
    rotated = x.clone()
    rotated[..., :3] += 100
    rotated[..., 3], rotated[..., 4] = x[..., 4], -x[..., 3]
    for i in [15, 22, 28]:
        rotated[..., i], rotated[..., i + 1] = -x[..., i + 1], x[..., i]
    c[:, 20:28] += 1
    ar, br = localize(c, rotated)
    torch.testing.assert_close(a, ar)
    torch.testing.assert_close(b, br)
    torch.testing.assert_close(b[:, :6], localize(c, x[:, :6])[1])
    print("Rotation, coordinate removal and prefix checks passed")


if __name__ == "__main__":
    main()
