"""Keep displacement history by subtracting each player's latest coordinates."""

import torch
from fineplayer15 import objective as ordinary
from repeatscene15 import SEEDS as FRESH
from scene15 import SEEDS, main
from timing15 import Timing, setup


def center(inputs, mode):
    c, x, live = inputs
    out = x.clone()
    out[..., :3] = x[..., :3] - x[:, -1:, :, :3]
    assert torch.isfinite(out).all() and not out[:, -1, :, :3].any()
    return c, out, live


def check():
    x = torch.randn(4, 17, 10, 76)
    offset = torch.randn(4, 1, 10, 3)
    y = x.clone()
    y[..., :3] += offset
    a = center((None, x, None), None)[1]
    b = center((None, y, None), None)[1]
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a[..., :3].diff(dim=1), x[..., :3].diff(dim=1))


if __name__ == "__main__":
    check()
    main(
        "centeredbase",
        ("partial",),
        (*SEEDS, *FRESH),
        extra=ordinary,
        map_transform=center,
        exclude_maps=False,
        save_players=True,
    )
    main(
        "centeredtime",
        ("both",),
        (*SEEDS, *FRESH),
        extra=setup(),
        factory=Timing,
        map_transform=center,
        exclude_maps=False,
        save_players=True,
    )
