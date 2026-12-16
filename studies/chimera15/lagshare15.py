"""Use recent health changes as past inputs, with matched teammate rotations."""

import sys

import numpy as np
import torch
from proxy15 import main
from rotations15 import FRESH, make
from swing15 import DEST

MODES = ("pair", "pooled", *(f"lag{k}" for k in range(5)))


def augment(x, live, hp, mode):
    out = make(x, live, "combined", 0)
    if mode == "pair":
        return out
    # Positive declines only. Earlier padding must not look like a health decrease.
    loss = (-hp.float().diff(dim=1, prepend=hp[:, :1].float())).clamp(min=0, max=100)
    recent = loss[:, 7:].reshape(len(x), 10, 2, 5)
    step = torch.arange(10, device=x.device, dtype=x.dtype).view(1, 10, 1, 1)
    events = (recent > 0).float()
    v = torch.stack([events.amax(1), recent.sum(1) / 100, (events * (step + 1) / 10).amax(1), events.sum(1) / 10], -1)
    v = v.mean(2, keepdim=True).expand_as(v) if mode == "pooled" else v.roll(int(mode[-1]), 2)
    out[..., 15:19] = torch.where(live.all(1)[:, None, None, None], v.flatten(1, 2)[:, None], x[..., 15:19])
    return out


def check():
    x = torch.randn(2, 17, 10, 76)
    live = torch.ones(2, 10, dtype=torch.bool)
    live[1, 0] = False
    hp = torch.full((2, 17, 10), 100.0)
    hp[0, -1, 4] = 80
    a = augment(x, live, hp, "lag0")
    torch.testing.assert_close(a[0, 0, 4, 15:19], torch.tensor([1.0, 0.2, 1.0, 0.1]))
    torch.testing.assert_close(a[1], x[1])
    b = augment(x, live, hp, "lag1")
    torch.testing.assert_close(b[0, 0, 0, 15:19], a[0, 0, 4, 15:19])
    assert b[0, :, 5:, 15:19].count_nonzero() == 0
    print("Lag checks passed")


def run():
    from features14 import development

    hp = torch.tensor(development()[1][:, :, :, 5].copy(), device="cuda")

    def transform(inputs, mode):
        _, x, live = inputs
        assert torch.equal(hp[:, -1] > 0, live.bool())
        return torch.cat(
            [augment(a, b, c, mode) for a, b, c in zip(x.split(512), live.split(512), hp.split(512), strict=True)]
        )

    main("lagshare", FRESH, MODES, transform)
    np.testing.assert_allclose(
        np.load(DEST / "lagshare-pair.npy"), np.load(DEST / "proxyroles-pair0.npy"), atol=1e-6, rtol=0
    )


if __name__ == "__main__":
    check()
    if "--test" not in sys.argv:
        run()
