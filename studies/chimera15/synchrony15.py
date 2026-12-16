"""How does a player's motion relate to simultaneous and earlier group motion?"""

import sys

import numpy as np
import torch
from historyorder15 import alter
from proxy15 import main
from rotations15 import FRESH
from swing15 import DEST

MODES = ("freeze", "speed", "delayed", "team", "opponent", *(f"sync{k}" for k in range(5)))


def features(pos, mode):
    step = pos.diff(dim=1, prepend=pos[:, :1])
    speed = step.norm(dim=-1, keepdim=True)
    v = (step / speed.clamp_min(25)).reshape(len(pos), 17, 2, 5, 3)
    teammates = (v.sum(3, keepdim=True) - v) / 4
    opponents = v.mean(3, keepdim=True).flip(2).expand_as(v)

    def similarity(peers, lag):
        if lag:
            peers = torch.cat([torch.zeros_like(peers[:, :lag]), peers[:, :-lag]], 1)
        return (v * peers).sum(-1)

    lag = 4 if mode == "delayed" else 0
    rel = torch.stack([similarity(teammates, lag), similarity(teammates, lag + 1), similarity(opponents, lag)], -1)
    if mode == "speed":
        rel.zero_()
    elif mode == "team":
        rel[..., 2] = 0
    elif mode == "opponent":
        rel[..., :2] = 0
    elif mode.startswith("sync"):
        rel = rel.roll(int(mode[-1]), 3)
    return torch.cat([(speed / 125).clamp_max(1), rel.flatten(2, 3)], -1)


def augment(x, live, pos, mode):
    out = alter(x, live, "freeze")
    if mode != "freeze":
        out[..., 15:19] = torch.where(live.all(1)[:, None, None, None], features(pos, mode), x[..., 15:19])
    return out


def check():
    x = torch.randn(2, 17, 10, 76)
    live = torch.ones(2, 10, dtype=torch.bool)
    live[1, 0] = False
    p = torch.zeros(2, 17, 10, 3)
    p[..., 2] = torch.arange(17)[None, :, None] * 50
    p[:, :, 5:] *= -1
    z = features(p, "sync0")
    torch.testing.assert_close(z[0, 2, 0], torch.tensor([0.4, 1.0, 1.0, -1.0]))
    p[:, :, 0] = 0
    assert features(p, "sync0")[0, 2, 0].count_nonzero() == 0
    for mode in MODES:
        a = augment(x, live, p, mode)
        torch.testing.assert_close(a[1], x[1])
        if mode.startswith("sync"):
            torch.testing.assert_close(
                a[0, :, :5, 16:19].sort(1).values, features(p, "sync0")[0, :, :5, 1:].sort(1).values
            )
        changed = p.clone()
        changed[:, 9:] = torch.randn_like(p[:, 9:])
        torch.testing.assert_close(features(p, mode)[:, :9], features(changed, mode)[:, :9])
    print("3D, identity, time and roster checks passed")


def run():
    from features14 import development

    xyz = torch.tensor(development()[1][:, :, :, :3].copy(), device="cuda", dtype=torch.float32)

    def transform(inputs, mode):
        _, x, live = inputs
        z = torch.cat(
            [augment(a, b, c, mode) for a, b, c in zip(x.split(512), live.split(512), xyz.split(512), strict=True)]
        )
        assert torch.isfinite(z).all()
        return z

    main("synchrony", FRESH, MODES, transform)
    np.testing.assert_allclose(
        np.load(DEST / "synchrony-freeze.npy"), np.load(DEST / "historyorder-freeze.npy"), rtol=0, atol=1e-6
    )


if __name__ == "__main__":
    check()
    if "--test" not in sys.argv:
        run()
