"""Tanzanite. Who will the first shooter actually damage?

Compete over all 25 shooter-target pairs plus no qualifying damage.
Compare a single softmax with a target model conditional on predicted
first fire and contact. Learn both on the same folds and inputs.
Use eight projected snapshots per edge from the +32 read. Test using
the +32 projection alone, shifting the projected target within team,
reversing movement, projecting neither side and ignoring smoke in
the extra rays. The ordinary encoder still knows current geometry.
The target is the first opponent this shooter hurts, even if another
player hit first. Simultaneous victims share a unit of label mass.
No observed future actions enter the model. Development replays only.
"""

import time

import numpy as np
from tanzanitenet16 import BANK, OUT, SEEDS, SPLIT, F, Model, fit, inputs, loss, predict, tensor, torch
from tanzaniterays16 import RAYS

TEST = ("single", "reverse", "still", "other", "smoke", "quiet", "markers", "rolled", "long")


def path(s, k):
    return OUT / f"tanzanitepair-{s}-{k}-local.npz"


def setup():
    with np.load(BANK) as f:
        z = dict(f)
    with np.load(RAYS) as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(z[k], f[k])
        z["rays"] = f["rays"].astype("f")
        z["weights"] = f["weights"]
    return z


def design(z, k):
    control = {"reverse": "back", "still": "static", "other": "static", "rolled": "sound"}.get(k, k)
    x, e = inputs(z, control)
    rays = z["rays"][:, int(k == "reverse")]
    if k in ("single", "still"):
        index = 4 if k == "single" else 0
        rays = np.broadcast_to(rays[..., index : index + 1, :], rays.shape)
    if k == "other":
        rays = np.roll(rays, 1, axis=3)
    light, smoke, aim = np.moveaxis(rays, -1, 0)
    vis = light if k == "smoke" else light * (1 - smoke)
    view = vis * aim
    enemy = view[:, ::-1].swapaxes(2, 3)
    more = np.concatenate([vis, view, enemy], -1)
    return torch.cat([x, tensor(more.max(3))], -1), torch.cat([e, tensor(more)], -1)


class Aim(Model):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.match = torch.nn.Parameter(torch.zeros(n, de, 2, device="cuda"))

    def forward(self, x, e):
        unit = super().forward(x, e)
        n, b = x.shape[:2]
        targets = (e.flatten(1, 4) @ self.match).reshape(n, b, 2, 5, 5, 2)
        direct = targets[..., 1] + unit[..., 9, None] - 1.6
        return unit, targets[..., 0], F.pad(direct.flatten(-2), (0, 1))


def criterion(out, y, k):
    unit, selector, raw = out
    base = loss(unit, y[..., :7], k)
    weight = y[..., 7:]
    hit = weight.flatten(-2)
    target = -(weight * selector.log_softmax(-1)).sum((3, 4))
    direct = raw.logsumexp(-1) - (hit * raw[..., :25]).sum(-1)
    return base + (0.45 * direct + target).mean((1, 2)).sum()


def forecast(out):
    unit, selector, raw = out
    p = predict(unit)[..., 0]
    direct = raw.softmax(-1)[..., :25].reshape_as(selector)
    q = selector.softmax(-1)
    return torch.cat([p, p[..., 1, None] * q, direct, p[..., 3, None] * q], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = setup()
    y = tensor(np.concatenate([z["label"], z["weights"]], -1).astype("f"))
    for s in SPLIT:
        for k in ("sweep", "single") + (tuple(a for a in TEST if a != "single") if s == "strict" else ()):
            start = time.monotonic()
            args = (*design(z, k), y)
            q = (
                torch.stack([fit(args, z[s], k, seed, Aim, criterion, forecast) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert q.shape == (*y.shape[:-1], 22)
            assert np.isfinite(q).all() and q.min() >= 0
            np.testing.assert_allclose(q[..., 7:12].sum(3), q[..., 1], atol=2e-7)
            np.testing.assert_allclose(q[..., 17:].sum(3), q[..., 3], atol=2e-7)
            assert q[..., 12:17].sum((2, 3)).max() <= 1.00001
            np.savez(path(s, k), r=z["r"], tick=z["tick"], pred=q)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
