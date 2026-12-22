"""Bastnasite. Learn the early killer and the chance a fight resolves.

Each edge points from a potential gun attacker K to victim V. The
network adjusts the first 79 ticks of its killer logits using current
aim, ammunition, projected lines and how many other lines involve
either player. The change in total death odds propagates into the
full 1,024-set distribution. A separate symmetric term penalizes
neither dying on a live line. The penalty can learn to depend on
estimated focus and support. All forecasts are spectator-only at
impact. Fixed comparison to Allanite's shared one-and-a-half log
penalty. Training controls have the same folds and update count.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import time

import numpy as np
import torch
from allanitenet16 import (
    EARLY,
    FILE,
    OUT,
    REV,
    SEEDS,
    SETS,
    SPLIT,
    START,
    STEPS,
    Exchange,
    K,
    V,
    align,
    development,
    fit,
    indices,
    inputs,
    splits,
    summary,
    targets,
    tensor,
    truth,
)

MAIN = ("learn", "energy")
TEST = ("trigger", "still", "mute", "lag", "swap", "single", "long", "fixed")
WIDTH = 10


def path(s, k):
    return OUT / f"bastnasitenet-{s}-{k}-local.npz"


def exposure(t, u, key):
    frame = 3 if key == "lag" else 5
    g = t["geom"][:, frame]
    pos = t["pos"][:, :, frame]
    live = t["live"]
    hot = (pos[:, :, 8] > 0) & (pos[:, :, 9] == 0) & live
    valid = live[:, V] & live[:, K]
    view = g[:, K, V]
    power = (0.65 * view[..., 6] + 0.35 * view[..., 7]) * hot[:, K] * valid
    line = (power > 0.5).astype("f")

    def incoming(x):
        return x.reshape(len(x), 10, 5).sum(2)

    assigned = incoming(line[:, REV])
    budget = line / assigned[:, K].clip(1)
    rival = incoming(line)
    cover = rival[:, V] - line
    competing = assigned[:, K] - line
    ray = u["ray"][:, REV]
    aim = ray[:, :, 0, 3] * hot[:, K]
    project = ray[:, :, 1:, 3].mean(2) * hot[:, K]
    if key in ("still", "lag"):
        project = aim
    if key == "lag":
        aim = project = power
    if key == "single":
        competing = cover = np.zeros_like(power)
    features = (
        np.stack(
            [
                budget,
                line,
                power,
                aim,
                project,
                project - aim,
                line[:, REV],
                cover * line,
                competing * line,
                line * (pos[:, V, 5] <= 40),
            ],
            2,
        )
        * valid[..., None]
    )
    if key == "swap":
        peer = indices(live)
        ix = 5 * V + peer[:, K] % 5
        features = features[np.arange(len(live))[:, None], ix] * valid[..., None]
    return features.reshape(len(live), -1).astype("f")


class Exposure(Exchange):
    def __init__(self, *args):
        super().__init__(*args)
        self.coef = torch.nn.Parameter(torch.zeros(args[0], WIDTH, 2, device=self.bit.device))
        stay = 1 - SETS
        self.cost = tensor((stay[:, V[:25]] * stay[:, K[:25]]).T.copy())

    def forward(self, x, e, z, live, op, offset):
        out = super().forward(x, e, z, live, op, offset)
        f = offset[..., 1:].reshape(*live.shape[:2], 50, WIDTH)
        shift = (f.flatten(1, 2) @ self.coef).reshape(*f.shape[:-1], 2)
        budget = f[..., 0]
        level = 1.5 * budget
        if self.key not in ("trigger", "fixed"):
            level = level + 2 * shift[..., 0]
        pair = torch.maximum(level[..., :25], level.index_select(-1, self.rev))
        energy = out[0] - pair @ self.cost
        ending = out[1]
        if self.key not in ("energy", "fixed"):
            bonus = (2 * shift[..., 1]).reshape(*live.shape, 5)
            changed = torch.cat([ending[..., :5] + bonus, ending[..., 5:]], -1)
            delta = changed.logsumexp(-1) - ending.logsumexp(-1)
            energy = energy + (delta * live) @ self.bit.T
            ending = changed
        return energy, ending, *out[2:]


def record(t, v, p):
    d = summary(t, v, p)
    cause = p[:, 1024:1144].reshape(-1, 10, 2, 6)
    np.testing.assert_allclose(cause.sum((2, 3)), d["death"], atol=8e-4)
    d["early"] = cause[:, :, 0].sum(2)
    d["gun"] = cause[:, :, 0, :5]
    return d


def main(export=None):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(FILE) as f:
        t = align(dict(f))
    with np.load(START) as f:
        u = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    for data in (u, h):
        np.testing.assert_array_equal(data["e"], t["e"])
    d = development()[0]
    v = truth(t, u)
    onset = targets(t, h, True)[..., 0]
    y = np.c_[v["index"], t["won"]]
    pairs = np.searchsorted([48, 128], u["duel"][:, REV])
    target = tensor(y), tensor(np.stack([v["who"], onset], -1)), tensor(np.stack([pairs, v["lag"], v["both"]], -1))
    for s in SPLIT:
        split = splits(d, t, s)
        for key in ("learn",) if export else MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            flags = exposure(t, u, key)
            prior = tensor(np.concatenate([u[s], np.broadcast_to(flags, (len(split[0]), *flags.shape))], 2))
            args = inputs(t, u, u["info"], "nosound" if key == "mute" else key)
            steps = STEPS * (2 if key == "long" else 1)
            p = (
                torch.stack([fit(args, target, prior, split, key, seed, Exposure, steps) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert p.shape == (len(y), 1475) and np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :1024].sum(1), 1, atol=3.0e-6)
            assert not p[:, 1174:1474].reshape(-1, 3, 50, 2).sum((1, 3))[~args[4].cpu().numpy()].any()
            result = record(t, v, p)
            if export:
                export(s, key, result, p[:, :1024])
            else:
                np.savez(path(s, key), **result)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
