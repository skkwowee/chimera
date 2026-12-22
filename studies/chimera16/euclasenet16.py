"""Euclase. Who can fire, do damage and cover a trade after injury?

Keep Monazite's kill clock. Extend weapon state to the next shot,
directed damage and return kill likelihoods. A directed pair has
potential victim V and shooter K. Cover for V comes from the best
other living teammate of V whose projected aim reaches K through
walls and smoke checks. A return kill requires another player to
avenge V and survive that reply. No future input or agent identity.

Change only the extra branches for the timing and ownership controls.
Keep the old kill clock on the correct gun for all fits. Development
spectator data only. Reconstruct the strict baseline and compare
every archived forecast before scoring the three-way action target.
"""

import numpy as np
from monaziteear16 import K, V, bearings, collect
from monazitenet16 import OUT, D, Timer, features, indices, read, run, torch
from monazitenet16 import design as original
from monazitenet16 import path as old

TEST = ("timer", "prior", "learn", "peer", "stale", "frozen", "quiet", "long")
WIDTH = D + 3


def path(s, k):
    return OUT / f"euclasenet-{s}-{k}-local.npz"


def setup(t):
    raw, names = read(t)

    def state(age):
        parts, left = features(t, raw, names, age)
        span = np.array([32, 48, 79], "f")
        cost = np.log(((span - left[..., None] + 1) / span).clip(0.02, 1))
        return parts, np.concatenate([parts[:, :, :D], cost], 2)

    return state(0), state(16), bearings(t)


def cover(t, u, extra, k):
    # For each V -> K line, exclude V from all shooters on V's side.
    ray = u["ray"][:, :, :, 3]
    if k == "frozen":
        ray = ray[:, :, :1]
    valid = t["live"][:, V] & t["live"][:, K]
    usable = extra[:, :, 8] * np.exp(extra[:, :, D + 1])
    weight = ray.max(2) * valid * usable[:, V]
    a = weight.reshape(len(t["r"]), 2, 5, 5)
    top = a.max(2, keepdims=True)
    second = np.partition(a, -2, axis=2)[:, :, -2:-1]
    out = np.where(a == top, second, top).reshape(len(a), 50)
    return out * valid


def design(t, u, state, k):
    (now, extra), (oldkit, past), angle = state
    args, basis, steps = original(t, u, (now, oldkit, angle), k if k in ("quiet", "long") else "timer")
    if k == "peer":
        extra = extra[np.arange(len(now))[:, None], indices(t["live"])]
    elif k == "stale":
        extra = past
    line = cover(t, u, extra, k)
    data = extra.copy()
    if k == "prior":
        data[:, :, :D] = 0
        line.fill(0)
    if k == "learn":
        data[:, :, D:] = 0
    return args, np.c_[basis, data.reshape(len(now), -1), line], steps


class Ready(Timer):
    def __init__(self, *args):
        super().__init__(*args)
        self.effect = torch.nn.Parameter(torch.zeros(args[0], D, 10, device=self.bit.device))
        self.watch = torch.nn.Parameter(torch.zeros(args[0], 1, 1, 2, device=self.bit.device))

    def forward(self, x, e, z, live, op, offset):
        n, m = live.shape[:2]
        size = 10 * WIDTH + 50
        out, cond = super().forward(x, e, z, live, op, offset[..., :-size])
        if self.key == "timer":
            return out, cond
        h = offset[..., -size:-50].reshape(n, m * 10, WIDTH)
        learned = (2 * (h[..., :D] @ self.effect)).reshape(n, m, 10, 10)
        cost = h[..., D:].reshape(n, m, 10, 3)
        source = learned.index_select(2, self.dk)
        target = learned.index_select(2, self.dv)
        lock = cost.index_select(2, self.dk)
        cover = offset[..., -50:, None]
        energy, end, turn, damage, reply, direct, win = out
        first = learned[..., :2] + torch.nn.functional.pad(cost[..., :1], (0, 1))
        hit = source[..., 2:4] + target[..., 4:6] + torch.nn.functional.pad(lock[..., 1:2], (0, 1))
        trade = (
            source[..., 6:8]
            + target[..., 8:10]
            + 3 * self.watch * cover
            + torch.nn.functional.pad(lock[..., 2:3], (0, 1))
        )

        def shift(value, delta):
            return value + torch.nn.functional.pad(delta, (0, 1))

        return (
            energy,
            end,
            shift(turn, first),
            shift(damage, hit),
            shift(reply, trade),
            shift(direct, trade),
            win,
        ), cond


def summarize(t, v, p):
    d = collect(t, v, p)
    d["turn"] = p[:, 1144:1174].reshape(-1, 10, 3)
    d["direct_reply"] = p[:, 1374:1474].reshape(-1, 50, 2)
    np.testing.assert_allclose(d["turn"].sum(2), t["live"], atol=2e-6)
    return d


if __name__ == "__main__":
    run(path, lambda s: ("ready",) + (TEST if s == "strict" else ()), setup, design, Ready, summarize)
    with np.load(path("strict", "timer")) as a, np.load(old("strict", "timer")) as b:
        for k in b.files:
            np.testing.assert_array_equal(a[k], b[k])
