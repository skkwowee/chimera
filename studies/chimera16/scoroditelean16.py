"""Scorodite. Exploratory refit with a small tactical state.

Compress the other four players into nearest, most threatening and
total ready cover measurements on each side. Use the same weights for
either role. Ignore sound bearings after the explicit hazard model
lost to its direct head. Retain recent firing. Test a survival tree
versus direct, and remove helper identity, movement or refresh only
events. Every target is the same fixed endpoint as Scorodite Fire.
"""

import time
from hashlib import sha256

import numpy as np
from scoroditefire16 import OUT, SEEDS, F, design, development, fit, groups, read, target, tensor, torch

FILE = OUT / "scoroditelean-replay-local.npz"
MAIN = ("tree", "direct", "event")
TEST = ("wrong", "solo", "static", "back", "long")


def state(z, k):
    a, b = design(z, k)
    rival = b.flip(1)[:, :, 0]
    self = b[:, :, 0]
    line = b[:, :, 1:5, 4]
    helpers = b[:, :, 1:5]
    live = helpers[..., -1]
    near = live * torch.exp(-helpers[..., 2] / 640)
    lock = helpers[..., 30]
    fresh = helpers[..., 13]
    team = torch.stack(
        [
            near.amax(2),
            line.sum(2),
            lock.amax(2),
            (lock * fresh).amax(2),
            helpers[..., 31].amax(2),
            helpers[..., 34].amax(2),
            (near * helpers[..., 17]).amax(2),
            (line * (helpers[..., 15] < 12)).sum(2),
        ],
        -1,
    )
    g = a[..., -8:-3]
    here = g[..., 0]
    only = torch.minimum(g[..., 1], g[..., 2])
    cover = torch.stack([here, only, here - only, g[..., 3], g[..., 4], g[..., 4] * self[..., 30]], -1)
    mover = self[..., [19, 22, 23, 26, 28]]
    press = self[..., [4, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 30, 31, 33]]
    other = rival[..., 5]
    duel = torch.stack(
        [
            self[..., 5],
            other,
            other < 26,
            self[..., 6],
            rival[..., 6],
            self[..., 7],
            rival[..., 7],
            torch.log1p(self[..., 2]),
            self[..., 30] * (other < 26),
            self[..., 3].clamp(-250, 250),
            self[..., 4] * self[..., 13],
            (self[..., 8] <= 1).float(),
        ],
        -1,
    )
    rest = a[..., -32:-26]
    x = torch.cat([duel, press, mover, team, cover, a[..., -10:-8], a[..., -3:], rest], -1)
    return x, x[..., :2]


class Compact(torch.nn.Module):
    def __init__(self, n, dx, de):
        super().__init__()

        def weight(i, j, f=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (f / i**0.5))

        self.map = weight(dx, 32)
        self.delta = weight(64, 4, 0.35)
        self.direct = weight(64, 4, 0.35)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 8, device="cuda"))

    def forward(self, x, e):
        n, b = x.shape[:2]
        a = x.reshape(n, b * 2, -1) @ self.map
        h = F.dropout(F.silu(a), 0.23, self.training).reshape(n, b, 64)
        return torch.cat([h @ self.delta, h @ self.direct], -1) + self.bias


def objective(q, y, key):
    state = y[..., 17:21]
    died = state[..., 1] + state[..., 3]
    x = q[..., 0]
    v = q[..., 1] * (1 - died) + q[..., 2] * died
    second = state[..., 2:].sum(-1)
    tree = F.softplus(x) - x * died + F.softplus(v) - v * second
    direct = -(q[..., 4:].log_softmax(-1) * state).sum(-1)
    return (direct + (0 if key == "direct" else tree)).mean(1).sum()


def decode(q):
    d, l, r = q[..., :3].sigmoid().unbind(2)
    tree = torch.stack([(1 - d) * (1 - l), d * (1 - r), (1 - d) * l, d * r], -1)
    return torch.cat([tree, q[..., 4:].softmax(-1)], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z = read()
    label = target(z)
    y = tensor(label)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    digest = sha256()
    save = {a: z[a] for a in ["r", "tick", "age"]}
    for k in MAIN + TEST:
        args = (*state(z, k), y)
        for s, cv in splits.items():
            if k in TEST and s != "strict":
                continue
            assert not (cv[0] & cv[1]).any() and (cv[1].sum(0) == 1).all()
            start = time.monotonic()
            q = (
                torch.stack([fit(args, cv, k, seed, Compact, objective, decode) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() < 1.00001
            for j in [0, 4]:
                np.testing.assert_allclose(q[:, j : j + 4].sum(1), 1, atol=1e-6)
            digest.update(q.tobytes())
            j = 4 if k == "direct" else 0
            score = ((q[:, j : j + 4] - label[:, 17:21]) ** 2).sum(1)
            print(
                s,
                k,
                round(time.monotonic() - start, 2),
                torch.cuda.max_memory_allocated() // 2**20,
                [round(float(score[z["age"] == a].mean()), 6) for a in [0, 8, 16]],
                flush=True,
            )
            out = q if k == "race" and s == "strict" else q[:, :9]
            save[s + "_" + k] = np.rint(out * 65535).astype("u2")
    np.savez_compressed(FILE, digest=digest.hexdigest(), **save)
    print(digest.hexdigest())


if __name__ == "__main__":
    main()
