"""Ilmenite. Do paired crossfire and return pressure improve slot forecasts?

Retain actor features, losses and architecture from the spectator graph.
Change only the two message matrices. Compare directed incoming pressure
and friend coverage of a threat with ordinary range and mutual attention.
Shared rewards allies aiming at the same player. Cross rewards allies
who could return damage against a player aiming at the receiver. Outgoing
reverses the opponent message. Ghost rotates the ally source. All views
are demo proxies, never verified attention. No player advice.
"""

import time

import numpy as np
import torch
from ilmeniteten16 import OUT, SEEDS, SPLITS, fit, indices, load, tensor
from ilmeniteten16 import features as base

MAIN = ("cross", "shared", "outgoing", "pressure")
TEST = ("ghost", "pair", "frozen_edge", "range", "look")


def path(s, k):
    return OUT / f"ilmenitecross-{s}-{k}-local.npz"


def features(z, key):
    x, _ = base(z, "graph")
    live = z["ten_live"]
    n = len(live)
    now = z["ten_x"][:, -1, :, :3]
    dist = np.linalg.norm(now[:, :, None] - now[:, None, :], axis=3)
    near = np.exp(-dist / 450)
    same = np.arange(10)[:, None] // 5 == np.arange(10)[None, :] // 5
    v = z["ten_view"]
    seen, aim = (4, 5) if key == "frozen_edge" else (0, 2)
    a = v[:, :, :, seen] + 3 * v[:, :, :, aim]
    incoming = a.transpose(0, 2, 1)
    focus = a if key == "shared" else incoming
    weight = focus @ a.transpose(0, 2, 1)
    mates = 0.05 + near + weight
    threat = 0.05 + 0.2 * near + incoming
    if key == "outgoing":
        threat = 0.05 + 0.2 * near + a
    if key == "pressure":
        mates = 0.05 + near
    if key == "pair":
        threat = 2 * (0.05 + 0.25 * np.exp(-dist / 600)) + a + incoming
    if key == "range":
        mates = 0.05 + near
        threat = 0.05 + 0.2 * near
    if key == "look":
        mates = 0.05 + near
        threat = 0.05 + 0.2 * near + a

    def adj(q, m):
        w = q * live[:, None, :] * m
        return w / w.sum(2, keepdims=True).clip(1.0e-6)

    own = adj(mates, same & ~np.eye(10, dtype=bool))
    if key == "ghost":
        own = (
            own[np.arange(n)[:, None, None], np.arange(10)[None, :, None], indices(live)[:, None, :]] * live[:, None, :]
        )
    g = np.concatenate([own, adj(threat, ~same)], 1)
    return x, g.astype("f")


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    args = (
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(z["ten_y"].astype("f")),
        tensor(z["win"].astype("f")),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x, g = features(z, key)
            inputs = tensor(x), tensor(g)
            p = torch.stack([fit(*inputs, *args, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            assert not p[:, :120].reshape(-1, 10, 12)[~z["ten_live"]].any()
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
