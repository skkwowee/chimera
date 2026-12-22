"""Clinozoisite. What about personal firing history predicts the next shot?

Keep every live player's ordinary position, current angles, projected
lines, prior half-second event counts, and coarse gun and step cues.
Compare clock summaries at exact, eight-tick and no time resolution.
Peer cycles the added block among living teammates. Offset rotates
timestamps within eight-tick bins. No future event controls eligibility.
Summarize predictions per injury and across all slots before saving.
Three seeds per model, development spectator only.
"""

import time

import numpy as np
import torch
from andalusiteear16 import CACHE, SEEDS, SPLITS, fit, indices, load, prepared, stamp, targets, tensor

MAIN = ("exact", "coarse", "recent")
TEST = ("empty", "count", "peer", "offset", "back", "solo", "motion", "silent")


def path(s, k):
    return CACHE / f"clinozoisitefire-{s}-{k}-local.npz"


def cadence(z, k):
    f = z["ear_own"]
    if k == "offset":
        f = np.roll(f.reshape(len(f), 10, 4, 8), 4, axis=3).reshape(f.shape)
    u = stamp(f, k)
    if k == "recent":
        u[:, :, [1, 5, 6, 7]] = 0
    if k == "count":
        u[:, :, 2:] = 0
    if k == "empty":
        u[:] = 0
    if k == "peer":
        u = u[np.arange(len(f))[:, None], indices(z["ten_live"])]
    return u


def inputs(z, k):
    x, e = prepared(z, k if k in ("motion", "silent") else "fresh")
    assert not x[:, :, 32:40].count_nonzero().item()
    x[:, :, 32:40] = tensor(cadence(z, k))
    return x, e


def groups(z):
    live = z["ten_live"]
    f = z["ear_own"]
    v = np.arange(10)[None, :]
    return dict(
        all=live,
        fired=f.any(2),
        quiet=~f.any(2) & live,
        burst=f.sum(2) >= 2,
        helpers=live & (v // 5 == z["side"][:, None]) & (v != z["v"][:, None]),
        distant=live & ~f.any(2) & ~z["edge"][..., 13].any(2) & z["ear_near"][:, :, 1].any(2),
    )


TASKS = dict(shot=3, shot2=4, hit=6, fast=5, kill=7, kept=8, trade=10, death=2)


def measures(z, actor):
    ix = list(TASKS.values())
    err = (actor[:, :, ix].astype(float) - z["ten_y"][:, :, ix]) ** 2
    return np.stack([(err * mask[..., None]).sum(1) for mask in groups(z).values()], 1)


def save(z, file, p):
    n = len(z["r"])
    actor = p[:, :, 112:352].mean(0).reshape(n, 10, 24)[:, :, :12]
    err = measures(z, actor)
    np.savez(file, r=z["r"], tick=z["tick"], v=z["v"], age=z["age"], err=err, shot=actor[:, :, 3], hit=actor[:, :, 6])


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    m = np.ones(len(z["age"]), bool)
    args = (
        tensor(z["valid"]),
        tensor(z["edge_y"].astype("f")),
        tensor(z["graph"]),
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(np.concatenate([z["ten_y"], z["go"]], 2).astype("f")),
        tensor(z["win"].astype("f")),
        tensor(targets(z)),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        te = z["test_" + s] & m
        valid = te.any(1)
        for key in choices:
            start = time.monotonic()
            ages = dict(single=[32], initial=[0], early=[16], recent=[16, 32]).get(key, [0, 16, 32])
            tr = z["train_" + s] & np.isin(z["age"], ages)
            split = tr[valid], te[valid]
            x, rel = inputs(z, key)
            p = torch.stack([fit(x, rel, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 652)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            save(z, path(s, key), p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
