"""Zoisite. Can another teammate cover the exposed line?

Use projected sight from each of ten players, with fallback to ammo
for missing gun records. Compare an available player on the same
line to assigned teammate and no extra terms. In this first test
fix weapon state at injury and count down attack delays. Later
work tests a refreshed clock separately. Dead players contribute
nothing. This uses both sides' privileged spectator telemetry.
"""

import time

import numpy as np
import torch
from andalusiteear16 import fit
from axinitepair16 import J
from clinozoisitenet16 import CACHE, SEEDS, SPLITS, align, indices, load, targets, tensor
from clinozoisitenet16 import inputs as base

MAIN = ("cover", "blank")
TEST = ("peer", "static", "free", "swap", "silent", "solo")


def path(s, k):
    return CACHE / f"zoisitecover-{s}-{k}-local.npz"


def terms(z, k):
    n = len(z["r"])
    i = np.arange(10)
    live = z["ten_live"]
    hot = z["loaded"] * (1 - z["wait"].clip(0, 32) / 32)
    hot = np.where(z["match"][:, None], hot, z["data"][:, :, 3] > 0) * live
    ix = (np.arange(n)[:, None], indices(live))
    if k == "free":
        hot = live.astype(float)
    if k == "swap":
        hot = hot[ix] * live
    rays = z["here" if k == "static" else "fresh"][..., 2]
    view = rays[:, i[:, None], J] * z["valid"]
    danger = rays[:, J, i[:, None]] * z["valid"]
    friend = (view * hot[:, :, None]).reshape(n, 2, 5, 5)
    other = (friend.sum(2, keepdims=True) - friend).reshape(n, 10, 5)
    foe = danger * hot[:, J]
    self_ = view * hot[:, :, None]
    help_ = other.clip(0, 1)
    mutual = self_ * foe
    exposed = foe * (1 - self_)
    covered = help_ * exposed
    isolated = exposed * (1 - help_)
    # From the potential helper's perspective, is the enemy covering a teammate?
    risk = exposed.reshape(n, 2, 5, 5)
    open_friend = (risk.sum(2, keepdims=True) - risk).reshape(n, 10, 5)
    rescue = open_friend * self_
    a = np.stack([foe, self_, mutual, covered, isolated, rescue, view * help_], 3)
    out = np.concatenate([a.max(2), a.sum(2)], 2).astype("f")
    if k == "peer":
        out = out[ix] * live[:, :, None]
    if k == "blank":
        out[:] = 0
    assert not out[~live].any()
    return out


def inputs(z, k):
    u, e = base(z, k if k in ("silent", "solo") else "ready")
    assert not u[:, :, 102:116].count_nonzero().item()
    u[:, :, 102:116] = tensor(terms(z, k))
    return u, e


def groups(z):
    live = z["ten_live"]
    j = np.arange(10)[None]
    helper = live & (j // 5 == z["side"][:, None]) & (j != z["v"][:, None])
    stuck = (z["loaded"] & (z["wait"] > 8))[np.arange(len(live)), z["v"]]
    return dict(all=live, helper=helper, blocked=helper & stuck[:, None])


TASKS = dict(shot=3, fast=5, hit=6, alive_kill=8, trade=10, death=2)


def save(z, file, p):
    actor = p[:, :, 112:352].mean(0).reshape(len(z["r"]), 10, 24)
    j = list(TASKS.values())
    err = (actor[:, :, j].astype(float) - z["ten_y"][:, :, j]) ** 2
    stat = np.stack([(err * m[:, :, None]).sum(1) for m in groups(z).values()], 1)
    np.savez(file, **{c: z[c] for c in ("r", "tick", "v", "age")}, stat=stat.astype("f"))


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    z.update(align(z))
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
            tr = z["train_" + s]
            split = tr[valid], te[valid]
            x, rel = inputs(z, key)
            p = (
                torch.stack([fit(x, rel, *args, split, key if key == "solo" else "ready", seed) for seed in SEEDS])
                .cpu()
                .numpy()
            )
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 652)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            save(z, path(s, key), p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
