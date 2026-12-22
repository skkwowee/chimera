"""Clinozoisite. Can the observed gun state explain the next trade?

Forecast all opening deaths and their shooters, surviving replies and
each side's remaining count with the linked model. Keep personal firing
history in each main arm. Ready adds weapon family, ammo, timers and
burst state from the injury. Family retains type and ammo. Clock keeps
only the personal fire block and availability flag. Peer rotates only
the mechanics among living teammates. No new observations after the
wound enter the weapon block. Later pauses still have normal history
through their own cutoff. Development spectator data only.
"""

import time

import numpy as np
import torch
from andalusitelink16 import CACHE, SEEDS, SPLITS, cause, fit, response, targets, tensor
from axinitepair16 import J
from clinozoisitearm16 import align
from clinozoisitefire16 import indices, load
from clinozoisitefire16 import inputs as cadence
from jasperprice16 import joint

MAIN = ("ready", "family", "clock")
TEST = ("peer", "wait", "burst", "silent", "solo", "empty")


def path(s, k):
    return CACHE / f"clinozoisitenet-{s}-{k}-local.npz"


def inputs(z, k):
    x, rel = cadence(z, k if k in ("silent", "solo", "empty") else "exact")
    a = z["extra"].copy()
    if k in ("clock", "empty"):
        a[:] = 0
    if k == "family":
        a[:, :, 12:] = 0
    if k == "wait":
        a[:, :, 18:] = 0
    if k == "burst":
        a[:, :, 12:18] = 0
    if k == "peer":
        a[:, :, 12:] = a[np.arange(len(a))[:, None], indices(z["ten_live"]), 12:]
    assert not x[:, :, 24:32].count_nonzero().item() and not x[:, :, 48:66].count_nonzero().item()
    x[:, :, 24:32] = tensor(a[:, :, :8])
    x[:, :, 48:64] = tensor(a[:, :, 8:])
    x[:, :, 64] = tensor(z["match"].astype("f"))[:, None]
    return x, rel


def save(z, file, p, detail=False):
    n = len(z["r"])
    i = np.arange(10)
    mates = (i // 5)[:, None] * 5 + np.arange(5)
    risk = p[:, :, 11:111].reshape(len(p), n, 10, 10)
    law = p[:, :, 422:].reshape(len(p), n, 10, 5, 5)
    after = risk[:, :, i[:, None], mates]
    safe = (law.sum(3) * (1 - after)).reshape(len(p), n, 2, 5, 5).sum(3).reshape(len(p), n, 10)
    pair = p[:, :, :10, None] * p[:, :, 352:412].reshape(len(p), n, 10, 6)
    loss = pair[:, :, :, :5] * risk[:, :, i[:, None], J]
    assert (law.sum(4) <= loss + 1.0e-6).all()
    a = p[:, :, 112:352].mean(0).reshape(n, 10, 24)
    q, death, _ = joint(z, p[:, :, :111].astype(float))
    d = dict(
        q=q.astype("f"),
        death=death.astype("f"),
        live_return=safe.mean(0),
        trader=p[:, :, 412:422].mean(0),
        loss=loss.sum((2, 3)).mean(0),
        first=p[:, :, :11].mean(0),
        shot=a[:, :, 3],
        fast=a[:, :, 5],
        hit=a[:, :, 6],
        kill=a[:, :, 7],
        kept=a[:, :, 8],
        trade=a[:, :, 10],
        direct=p[:, :, 111].mean(0),
    )
    if detail:
        mask = z["age"] == 0
        d.update(triple=law[:, mask].mean(0), opening=pair[:, mask].mean(0))
    assert np.all(d["live_return"] <= d["trader"] + 1.0e-6)
    np.savez(file, **{k: z[k] for k in ("r", "tick", "v", "age")}, **d)


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    z.update(align(z))
    m = np.ones(len(z["r"]), dtype=bool)
    args = (
        tensor(z["valid"]),
        tensor(z["edge_y"].astype("f")),
        tensor(z["graph"]),
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(np.concatenate([z["ten_y"], z["go"]], 2).astype("f")),
        tensor(z["win"].astype("f")),
        tensor(targets(z)),
        tensor(cause(z)),
        tensor(response(z)),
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
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 672)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            save(z, path(s, key), p, s == "strict" and key in MAIN)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
