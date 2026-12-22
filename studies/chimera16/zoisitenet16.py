"""Zoisite. Use the active weapon and remaining delay at each landmark.

Refit the same ten-player linked opening and reply model across all
ages. Compare refreshed weapon observations against aging injury-time
observations. Keep every clock, irrespective of the availability in
the older Estuary subset. Family omits delay, recoil and burst state.
Peer moves the extra mechanical state among live teammates. Cover
adds projected teammate overlap with the refreshed gun state. All
uses are spectator replay research on development only.
"""

import time

import numpy as np
import torch
from andalusiteear16 import stamp
from axinitepair16 import J
from clinozoisitenet16 import SEEDS, SPLITS, cause, fit, load, response, targets, tensor
from clinozoisitenet16 import inputs as base
from jasperprice16 import joint
from zoisitearm16 import OUT, align
from zoisitecover16 import terms

MAIN = ("ready", "stale")
TEST = ("family", "peer", "cover", "silent", "coarse")


def path(s, k):
    return OUT / f"zoisitenet-{s}-{k}-local.npz"


def inputs(z, k):
    x, rel = base(z, k)
    if k == "cover":
        x[:, :, 102:116] = tensor(terms(z, "cover"))
    if k == "coarse":
        x[:, :, 32:40] = tensor(stamp(z["ear_own"], "coarse"))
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
        mask = z["age"] == 32
        d.update(triple=law[:, mask].mean(0), opening=pair[:, mask].mean(0))
    assert np.all(d["live_return"] <= d["trader"] + 1.0e-6)
    np.savez(file, **{k: z[k] for k in ("r", "tick", "v", "age")}, **d)


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    z.update(align(z))
    old = dict(z, **align(z, True))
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
            tr = z["train_" + s]
            split = tr[valid], te[valid]
            x, rel = inputs(old if key == "stale" else z, key)
            p = torch.stack([fit(x, rel, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 672)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            save(z, path(s, key), p, s == "strict" and key in MAIN)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
