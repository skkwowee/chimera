"""Scapolite. Use projected exposure inside the ten-player risk model.

Train and evaluate on +32 only so every clock has the same
through-decision probes. Include all 3699 pauses, even the 13 with
a plant by this tick. All arms keep present probe evidence and the
same feature width. Walk adds nearby lines using movement over the
last half second, fresh uses a quarter second and lag earlier motion.
Rotate reassigns projected lines to the next live slot on each side.
Peers moves only the summary change and rival only the projected
matrix in the pair decoder. Spectator use only.
"""

import time

import numpy as np
import torch
from anorthitenet16 import CACHE, SEEDS, SPLITS, features, load, pair, targets, tensor, transfer
from axinitenet16 import fit
from axinitepair16 import J
from ilmeniteten16 import indices

MAIN = ("walk", "here", "rotate", "flat")
TEST = ("reverse", "lag", "fresh", "silent", "wrong", "motion", "solo", "rival", "peers", "nopair")


def path(s, k):
    return CACHE / f"scapolitewalk-{s}-{k}-local.npz"


def bank():
    z = transfer(load())
    m = z["age"] == 32
    a = {
        k: v[m]
        for k, v in z.items()
        if k
        in (
            "ten_live",
            "ten_death",
            "ten_y",
            "go",
            "r",
            "tick",
            "v",
            "side",
            "graph",
            "valid",
            "edge_y",
            "age",
            "win",
            "edge",
            "data",
            "access",
        )
    }
    for s in SPLITS:
        for prefix in ("train_", "test_"):
            a[prefix + s] = z[prefix + s][:, m]
    with np.load(CACHE / "scapoliteview-local.npz") as f:
        for k in ("r", "tick", "v"):
            np.testing.assert_array_equal(f[k], a[k])
        np.testing.assert_array_equal(f["live"], a["ten_live"])
        a.update(dict(f))
    return a


def summary(z, u):
    live = z["ten_live"]
    same = np.arange(10)[None, :] // 5 == np.arange(10)[:, None] // 5
    valid = live[:, :, None] & live[:, None, :] & ~same
    u = u * valid[..., None]
    back = u.transpose(0, 2, 1, 3)
    shared = (u[..., 2].sum(1, keepdims=True) - u[..., 2]).clip(0)
    extra = np.stack([u[..., 2] * back[..., 2], shared * u[..., 2], shared * back[..., 2]], 3)
    view = np.concatenate([u, back[..., 2:], extra], 3)
    return np.concatenate([view.max(2), view.sum(2), np.sort(view, axis=2)[:, :, -2]], 2)


def inputs(z, k):
    x = features(z, k)
    e = pair(z, "mirror")
    a = z["here"]
    b = z[k] if k in ("flat", "here", "lag", "reverse", "fresh") else z["walk"]
    ix = indices(z["ten_live"])
    r = np.arange(len(a))[:, None]
    shifted = b[r[:, :, None], ix[:, :, None], ix[:, None, :]]
    actor = shifted if k == "rotate" else b
    delta = summary(z, actor) - summary(z, a)
    if k == "peers":
        delta = delta[r, ix]
    u = np.concatenate([x, summary(z, a), delta], 2)
    raw = shifted if k in ("rotate", "rival") else b
    d = raw - a
    channels = np.concatenate([d, d.transpose(0, 2, 1, 3)[..., 2:]], 3)
    rel = e.clone()
    cols = channels[:, np.arange(10)[:, None], J, :]
    rel[:, :, :, [7, 8, 11, 12]] = tensor(cols.astype("f")) * (k != "nopair")
    return tensor(u.astype("f")), rel


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = bank()
    m = z["age"] == 32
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
            np.savez(path(s, key), r=z["r"][m], tick=z["tick"][m], v=z["v"][m], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
