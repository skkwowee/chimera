"""Pyrolusite. Does the ability to back up a teammate aid survival?

Use Columbite's quiet responder and nearest recent shooter criteria.
Probe eight possible positions along the ally's gaze. Add those
features to both members of every rival lane in the five-second loss
set model. For training, repeat the probe on coincident wound clocks.
Test casualty-set Brier in the subset where at least one responder
qualifies, including cases with other fights. Compare an equal-width
baseline with no shooter features, a presence/recency-only model,
reversed projection, prior and borrowed gaze. Development spectator
forecast. No player knowledge is assumed.
"""

import os
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
from columbitecompare16 import fit
from columbiteset16 import (
    OUT,
    PRICE,
    SEEDS,
    A,
    B,
    design,
    development,
    features,
    gather,
    groups,
    labels,
    read,
    summary,
    tensor,
    torch,
)
from columbiteview16 import cohort, probe

CACHE = Path(os.environ.get("PYROLUSITE_CACHE", str(OUT)))
FILE = CACHE / "pyrolusitecover-probe-local.npz"
MAIN = ("ray", "empty", "flag")
TEST = ("prior", "borrow", "back", "mute", "longer")


def responder(z):
    t = cohort(z)
    key = z["r"] * 10**7 + z["tick"]
    clocks, first, inv = np.unique(key, return_index=True, return_inverse=True)
    ix = inv[t["u"]]
    np.testing.assert_array_equal(first[ix], t["u"])
    pairs = np.zeros((len(clocks), 10), bool)
    pairs[ix, t["i"]] = True
    return t, ix, inv, pairs[inv]


def scene(z, d):
    t, ix, inv, pairs = responder(z)
    rays = probe(d, t, z)
    base = np.c_[np.ones(len(ix)), t["dist"] / 750, t["recent"] / 16, t["n"] / 4]
    n = inv.max() + 1
    values = {}
    for key in ("ray", "prior", "borrow", "back", "flag", "empty"):
        a = rays[key] if key in rays else np.zeros_like(rays["ray"])
        v = np.c_[base, a].astype("f")
        if key == "empty":
            v *= 0
        data = np.zeros((n, 10, v.shape[1]), "f")
        data[ix, t["i"]] = v
        values[key] = tensor(data[inv])
    return pairs, values


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    idx, _ = labels(z)
    truth = tensor(idx)
    live = tensor(z["live"])
    hold = z["age"] == 128
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k][hold] for k in ("r", "tick")}
    prices = {s: gather(PRICE, save, s) for s in splits}
    roles, inputs = scene(z, d)
    save["responders"] = roles[hold]
    print("opportunities", roles[hold].sum(), roles[hold].any(1).sum(), flush=True)
    digest = sha256()
    f = {k: tensor(a) for k, a in features(z)}
    for key in MAIN + TEST:
        v = inputs[key if key in inputs else "ray"]
        x = torch.cat([design(f, key), v[:, A], v[:, B]], 2)
        for s, (tr, take) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            te = take & hold
            np.testing.assert_array_equal(te.sum(0), hold)
            assert not (tr & te).any()
            kind = "far" if key == "longer" else "deep"
            q = torch.stack([fit(x, live, truth, tr, te, kind, seed) for seed in SEEDS]).mean(0)
            out = summary(q, prices[s], truth[hold], z["live"][hold])
            digest.update(q.cpu().numpy().tobytes())
            save[s + "_" + key] = np.c_[out[:, :46], out[:, 71:75]]
            print(
                s,
                key,
                round(time.monotonic() - start, 2),
                out[:, 73].mean(),
                out[roles[hold].any(1), 73].mean(),
                np.mean((out[:, 71] - z["win"][hold]) ** 2),
                flush=True,
            )
        del x
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
