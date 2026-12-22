"""Viburnum. Repeat at impact with no post-damage features.

Hold the same casualty deadline (+128) and delayed threshold (+80).
Now a delayed kill has at least 1.25 seconds of lead at the forecast.
Current and -16 frames replace +16 and current. The four event bins
also end at impact. Use a separately fitted, simple resource prior.
The clean fold uses demo collisions only to form the legal training
mask, with no dependence on continuation to +16. Run --prepare first.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import sys
import time

import numpy as np
import torch
from balsavalue16 import design
from history16 import OUT, development
from inletrole16 import fit as logistic
from inletrole16 import intercept
from tidehelp16 import pressure
from ulmusbank16 import events, probes
from ulmusvalue16 import CACHE
from viburnumnet16 import EARLY, FILE, REV, SEEDS, SPLITS, fit, folds, inputs, targets, tensor, truth

START = OUT / "viburnumstart-local.npz"


def path(s, key):
    return OUT / f"viburnumstart-{s}-{key}-local.npz"


def align(t):
    # Apply the +16 encoder to an equally spaced history ending now.
    # Unused earlier entries are duplicated from the oldest sample.
    index = [0, 0, 0, 1, 2, 3]
    return dict(
        t,
        alive=np.repeat(t["alive"][:, :, :1], 3, axis=2),
        pos=t["pos"][:, :, index],
        geom=t["geom"][:, index],
        signal=t["signal"][:, :, [0, 0, 0, 1, 2, 3]],
    )


def splits(d, t, s):
    r = t["r"]
    tr, te = folds(d, r, "strict" if s == "clean" else s)
    if s == "clean":
        with np.load(CACHE) as f:
            ids = f["codes"][r]
            common = f["overlap"]
        for i in range(len(tr)):
            tr[i] &= common[np.unique(ids[te[i]])].max(0)[ids] == 0
    return tr & t["alive"][:, :, 0].any(1), te


def resources(d, t):
    live = t["alive"][:, :, 0]
    x = t["pos"][:, :, 3].copy()
    x[..., 5] *= live
    access = pressure(d, t["r"], x[np.arange(len(x))[:, None], t["order"]])

    def pool(m):
        return (m * live).reshape(len(m), 2, 5).sum(-1)

    side = t["roles"][:, 0, 3] * 2 - 1
    hp = x[..., 5] / 100
    gear = (x[..., 7] / 5000).clip(0, 1.5)
    strength = (0.55 + 0.45 * hp**0.5) * (0.5 + 0.5 * gear)
    left, right = live.reshape(len(x), 2, 5).sum(2).T
    now = left - right
    late = np.exp((np.minimum(115, t["context"][:, 1] * 90) - 115) / 18)
    return np.c_[
        t["context"],
        left,
        right,
        left == 1,
        right == 1,
        now,
        now / (left + right).clip(1),
        pool(hp),
        pool(strength),
        pool(gear),
        pool(x[..., 6]),
        pool(gear > 0.6),
        late,
        side * late,
        side[:, None] * access,
        side[:, None] * late[:, None] * access,
    ]


def prepare():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    info = resources(d, t)
    fields = dict(e=t["e"], **events(t, 0), ray=probes(d, t, 3), info=info.astype("f"))
    for s in (*SPLITS, "clean"):
        samples = []
        for use in splits(d, t, s)[0]:
            x = intercept(design(info, use))
            samples.append(x @ logistic(x[use], t["won"][use].astype(float), 150))
        fields[s] = np.stack(samples).astype("f")[..., None]
    if START.exists():
        with np.load(START) as f:
            for k, v in fields.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(START, **fields)


def main():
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
    for s in (*SPLITS, "clean"):
        split = splits(d, t, s)
        prior = tensor(u[s])
        for key in ("joint", "still", "unary") if s == "strict" else ("joint",):
            ts = time.monotonic()
            args = inputs(t, u, u["info"], key)
            p = torch.stack([fit(args, target, prior, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert p.shape == (len(y), 1475) and np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :1024].sum(1), 1, atol=3.0e-6)
            assert not p[:, 1174:1474].reshape(-1, 3, 50, 2).sum((1, 3))[~args[4].cpu().numpy()].any()
            np.savez(path(s, key), r=t["r"], e=t["e"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    else:
        main()
