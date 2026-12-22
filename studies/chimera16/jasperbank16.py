"""Jasper. Current bombsite access and surviving resources at +16.

Spectator study. Estimate route distance for both sites from current
and historic poses. Freeze site ordering by current aggregate T access.
Supervise survivor HP using event damage through +144 or round end,
and survivor route access from the last available pose through +144
(usually +128). Static geometry and approximate radar footprints.
No later pose or event enters the direct features or ledger.
"""

import numpy as np
import pandas as pd
from citrinevalue16 import logistic, scale
from garnetnet16 import SPLITS
from grovegrid16 import routes
from history16 import development
from ilmenitebank16 import OUT
from ilmenitebank16 import load as source
from refugegrid16 import read

BANK = OUT / "jasperbank-local.npz"


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "v"):
            np.testing.assert_array_equal(f[k], z[k])
        z.update(dict(f))
    return z


def material(z):
    x = z["ten_x"][:, -1]
    hp, armor, gear = x[:, :, 5:8].transpose(2, 0, 1)
    return np.stack([hp, armor, gear, gear >= 3200, hp <= 40, x[:, :, 8] > 0], 2)


def pool(z, values):
    own = np.arange(10)[None, :] // 5 == z["side"][:, None]
    return np.concatenate([(values * (z["ten_live"] & m)[:, :, None]).sum(1) for m in (own, ~own)], 1)


def ledger(z):
    return np.c_[z["cost"], pool(z, material(z))]


def injury(z):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    h = raw[(raw[:, 3] >= 0) & (raw[:, 5] == 0) & (raw[:, 6] > 0)]
    l, r = np.searchsorted(h[:, 0], [z["r"], z["r"] + 1])
    cnt = r - l
    a = np.repeat(np.arange(len(cnt)), cnt)
    q = h[np.arange(len(a)) + (l - cnt.cumsum() + cnt)[a]]
    dt = q[:, 1] - z["tick"][a]
    keep = (dt > 16) & (dt <= 144)
    amount = np.zeros_like(z["ten_live"], dtype="f")
    np.add.at(amount, (a[keep], q[keep, 3]), q[keep, 6])
    return amount


def main():
    z = source()
    b = read()
    d = development()[0]
    keys = ("r", "tick", "v")
    index = pd.MultiIndex.from_arrays([b["r"], b["tick"], b["j"]])
    idx = index.get_indexer(pd.MultiIndex.from_arrays([z[k] for k in keys]))
    assert idx.min() >= 0
    end = np.minimum(144, b["remaining"][idx])
    future = np.searchsorted(b["off"], end, side="right") - 1
    late = b["x"][idx, future]
    now = z["ten_x"][:, -1]
    live = z["ten_live"]
    survives = live & ~z["ten_y"][:, :, 2]
    assert (late[:, :, 5][survives] > 0).all()
    at = np.concatenate([z["ten_x"][:, [0, 1, 3]], late[:, None]], 1)
    dist = routes(d, z["r"], at)
    reach = np.exp(-dist / 850)
    j = np.arange(len(live))
    site = (reach[:, 2, :5] * live[:, :5, None]).sum(1).argmax(1)
    line = np.stack([dist[j, :, :, site], dist[j, :, :, 1 - site]], 3)
    pos = line[:, 2]
    access = np.exp(-pos / 850)
    moving = np.concatenate([(line[:, k] - pos).clip(-140, 140) for k in (0, 1)], 2)
    inside = pos <= 500
    location = np.concatenate([access, pos, inside, moving], 2)
    current = now[:, :, 5]
    loss = injury(z)
    fraction = (loss / current.clip(1)).clip(0, 1)
    tail = np.exp(-line[:, 3] / 850)
    out = {k: z[k] for k in keys}
    out.update(
        location=location.astype("f"),
        available=access,
        tail=tail,
        fraction=fraction,
        holding=survives,
        occupied=(line[:, 3] <= 500),
    )
    x = ledger(z)
    for s in SPLITS:
        pred = np.empty((len(z["train_" + s]), len(x)), "f")
        for i, tr in enumerate(z["train_" + s]):
            a = scale(x, tr)(x)
            pred[i] = a @ logistic(a[tr], z["win"][tr].astype("f"))
        out["offset_" + s] = pred
    print(len(j), survives.sum(), (loss[survives] > 0).sum(), (end - b["off"][future]).max())
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(out)
            for k, a in out.items():
                np.testing.assert_array_equal(f[k], a)
    else:
        np.savez(BANK, **out)


if __name__ == "__main__":
    main()
