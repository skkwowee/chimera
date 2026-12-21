"""Who is bringing the C4 and how do their teammates move?

Held GPU refits on the three-clock actor network. Extra features follow
the actual carrier, an alternative living teammate, or no carrier, with
same-width features and actual zone flags. Flag the current item and
separation of each player from the holder and the holder's nearer site.
No known holder gives zero carrier features. No inference about where
a dropped C4 rests. Earlier positions follow today's assigned holder.
Fifteen seconds for plant completion. Spectator estimates only.
"""

import argparse

import numpy as np
import pandas as pd
import torch
from commitstrict16 import compare
from deltagrid16 import read
from gapfresh16 import rotate
from grovegrid16 import FILE
from grovenet16 import POINTS, SPLITS, file, prepare, train
from history16 import OUT, development
from leanwarn16 import first
from order16 import weights

CASES = ("holder", "pretend", "hidden")


def attrs(z, key):
    with np.load(OUT / "grovebomb-local.npz") as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(z[k], f[k])
        carry, active, zone, route = [f[k] for k in ["carry", "active", "zone", "path"]]
    u = np.arange(len(carry))
    live = z["live"]
    if key == "pretend":
        carry = np.take_along_axis(carry, rotate(live), axis=1) & live
    slot = carry.argmax(1)
    has = carry.any(1)[:, None] & (key != "hidden")
    cur = route[:, :, 1]
    which = cur[u, :, slot].argmin(1)
    access = route[u, which]
    move = (access[:, 0] - access[:, 1]).clip(-130, 130) / 130
    near = np.exp(-access[:, 1] / 750)
    pos = z["x"][:, [1, -1], :, :3]
    delta = pos - pos[u, :, slot][:, :, None]
    distance = np.linalg.norm(delta, axis=-1)
    gap = np.exp(-distance[:, 1] / 750)
    close = (distance[:, 0] - distance[:, 1]).clip(-250, 250) / 250
    group = (near * live).reshape(len(u), 2, 5).sum(2)
    blocks = [
        has,
        carry,
        carry & active.any(1)[:, None],
        near,
        near * move,
        move,
        gap,
        close,
        close * near,
        gap * near,
        near * carry,
        move * carry,
        group[:, 0, None],
        group[:, 1, None],
        (near * carry).sum(1)[:, None],
    ]
    x = np.stack(np.broadcast_arrays(*blocks), axis=2) * has[:, :, None]
    return np.concatenate([x, zone[:, :, None]], axis=2).astype("f") * live[:, :, None]


def score():
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        g = dict(f)
    data = read()
    for split in SPLITS:
        with np.load(OUT / "estuarybank-local.npz") as f:
            use = f[split + "_test"].any(0)
        r = g["r"][use]
        frame = d.iloc[r]
        live = data["live"][use]
        targets = {"plant": (g["plant"][use] <= 960).astype(float), "win": frame.win.to_numpy(float)}
        labels = ["death", "trade", "occupy", "close", "leave"]
        keys = [0, 2, 7, 8, 9]
        for task, k in zip(labels, keys, strict=True):
            targets[task] = g["y"][use, :, 2, k].astype(float)
        preds = {}
        for m in (*CASES, "drive"):
            with np.load(file(split, m)) as f:
                np.testing.assert_array_equal(f["r"], r)
                np.testing.assert_array_equal(f["tick"], g["tick"][use])
                preds[m] = dict(f)
        for step in POINTS:
            for name, y in targets.items():
                if y.ndim > 1 and step != 224:
                    continue
                losses = {}
                for key, f in preds.items():
                    if y.ndim == 1:
                        losses[key] = (f[name + str(step)] - y) ** 2
                    else:
                        p = f["actor224"][:, :, 2, keys[labels.index(name)]]
                        losses[key] = ((p - y) ** 2 * live).sum(1) / live.sum(1)
                for scope, ids in [("all", np.arange(len(r))), ("first", first(r >= 0, r, g["tick"][use]))]:
                    sample = frame.iloc[ids]
                    w = weights(sample)
                    for ref in ["drive", "hidden", "pretend"]:
                        a = losses[ref][ids]
                        b = losses["holder"][ids]
                        ci = compare(sample, a - b, w)
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                n=len(ids),
                                step=step,
                                task=name,
                                ref=ref,
                                base=w @ a,
                                holder=w @ b,
                                gain=w @ (a - b),
                                low=ci["series_low"],
                                high=ci["series_high"],
                            )
                        )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "grovecarry.csv", index=False, float_format="%.9f")
    print(tab[(tab.step == 224) & (tab.split == "strict") & (tab.ref == "pretend")].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if not args.score:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = True
        print(torch.cuda.get_device_name(), flush=True)
        z = prepare()
        z["x"] = read()["x"]
        base = z["extra"]
        blocks = {k: attrs(z, k) for k in CASES}
        for split in SPLITS:
            for k, v in blocks.items():
                z["extra"] = np.concatenate([base, v], axis=2)
                train(z, split, k)
    score()


if __name__ == "__main__":
    main()
