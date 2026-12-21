"""Forecast five-second death for every live player, including unmatched ones.

The initial matching uses only mutual first damage by three seconds.
An unmatched player can still die, for example when intervening in a
teammate's fight. Train on unmatched examples only in each fold and
predict for every live player. Compare an unconditional direct fit and
a within-team permutation. No actual assignment enters prediction.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from latticekill16 import targets
from prismboard16 import load
from prismfit16 import inputs
from strandfit16 import SPLITS
from volleyfirst16 import folds


def matched(y):
    x = y.reshape(-1, 5, 5)
    return np.c_[x.any(2), x.any(1)]


def path(split):
    return OUT / f"pulserest-{split}-local.npz"


def build(split, mode):
    d = development()[0]
    z = load()
    t = targets()
    r = z["r"]
    np.testing.assert_array_equal(r, t["r"])
    row, slot = z["row"], z["owner"]
    x = inputs(z)[0].astype(float)
    # Distinct opponents, recent sight, pressure from multiple players,
    # projected openings and the best angle among currently ready enemies.
    aim = z["pose"]
    hand = z["cue"]
    x = np.c_[
        x,
        aim[:, :, 6].max(1),
        aim[:, :, 8].sum(1),
        hand[:, :, 5].max(1),
        hand[:, :, 2:4].max(1),
        z["motion"][:, :, 2:4].max(1),
        z["motion"][:, :, 4:].sum(1),
    ]
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    y = t["dead"][row, slot] <= 320
    paired = matched(t["y"])[row, slot]
    risk = np.zeros((len(r), 10))
    for i, (tr, te) in enumerate(groups):
        a = tr[row]
        if mode == "rest":
            a &= ~paired
        b = te[row]
        risk[row[b], slot[b]] = fitlog(x[a], y[a], 0.05).predict_proba(x[b])[:, 1]
        if i % 20 == 0:
            print(split, mode, i, flush=True)
    np.savez(OUT / f"pulserest-{split}-{mode}-local.npz", r=r[use], risk=risk[use])


def score():
    d, h = development()[:2]
    t = targets()
    records = []
    for s in SPLITS:
        with np.load(OUT / f"pulserest-{s}-rest-local.npz") as f:
            r, rest = f["r"], f["risk"]
        with np.load(OUT / f"pulserest-{s}-direct-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            direct = f["risk"]
        idx = np.searchsorted(t["r"], r)
        np.testing.assert_array_equal(t["r"][idx], r)
        live = h[r, -1, :, 5] > 0
        assert ((rest > 0) == live).all() and ((direct > 0) == live).all()
        peer = rest[np.arange(len(r))[:, None], rotate(live)] * live
        np.testing.assert_allclose(rest.reshape(-1, 2, 5).sum(2), peer.reshape(-1, 2, 5).sum(2))
        np.savez(path(s), r=r, rest=rest, direct=direct, peer=peer, live=live)
        y = t["dead"][idx] <= 320
        for k, ref in [("peer", peer), ("direct", direct)]:
            for scope, mask in [("unmatched", live & ~matched(t["y"][idx])), ("all", live)]:
                frame = d.iloc[r[np.where(mask)[0]]]
                w = np.ones(len(frame)) / len(frame)
                a = (ref[mask] - y[mask]) ** 2
                b = (rest[mask] - y[mask]) ** 2
                records.append(
                    dict(
                        split=s,
                        scope=scope,
                        ref=k,
                        n=len(a),
                        deaths=y[mask].sum(),
                        expected=rest[mask].sum(),
                        base=w @ a,
                        score=w @ b,
                        gain=w @ (a - b),
                        **compare(frame, a - b, w),
                    )
                )
    df = pd.DataFrame(records)
    df.to_csv(OUT / "pulserest.csv", index=False)
    print(df.query("scope=='unmatched'").iloc[:, :9].round(6).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--mode", choices=["rest", "direct"])
    p.add_argument("--score", action="store_true")
    a = p.parse_args()
    if not a.score:
        for split in [a.split] if a.split else SPLITS:
            for mode in [a.mode] if a.mode else ["rest", "direct"]:
                build(split, mode)
    if not a.split and not a.mode:
        score()
