"""What survives prior firearm and discharge controls? Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldammoidentity16 import OUT, compare, evaluate, joint, main


def test(d, rid, s, pose, old, weapon, prior, ammo, stable, x, g, dst, y, *, extension=None, first=None):
    n = len(y)
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    shots = np.zeros((len(d), 10, 3))
    for h, (row, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [row, row + 1])
        _, tick, src, _, gun, kind, _ = log[lo:hi].T
        for j, (low, high) in enumerate(((0, 0), (1, 15), (16, 31))):
            ok = (kind == 2) & (gun == 1) & (src >= 0) & (src < 10) & (t - tick >= low) & (t - tick <= high)
            keys = np.unique(100 * src[ok] + t - tick[ok])
            shots[h, :, j] = np.bincount(keys // 100, minlength=10)
    burst = shots[rid, s]
    changed = (old != "") & (weapon != "") & (old != weapon)
    drew = (old == "") & (weapon != "")
    away = (old != "") & (weapon == "")
    switch = np.c_[changed, drew, away]
    vocab = np.unique(np.r_[old, weapon])

    def controls(item, idx):
        return np.c_[np.eye(len(vocab))[np.searchsorted(vocab, item)], pose[rid, idx, s, 9:11]]

    def count(v):
        return np.c_[v.clip(0, 30) / 30, v <= 0]

    now = controls(weapon, 1)
    past = controls(old, 0)
    history = np.c_[now, past, switch]
    ready = np.c_[history, burst]
    common = np.c_[now, count(ammo)]
    blocks = dict(
        current=common,
        lag=np.c_[now, count(prior)],
        past=np.c_[past, count(prior)],
        switch=np.c_[common, switch],
        history=np.c_[history, count(ammo)],
        fire=np.c_[ready, count(ammo)],
        prior=np.c_[ready, count(prior)],
        both=np.c_[ready, count(ammo), count(prior)],
    )
    if extension is not None:
        t = np.full(n, 99)
        np.minimum.at(t, g, first)
        return extension(d, rid, s, stable, x, g, dst, y, t, blocks["both"])
    same_mag = stable & (ammo == prior) & (burst[:, :2].sum(1) == 0)
    dec = stable & (prior > ammo)
    print(
        "changed, drew, away, stable decreases, matching shot count",
        *switch.sum(0),
        dec.sum(),
        (dec & (prior - ammo == burst[:, :2].sum(1))).sum(),
    )
    series = d.series.to_numpy()[rid]
    ids = np.unique(series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"].to_numpy()[rid], return_inverse=True)[1])]:
        losses = {}
        for name, block in blocks.items():
            p = joint(np.c_[x, block[g]], g, dst, y, series, fold)
            loss = -np.log(p[np.arange(n), y])
            activation = -np.log(np.where(y == 10, p[:, 10], 1 - p[:, 10]))
            losses[name] = (loss, activation)
        for name, ref in [
            ("lag", "current"),
            ("past", "current"),
            ("switch", "current"),
            ("history", "switch"),
            ("fire", "history"),
            ("fire", "current"),
            ("both", "fire"),
            ("prior", "fire"),
        ]:
            for cohort, use in [
                ("all", np.ones(n, bool)),
                ("stable", stable),
                ("quiet", same_mag),
                ("changed", changed),
                ("drew", drew),
                ("away", away),
                ("decrease", dec),
            ]:
                if not use.any():
                    continue
                loss, activation = losses[name]
                diff = loss[use] - losses[ref][0][use]
                mass = np.bincount(ids[use], minlength=ids.max() + 1)[sample].sum(1)
                sums = np.bincount(ids[use], weights=diff, minlength=ids.max() + 1)[sample].sum(1)
                lo, hi = np.quantile(sums[mass > 0] / mass[mass > 0], [0.025, 0.975])
                active = use & (y < 10)
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        reference=ref,
                        cohort=cohort,
                        players=use.sum(),
                        active=active.sum(),
                        nll=loss[use].mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        activation=activation[use].mean(),
                        target_total=(loss - activation)[active].sum(),
                        matching_decreases=(use & dec & (prior - ammo == burst[:, :2].sum(1))).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldammotiming16_scores.csv", index=False, float_format="%.10f")


def run(d, now, *args):
    return compare(d, now, *args, extension=partial(evaluate, now=now, extension=test), all_pairs=True)


if __name__ == "__main__":
    main(extension=run)
