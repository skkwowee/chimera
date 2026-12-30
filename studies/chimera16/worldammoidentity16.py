"""Ammo and held firearm identity at the opening clock. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldlinehit16 import OUT, compare, main
from worldteamtrade16 import joint


def evaluate(d, k, r, src, dst, first, open_line, x, *, now, extension=None, with_time=False):
    parts = []
    for j in range(4):
        with np.load(OUT / f"camelliacue-{j}-local.npz") as z:
            parts.append([z[key] for key in ("kills", "x", "weapon")])
    kills, pose, item = [np.concatenate(v) for v in zip(*parts, strict=True)]
    where = pd.MultiIndex.from_arrays(kills[:, :3].T)
    # Tied kills elsewhere can share a killer and tick. Only unique openers qualify.
    keep = ~where.duplicated(keep=False)
    where = where[keep]
    pose, item = pose[keep], item[keep]
    take = where.get_indexer(pd.MultiIndex.from_arrays([d.trigger_row, d.trigger_tick, k]))
    assert (take >= 0).all()
    pose, item = pose[take], item[take]
    np.testing.assert_array_equal(pose[:, 1][:, :, [5, 8]], now[:, :, [5, 8]])
    groups, g = np.unique(r * 10 + src, return_inverse=True)
    rid, s = groups // 10, groups % 10
    n = len(groups)
    t = np.full(n, 99)
    np.minimum.at(t, g, first)
    early = (t[g] == first) & (first < 99)
    unique = early & (np.bincount(g[early], minlength=n)[g] == 1)
    y = np.full(n, 10)
    y[g[unique]] = dst[unique]
    assert (y < 10).sum() == 789
    old, weapon = item[rid, :, s].T
    prior, ammo = pose[rid, :, s, 8].T
    stable = (old == weapon) & (weapon != "") & (prior > 0) & (ammo > 0) & (pose[rid, :, s, 9] == 0).all(1)
    unchanged = stable & (prior == ammo)
    print(
        "stable,unchanged,nonpositive recognized,unrecognized",
        stable.sum(),
        unchanged.sum(),
        ((ammo <= 0) & (weapon != "")).sum(),
        (weapon == "").sum(),
    )
    if extension is not None:
        return extension(
            d, rid, s, pose, old, weapon, prior, ammo, stable, x, g, dst, y, **({"first": first} if with_time else {})
        )
    onehot = np.eye(len(np.unique(weapon)))[np.unique(weapon, return_inverse=True)[1]]

    def amount(v):
        return np.c_[v.clip(0, 30) / 30, v <= 0]

    controls = np.c_[onehot, pose[rid, 1, s, 9:11]]
    series = d.series.to_numpy()[rid]
    ids = np.unique(series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"].to_numpy()[rid], return_inverse=True)[1])]:
        preds = {}
        for name, block in dict(
            base=controls[:, :0],
            prior=amount(prior),
            ammo=amount(ammo),
            weapon=controls,
            combined=np.c_[controls, amount(ammo)],
            lagged=np.c_[controls, amount(prior)],
        ).items():
            p = joint(np.c_[x, block[g]], g, dst, y, series, fold)
            preds[name] = -np.log(p[np.arange(n), y])
        for name, ref in [
            ("prior", "base"),
            ("ammo", "base"),
            ("ammo", "prior"),
            ("weapon", "base"),
            ("combined", "weapon"),
            ("combined", "lagged"),
            ("combined", "ammo"),
        ]:
            for cohort, use in [
                ("all", np.ones(n, bool)),
                ("stable", stable),
                ("unchanged", unchanged),
                ("opener", s == k[rid]),
                ("other", s != k[rid]),
            ]:
                loss = preds[name][use]
                diff = loss - preds[ref][use]
                mass = np.bincount(ids[use], minlength=ids.max() + 1)
                sums = np.bincount(ids[use], weights=diff, minlength=len(mass))
                lo, hi = np.quantile(sums[sample].sum(1) / mass[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        reference=ref,
                        cohort=cohort,
                        players=use.sum(),
                        active=(y[use] < 10).sum(),
                        nonpositive=(ammo[use] <= 0).sum(),
                        recognized_nonpositive=((weapon[use] != "") & (ammo[use] <= 0)).sum(),
                        nll=loss.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldammoidentity16_scores.csv", index=False, float_format="%.10f")


def run(d, now, *args):
    return compare(d, now, *args, extension=partial(evaluate, now=now), all_pairs=True)


if __name__ == "__main__":
    main(extension=run)
