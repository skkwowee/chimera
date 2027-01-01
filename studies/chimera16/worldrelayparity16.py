"""Exact opening kill. Predict a direct trade or a different equalizer next."""

import numpy as np
import pandas as pd
from worldrelaychoice16 import fit
from worldrelaytempo16 import OUT, inputs


def cohort(*, details=False, geometry=None):
    d, x, m, clear, angle = inputs()
    n = len(d)
    t = np.arange(n)
    k = d.k.to_numpy()
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    lead = np.full(n, 999)
    kind = np.zeros(n, int)
    change = np.zeros(n, int)
    for i, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, stamp, a, b, gun, evt, _ = log[lo:hi].T
        dt = stamp - row.tick
        future = (evt == 1) & (dt > 0) & (dt <= 320)
        if not future.any():
            continue
        lead[i] = dt[future].min()
        ids = np.flatnonzero(future & (dt == lead[i]))
        if len(ids) != 1:
            continue
        j = ids[0]
        assert 0 <= b[j] < 10 and b[j] != row.v
        change[i] = 1 if b[j] // 5 == row.v // 5 else -1
        if (
            gun[j]
            and 0 <= a[j] < 10
            and a[j] != row.v
            and a[j] // 5 == row.v // 5
            and 0 <= b[j] < 10
            and b[j] // 5 == row.k // 5
        ):
            kind[i] = 1 if b[j] == row.k else 2
    friends = (~m) & (x[:, :, 5] > 0)
    assert (friends.sum(1) == 5).all()
    near = np.exp(-np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3) / 600)
    focus = np.exp(-angle / 16)

    def pressure(mask):
        allowed = m[:, :, None] & mask[:, None, :]
        return np.column_stack(
            [(v * allowed).max((1, 2)) for v in (near, clear, focus, clear * focus, (clear * focus).transpose(0, 2, 1))]
        )

    def separate(actor):
        select = np.arange(10) == actor[:, None]
        return np.c_[pressure(select), pressure(friends & ~select)]

    base = np.c_[np.ones(n), k < 5, d.age / 100, x[t, k, 5] / 100, x[t, k, 7] / 5000, pressure(friends)]
    designs = dict(pool=base, actual=np.c_[base, separate(k)], swap=np.c_[base, separate(k // 5 * 5 + (k + 1) % 5)])
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    assert (teams.str.len() == 2).all()
    pair = teams.map(lambda v: "|".join(sorted(v))).to_numpy()
    if geometry is not None:
        designs["geometry"] = geometry(x, clear, angle, friends, m)
    if details:
        resources = np.column_stack(
            [(x[:, :, 5:8] * mask[:, :, None]).sum(1) / [100, 100, 5000] for mask in [friends, m]]
        )
        return d, lead, kind, designs, s, teams, pair, resources, change
    return d, lead, kind, designs, s, teams, pair


def run():
    d, lead, kind, designs, s, teams, pair = cohort()
    n = len(d)
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for horizon in [64, 192, 320]:
            y = np.where(lead <= horizon, kind, 0)
            eq = y > 0
            truth = np.eye(3)[y]
            preds = {}
            for name, z in designs.items():
                p = fit(z, eq, None, s, masks=masks)
                q = fit(z, y == 1, None, s, masks=[(tr & eq, te) for tr, te in masks])
                preds[name] = np.c_[1 - p, p * q, p * (1 - q)]
                np.testing.assert_allclose(preds[name].sum(1), 1)
            for j, task in enumerate(["joint", "trade", "other"]):

                def loss(name, j=j, preds=preds, truth=truth):
                    sq = (preds[name] - truth) ** 2
                    return sq[:, j] if j else sq.sum(1)

                prob = preds["actual"][:, j]
                calls = (prob >= 0.5) & (j > 0)
                hit = calls & (y == j)
                for ref in ["pool", "swap"]:
                    delta = loss("actual") - loss(ref)
                    boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            ticks=horizon,
                            task=task,
                            ref=ref,
                            n=n,
                            events=sum(y == j) if j else n,
                            expected=prob.sum() if j else n,
                            calls=calls.sum(),
                            false=sum(calls & ~hit),
                            early_hits=sum(hit & (lead >= 16)),
                            brier=loss("actual").mean(),
                            baseline=loss(ref).mean(),
                            delta=delta.mean(),
                            low=lo,
                            high=hi,
                        )
                    )
    df = pd.DataFrame(rows)
    print(df.query("ticks==192 and ref=='pool'").to_string(index=False))
    df.to_csv(OUT / "worldrelayparity16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
