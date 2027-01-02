"""Predict same-tick damage to the pre-shot crosshair candidate after a firing gap."""

import numpy as np
import pandas as pd
from crocoiteonairraw16 import OFF, OUT, ROOT, development
from crocoiteonairray16 import FILE
from recoverfield16 import degrees
from worldrelaypeekjointfocus16 import logistic


def sample():
    meta = development()[0]
    parts = []
    ix = np.searchsorted(OFF, [-8, -1])
    np.testing.assert_array_equal(OFF[ix], [-8, -1])
    for name in sorted((meta.series.astype(str) + "/" + meta.demo).unique()):
        with np.load(ROOT / (name.replace("/", "_") + ".npz")) as f:
            parts.append((f["r"], f["i"], f["t"], f["x"][:, ix]))
    key, i, t, poses = [np.concatenate(v) for v in zip(*parts)]
    old, x = poses.transpose(1, 0, 2, 3)
    r = np.arange(len(i))
    valid = (x[:, :, 5] > 0) & (np.arange(10) // 5 != i[:, None] // 5)
    err = np.where(valid, degrees(x)[r, i], np.inf)
    j = err.argmin(1)
    keep = valid.any(1) & (x[r, i, 5] > 0) & (old[r, i, 5] > 0)
    with np.load(FILE) as f:
        for field, col in [("r", key), ("i", i), ("t", t)]:
            np.testing.assert_array_equal(f[field], col)
        k = np.flatnonzero(f["off"] == -1).item()
        line = f["view"][r, k, i, j]
        smoke = f["veil"][r, k, i, j]
    with np.load(OUT / "popfire-local.npz") as f:
        q, tick, a, b, gun, kind, hp = f["events"].T
    good = (gun == 1) & (kind == 0) & (hp > 0) & (a >= 0) & (a < 10) & (b >= 0) & (b < 10) & (a // 5 != b // 5)

    def match(cols, events):
        return pd.MultiIndex.from_arrays(cols).isin(pd.MultiIndex.from_arrays([v[good] for v in events]))

    hit = match([key, t, i, j], [q, tick, a, b])
    anyhit = match([key, t, i], [q, tick, a])
    print("shots,excluded", len(r), sum(~keep))
    d = meta.iloc[key].reset_index(drop=True)
    d = d.assign(
        error=err[r, j],
        distance=np.linalg.norm(x[r, i, :3] - x[r, j, :3], axis=1),
        speed=np.linalg.norm(x[r, i, :3] - old[r, i, :3], axis=1),
        scope=x[r, i, 10],
        key=key,
        flash=x[r, i, 14],
        line=line,
        smoke=smoke,
        hit=hit,
        anyhit=anyhit,
    )
    return d.loc[keep].reset_index(drop=True)


def main():
    d = sample()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    assert (teams.str.len() == 2).all()
    pair = teams.map(lambda v: "|".join(sorted(v))).to_numpy()
    y = d.hit.to_numpy(copy=True)
    blind = d.flash >= 0.1
    wall = ~(d.line | d.smoke)
    groups = [
        ("all", d.error >= 0),
        ("clear", d.line & ~blind),
        ("smoke", d.smoke & ~blind),
        ("both", d.smoke & blind),
        ("flash", d.line & blind),
        ("wall", wall),
    ]
    counts = []
    for label, m in groups:
        for cap in [180, 5, 1]:
            sub = d[m & (d.error <= cap)]
            counts.append(
                dict(
                    group=label,
                    max_error=cap,
                    n=len(sub),
                    hit=sub.hit.sum(),
                    other=(sub.anyhit & ~sub.hit).sum(),
                    no_damage=(~sub.anyhit).sum(),
                )
            )
    table = pd.DataFrame(counts)
    table.to_csv(OUT / "worldrelaypeekshotaccuracy16_counts.csv", index=False)
    print(table.to_string(index=False))
    focus = np.exp(-d.error / 2)
    base = np.c_[
        np.ones(len(y)),
        focus,
        np.exp(-d.error / 8),
        np.exp(-d.error / 0.5),
        np.log1p(d.distance / 100),
        d.speed.clip(0, 40) / 25,
        d.scope,
        wall,
        focus * wall,
    ]
    designs = dict(base=base, utility=np.c_[base, d.smoke, blind, d.smoke * focus, blind * focus])
    matches = {}
    for label, m in groups:
        # Match within map and scope on alignment, range and displacement.
        pairs = []
        for _, g in d[m & (d.error <= 5)].groupby(["map", "scope"]):
            controls = g[~g.anyhit]
            if controls.empty:
                continue
            cols = ["error", "distance", "speed"]
            features = controls[cols].to_numpy()
            keys = controls.key.to_numpy()
            for h in g.index[g.hit]:
                cost = (((features - d.loc[h, cols].to_numpy(float)) / [0.5, 200, 10]) ** 2).sum(1)
                cost[keys == d.key.iloc[h]] = np.inf
                if cost.min() <= 1:
                    pairs.append((h, controls.index[cost.argmin()]))
        matches[label] = np.asarray(pairs, int).reshape(-1, 2).T
    rows = []
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for model, z in designs.items():
            p = logistic(z[:, None, :], y[:, None], masks)[:, 0]
            loss = (p - y) ** 2
            if model == "base":
                ref = loss
            for label, m in groups:
                boot = np.bincount(s, (loss - ref) * m, minlength=size)[draws].sum(1) / np.bincount(
                    s, m, minlength=size
                )[draws].sum(1)
                pos, neg = matches[label]
                rows.append(
                    dict(
                        split=name,
                        model=model,
                        group=label,
                        brier=loss[m].mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        observed=y[m].mean(),
                        forecast=p[m].mean(),
                        matched=len(pos),
                        correct_order=(p[pos] > p[neg]).sum(),
                        logloss=-np.log(np.where(y[m], p[m], 1 - p[m])).mean(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table[table.model == "utility"].round(6).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotaccuracy16_scores.csv", index=False)


if __name__ == "__main__":
    main()
