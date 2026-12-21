"""Conditional first firearm hit given a damaging exchange by three seconds.

For each direction observe the opponent at t-0.5, and use the last 32-tick
bin ending there for gunfire, in-radius steps and HP loss. Compare how
the player turns toward that fixed bearing in the next half second, how
the player moves, and how that player turned before the cue bin. Match a
different live teammate to the same opponent as an ownership control.
Sight, smoke and impairment are sampled proxies. Shots are demo events.
Predictions are for spectator review. No inferred hearing or causation.
"""

import numpy as np
import pandas as pd
from gaplanehold16 import transfer
from gappairside16 import directional
from gapreadyfirst16 import readiness
from gapvoice16 import steps
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def reactions(h, r, i, j):
    n = len(h)
    live = h[:, -1, :, 5] > 0
    who = np.arange(10)
    peer = np.broadcast_to(who, live.shape).copy()
    for delta in range(4, 0, -1):
        candidate = 5 * (who // 5) + (who + delta) % 5
        peer = np.where(live[:, candidate], candidate, peer)
    with np.load(OUT / "pastview-local.npz") as z:
        seen = z["possible"][:, -2]
        smoke = z["smoke"][:, -2]
        blind = z["flash"][:, -2] > 0
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, -2] > 0
    step = steps(h, np.arange(n), np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 1])[:, -2] > 0
    hp = h[:, -3, :, 5] > h[:, -2, :, 5]
    x = h[:, -2]

    def response(a, b):
        delta = x[r, b, :3] - x[r, a, :3]
        delta[:, 2] += 45 - 14 * x[r, b, 11] - (64 - 18 * x[r, a, 11])
        unit = delta / np.linalg.norm(delta, axis=1).clip(min=1)[:, None]

        def align(t):
            yaw, pitch = np.deg2rad(h[r, t, a, 3:5]).T
            forward = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
            angle = np.degrees(np.arccos((forward * unit).sum(1).clip(-1, 1)))
            return np.exp(-angle / 20)

        current = align(-1) - align(-2)
        early = align(-3) - align(-4)
        movement = (h[r, -1, a, :3] - x[r, a, :3]) / 125
        approach = (movement * unit).sum(1).clip(-2, 2)
        return np.c_[current, early, approach]

    def observer(a, b):
        cue = np.c_[seen[r, a, b], step[r, b, a], fire[r, b], hp[r, a], smoke[r, a, b], blind[r, a]].astype("f")
        act = response(a, b)
        other = response(peer[r, a], b)
        return (
            np.c_[cue, act, other[:, 0]],
            cue * act[:, 0, None],
            cue * act[:, 1, None],
            cue * act[:, 2, None],
            cue * other[:, 0, None],
        )

    left = observer(i, j)
    right = observer(j, i)
    return {
        k: (a - b).astype("f")
        for k, a, b in zip(["history", "turn", "before", "approach", "peer"], left, right, strict=True)
    }


def evaluate(d, n, r, i, j, tick, features, split):
    test = r >= n if split == "extra" else r < n
    a, b = tick.T
    truth = a < b
    valid = a != b
    partitions = transfer(d, n) if split == "extra" else folds(d, split == "maps")
    pred = {k: np.full(len(r), np.nan) for k in features}
    for _, name, tr, te in partitions:
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        train = np.flatnonzero(np.isin(r, tr) & valid)
        check = np.flatnonzero(np.isin(r, te))
        assert np.isnan(pred["history"][check]).all()
        for k, blocks in features.items():
            x = np.column_stack([v[train] for v in blocks])
            xt = np.column_stack([v[check] for v in blocks])
            sc = StandardScaler().fit(x)
            model = LogisticRegression(C=0.03, max_iter=400).fit(sc.transform(x), truth[train])
            assert model.n_iter_.max() < 400
            pred[k][check] = model.predict_proba(sc.transform(xt))[:, 1]
    assert all(np.array_equal(test, np.isfinite(v)) for v in pred.values())
    pred = {k: v[test] for k, v in pred.items()}
    base = "gapallocready" if split == "extra" else "gapreadyfirst"
    with np.load(OUT / f"{base}-{split}-local.npz") as f:
        for k, v in dict(r=r, i=i, j=j).items():
            np.testing.assert_array_equal(f[k], v[test])
        np.testing.assert_allclose(pred["ready"], f["history"], atol=1e-6)
    np.savez_compressed(OUT / f"gapallocreact-{split}-local.npz", r=r[test], i=i[test], j=j[test], **pred)
    g = pd.factorize(d.series.iloc[r[test]])[0]
    m = g.max() + 1
    boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=10000)
    masks = dict(all=valid[test], late=valid[test] & (tick[test].min(1) >= 64))
    rows = []
    for scope, keep in masks.items():
        gr = g[keep]
        y = truth[test][keep]
        den = boot @ np.bincount(gr, minlength=m)
        loss = {k: (v[keep] - y) ** 2 for k, v in pred.items()}
        for k, err in loss.items():
            row = dict(
                split=split,
                scope=scope,
                model=k,
                pairs=len(gr),
                series=m,
                brier=err.mean(),
                accuracy=((pred[k][keep] > 0.5) == y).mean(),
            )
            for ctrl in ("ready", "history", "peer", "before"):
                gain = loss[ctrl] - err
                sims = (boot @ np.bincount(gr, gain, minlength=m)) / den
                low, high = np.quantile(sims, [0.025, 0.975])
                row.update({ctrl + "_gain": gain.mean(), ctrl + "_low": low, ctrl + "_high": high})
            rows.append(row)
    return rows


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    live = h[:, -1, :, 5] > 0
    r, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    j += 5
    base = np.c_[directional(h, r, i, j)["forward"], readiness(h, r, i, j)["history"]]
    add = reactions(h, r, i, j)
    history = [base, add.pop("history")]
    features = dict(ready=[base], history=history, **{k: [*history, v] for k, v in add.items()})
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    tick = np.c_[gun[r, i, j, 0], gun[r, j, i, 0]]
    tick = np.where((tick > 0) & (tick <= 192), tick, 193)
    rows = []
    for split in ("teams", "maps", "extra"):
        rows.extend(evaluate(d, n, r, i, j, tick, features, split))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapallocreact.csv", index=False)
    print(out.query("scope=='all'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
