"""Development only. Given a hypothetical unique first kill in three seconds,
does that killer score the very next death within two more seconds?

Any cause counts. A tied second death or earlier round end is a failure.
Conditional scores are for every live cross-side pair in gaplanes order,
column 0 for a T opener and 1 for a CT opener. Actual opener identity
selects training examples and diagnostic scores only. No future death
or time enters the features. Refit within outer folds for downstream fitting.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def opening(h):
    live = h[:, -1, :, 5] > 0
    with np.load(OUT / "outcomes-local.npz") as data:
        delay, who = data["when"].astype(int), data["who"].astype(int)
    when = np.where(delay > 0, delay, 999)
    assert (delay <= 320).all()
    r = np.arange(len(h))
    j, k, third = when.argsort(1)[:, :3].T
    a, b, c = when[r, j], when[r, k], when[r, third]
    i = who[r, j]
    ok = (a <= 192) & (a < b) & (i >= 0) & (i < 10) & (i // 5 != j // 5)
    i = i.clip(0, 9)
    ok &= live[r, i] & live[r, j]
    double = ok & (b < c) & (b - a <= 128) & (when[r, i] > b) & (who[r, k] == i)
    double &= live[r, k] & (j // 5 == k // 5)
    return np.where(ok, i, -1), np.where(ok, j, -1), double


def features(d, h, row, shooter, victim):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    pos = x[:, :, :3]
    shift = pos - h[:, -2, :, :3]
    shift *= np.minimum(1, 125 / np.linalg.norm(shift, axis=2, keepdims=True).clip(min=1))
    seen = np.load(OUT / "pastview-local.npz")["possible"][:, -1].copy()
    aim = np.exp(-degrees(x) / 15)
    kind, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    count = live.reshape(-1, 2, 5).sum(2)
    peer = np.tile(np.arange(10), (len(h), 1))
    for a in range(10):
        for step in range(4, 0, -1):
            q = a // 5 * 5 + (a + step) % 5
            peer[live[:, q], a] = q
    for start in range(0, len(row), 40000):
        z = slice(start, start + 40000)
        r, i, j = row[z], shooter[z], victim[z]
        rr = r[:, None]
        k = j[:, None] // 5 * 5 + np.arange(5)
        keep = live[rr, k] & (k != j[:, None])
        ii = i[:, None]
        near = np.exp(-np.linalg.norm(pos[rr, k] - pos[rr, ii], axis=2) / 800)
        group = np.exp(-np.linalg.norm(pos[rr, k] - pos[r, j][:, None], axis=2) / 600)
        base = np.column_stack(
            [
                count[r, i // 5],
                keep.sum(1),
                i < 5,
                d.seconds.to_numpy()[r],
                x[r, 0, 13],
                x[r, i, 5],
                x[r, i, 7],
                ready[r, i],
                ammo[r, i].clip(0, 40),
                kind[r, i] == 4,
                x[r, j, 5],
                x[r, j, 7],
                np.linalg.norm(pos[r, i] - pos[r, j], axis=1),
                aim[r, i, j],
                aim[r, j, i],
                seen[r, i, j],
                seen[r, j, i],
                (keep * near).max(1),
                (keep * group).max(1),
                (keep * aim[rr, ii, k]).max(1),
                (keep * aim[rr, k, ii]).max(1),
                (keep * seen[rr, ii, k]).sum(1),
                (keep * seen[rr, k, ii]).sum(1),
                (keep * ready[rr, k]).sum(1),
                (keep * (100 - x[rr, k, 5])).max(1),
                (keep * x[rr, k, 7]).sum(1),
            ]
        )

        def cluster(actor, sign, r=r, rr=rr, j=j, k=k, keep=keep):
            # Straight-line half-second extrapolation, no wall clipping or claim of visibility.
            center = pos[r, actor] + sign * shift[r, actor]
            first = pos[r, j] + sign * shift[r, j] - center
            rest = pos[rr, k] + sign * shift[rr, k] - center[:, None]
            first /= np.linalg.norm(first, axis=1, keepdims=True).clip(min=1)
            dist = np.linalg.norm(rest, axis=2)
            dot = (rest * first[:, None]).sum(2) / dist.clip(min=1)
            narrow = np.exp(-np.degrees(np.arccos(dot.clip(-1, 1))) / 12) * keep
            return np.c_[
                narrow.max(1),
                narrow.sum(1),
                (narrow * np.exp(-dist / 800)).max(1),
                (narrow * seen[rr, actor[:, None], k]).max(1),
            ]

        other = peer[r, i]
        blocks = [base, cluster(i, 0), cluster(i, 1), cluster(i, -1), cluster(other, 0), cluster(other, 1)]
        if start == 0:
            values = np.empty((len(row), sum(b.shape[1] for b in blocks)), np.float32)
        values[z] = np.column_stack(blocks)
    assert np.isfinite(values).all()
    return values, base.shape[1]


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    live = h[:, -1, :, 5] > 0
    r, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    j += 5
    row = np.repeat(r, 2)
    a, b = np.c_[i, j].ravel(), np.c_[j, i].ravel()
    killer, dead, double = opening(h)
    actual = (a == killer[row]) & (b == dead[row])
    np.testing.assert_array_equal(row[actual], np.flatnonzero(killer >= 0))
    eligible = live.reshape(-1, 2, 5).sum(2)[row, b // 5] >= 2
    assert eligible[actual][double[killer >= 0]].all()
    values, p = features(d, h, row, a, b)
    forms = dict(
        base=np.s_[:p],
        angle=np.s_[: p + 4],
        forward=np.s_[: p + 8],
        reverse=np.r_[: p + 4, p + 8 : p + 12],
        wrong=np.r_[:p, p + 12 : p + 20],
        wrong_angle=np.r_[:p, p + 12 : p + 16],
    )
    rows = []
    for split in ("teams", "maps", "extra"):
        test = r >= n if split == "extra" else r < n
        predictions = {name: np.zeros(len(row)) for name in forms}
        seen = np.zeros(len(d), bool)
        partitions = transfer(d, n) if split == "extra" else folds(d, split == "maps")
        for _, name, tr, te in partitions:
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            assert not seen[te].any()
            seen[te] = True
            train = np.flatnonzero(actual & eligible & np.isin(row, tr))
            check = np.flatnonzero(eligible & np.isin(row, te))
            xt, xe = values[train], values[check]
            for key, cols in forms.items():
                scale = StandardScaler().fit(xt[:, cols])
                model = LogisticRegression(C=0.03, max_iter=500)
                model.fit(scale.transform(xt[:, cols]), double[row[train]])
                assert model.n_iter_.max() < 500
                predictions[key][check] = model.predict_proba(scale.transform(xe[:, cols]))[:, 1]
        np.testing.assert_array_equal(seen[r], test)
        scores = {k: v.reshape(-1, 2)[test] for k, v in predictions.items()}
        np.savez_compressed(OUT / f"gapcascade-{split}-local.npz", r=r[test], i=i[test], j=j[test], **scores)
        at = np.flatnonzero(actual & seen[row])
        truth = double[row[at]]
        g = pd.factorize(d.series.iloc[row[at]])[0]
        m = g.max() + 1
        w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
        loss = {k: (v[at] - truth) ** 2 for k, v in predictions.items()}
        for scope, use in dict(all=np.ones(len(at), bool), possible=eligible[at]).items():
            den = w @ np.bincount(g[use], minlength=m)
            for key, ref in [
                ("base", "base"),
                ("angle", "base"),
                ("angle", "wrong_angle"),
                ("forward", "base"),
                ("forward", "angle"),
                ("forward", "wrong"),
                ("forward", "reverse"),
                ("wrong", "base"),
                ("reverse", "base"),
            ]:
                diff = (loss[ref] - loss[key])[use]
                sample = (w @ np.bincount(g[use], diff, minlength=m)) / den
                lo, hi = np.quantile(sample, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        ref=ref,
                        n=use.sum(),
                        doubles=truth[use].sum(),
                        rate=truth[use].mean(),
                        forecast=predictions[key][at[use]].mean(),
                        brier=loss[key][use].mean(),
                        gain=diff.mean(),
                        low=lo,
                        high=hi,
                    )
                )
        print(split, len(at), truth.sum(), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapcascade.csv", index=False)
    print(out.query("scope=='all' and model=='forward'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
