"""Rank live helpers before a known firearm impact. Evaluate replies and historical round features separately."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from retaliatescore16 import evaluate
from routeeconomy16 import features
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    c = np.load(OUT / "retaliate-local.npz")
    e = c["event"]
    r, j = np.where((e[..., 0] > 0) & (e[..., 5] == 0))
    age, i, _, hp, _, _ = e[r, j].T
    t = 15 - age // 32
    s = np.arange(10)
    x = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, 15 - age // 8]
    a = np.arange(len(r))
    ally = (s // 5 == j[:, None] // 5) & (s != j[:, None]) & (x[..., 5] > 0)
    ok = (ally.sum(1) >= 2) & (x[a, i, 5] > 0) & (x[a, j, 5] > 0)
    r, j, i, t, x, ally, hp = (q[ok] for q in (r, j, i, t, x, ally, hp))
    a = np.arange(len(r))
    ans = c["answer"][r, j]
    reply = (ans[:, :, 1] > 0) & ally
    active = (ans[:, :, 3] > 0) & ally
    engaged = (ans[:, :, 4] > 0) & ally
    quiet = ~(active | engaged).any(1)
    sight = np.load(OUT / "pastview-local.npz")["possible"]
    seen = sight[r, t - 8, :, i] & ally
    past = sight[r, t - 9, :, i] & ally
    rotated = np.take_along_axis(seen, peer_index(ally), axis=1)
    v = x[a, i, None, :3] - x[:, :, :3]
    dist = np.linalg.norm(v, axis=2)
    spacing = np.linalg.norm(x[a, j, None, :3] - x[:, :, :3], axis=2)
    yaw = abs((np.degrees(np.arctan2(v[:, :, 1], v[:, :, 0])) - x[:, :, 3] + 180) % 360 - 180)
    pitch = abs(-np.degrees(np.arctan2(v[:, :, 2], np.linalg.norm(v[:, :, :2], axis=2))) - x[:, :, 4])
    aim = np.hypot(yaw, pitch)

    def pick(value):
        return np.where(ally, value, np.inf).argmin(1)

    choices = dict(
        nearest=pick(spacing),
        range=pick(dist),
        aim=pick(aim),
        fire=pick(np.where(active, ans[:, :, 3], 33) + aim / 360),
        sight=pick(aim - 360 * seen),
        previous=pick(aim - 360 * past),
        rotated=pick(aim - 360 * rotated),
    )
    recent = ((16 - t) * 32 - e[r, j, 0]) <= 8
    unique = seen.sum(1) == 1
    rows = []

    def record(split, name, k, mask, brier=None):
        hit = reply[a, k]
        for label, z in dict(
            all=mask,
            recent=mask & recent & unique,
            unique=mask & unique,
            quiet=mask & unique & quiet,
            disagree=mask & unique & (choices["aim"] != choices["sight"]),
        ).items():
            rows.append(
                dict(
                    split=split,
                    model=name,
                    subset=label,
                    events=z.sum(),
                    responses=reply[z].any(1).sum(),
                    correct=hit[z].sum(),
                    brier=brier if label == "all" else np.nan,
                )
            )

    for name, k in choices.items():
        for g, mask in [("scored", r < n), ("extra", r >= n)]:
            record(g, name, k, mask)
    u, p = np.where(ally)
    y = reply[u, p]
    z = np.stack([dist / 1000, spacing / 1000, aim / 60, np.exp(-aim / 10), active, engaged, x[:, :, 5] / 100], 2)[u, p]
    audit = []
    reverse = sight[r, t - 8, i, :]
    for split in ("teams", "maps"):
        losses = {}
        for name, f in dict(
            context=z,
            view=np.c_[z, seen[u, p]],
            rotate=np.c_[z, rotated[u, p]],
            old=np.c_[z, past[u, p]],
            reverse=np.c_[z, reverse[u, p]],
            mutual=np.c_[z, reverse[u, p], seen[u, p]],
        ).items():
            pred = np.full(ally.shape, -1.0)
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(r[u], tr)
                test = np.isin(r[u], te)
                assert not (train & test).any()
                if test.any():
                    pred[u[test], p[test]] = (
                        LogisticRegression(max_iter=400).fit(f[train], y[train]).predict_proba(f[test])[:, 1]
                    )
            scored = r[u] < n
            prob = pred[u[scored], p[scored]]
            assert (prob > 0).all()
            losses[name] = (prob - y[scored]) ** 2
            record(split, name, pred.argmax(1), r < n, losses[name].mean())
        ids = pd.factorize(d.series.to_numpy()[r[u[scored]]])[0]
        counts = np.bincount(ids)
        draws = np.random.default_rng(16).integers(len(counts), size=(5000, len(counts)))
        for name, control in [("view", "context"), ("view", "rotate"), ("view", "old"), ("mutual", "reverse")]:
            gain = losses[control] - losses[name]
            totals = np.bincount(ids, weights=gain)
            draws_gain = totals[draws].sum(1) / counts[draws].sum(1)
            lo, hi = np.quantile(draws_gain, [0.025, 0.975])
            audit.append(
                dict(
                    split=split,
                    model=name,
                    control=control,
                    candidates=len(ids),
                    series=len(counts),
                    improved=(totals > 0).sum(),
                    gain=gain.mean(),
                    lower=lo,
                    upper=hi,
                )
            )
    pd.DataFrame(audit).to_csv(OUT / "helpcontrast.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "helprank.csv", index=False)
    state, pre = features(d, h)

    def pack(*items):
        v = np.zeros((len(d), len(items)))
        np.add.at(v, r, np.column_stack(items) * np.where(j < 5, 1.0, -1.0)[:, None])
        return v

    base = np.c_[
        state["clock_linear"],
        pack(
            np.ones(len(r)),
            ally.sum(1),
            hp == 0,
            quiet,
            seen.sum(1),
            active.sum(1),
            engaged.sum(1),
            np.exp(-aim[a, choices["aim"]] / 10),
        ),
    ]
    common = np.c_[base, pack(reply.any(1))]
    models = dict(base=base, common=common)
    for name, k in choices.items():
        models[name] = np.c_[common, pack(reply[a, k])]
    evaluate(d, models, pre, np.bincount(r, minlength=len(d)) > 0, "helpwins.csv")


if __name__ == "__main__":
    main()
