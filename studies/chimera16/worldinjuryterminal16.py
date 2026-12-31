"""Audit round-end damage and trade labels at identical preplant shooter finishes. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldinjurylandmark16 import OUT, data, evaluate, joint, run


def study(d, z, ix, t, at, age, log, a, live, u, i, j, trade, actor, delay, initial, features, updated, aim, recent):
    n = len(d)
    end = z["remaining"][ix] - at
    assert (end > 0).all()
    loc = np.searchsorted(z["off"], at, side="right") - 1
    alive = z["x"][ix, loc, :, 5] > 0
    labels = np.full((2, 2, n), 10)
    times = np.full_like(labels, 999)
    for q, key in enumerate(z["r"][ix]):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t[q]
        gone = (dt <= 0) & (dt > -at[q]) & (kind == 1) & (v >= 0) & (v < 10)
        alive[q, v[gone].astype(int)] = False
        enemy = (s >= 0) & (s < 10) & (s // 5 != a[q] // 5)
        for inclusive in (0, 1):
            valid = (dt > 0) & (dt <= 64 - at[q]) & (dt < end[q] + inclusive) & (tick < z["plant"][ix[q]])
            death = dt[valid & (kind == 1)].min(initial=999)
            next_death = valid & (kind == 1) & (dt == death)
            if next_death.sum() == 1 and (next_death & enemy & (v == a[q])).any():
                labels[inclusive, 1, q] = s[next_death].item()
                times[inclusive, 1, q] = death
            hurt = valid & (dt <= death) & (v == a[q]) & enemy & (kind == 0) & (gun == 1) & (hp > 0)
            if hurt.any():
                first = dt[hurt].min()
                sources = np.unique(s[hurt & (dt == first)])
                if len(sources) == 1:
                    labels[inclusive, 0, q] = sources[0]
                    times[inclusive, 0, q] = first
    for h in range(2):
        for k in range(2):
            ids0 = np.flatnonzero(labels[k, h] < 10)
            invalid = ids0[~live[ids0, labels[k, h, ids0]]]
            print(
                "not live", k, h, len(invalid), "original victim", (labels[k, h, invalid] == z["j"][ix[invalid]]).sum()
            )
            labels[k, h, invalid] = 10
            times[k, h, invalid] = 999
    np.testing.assert_array_equal(labels[0, 1], actor)
    assert (labels[0, 0] < 10).sum() == 523
    np.testing.assert_array_equal(times[0, 1, trade], delay[trade])
    changed = labels[0] != labels[1]
    assert (labels[0][changed] == 10).all()
    assert (times[1] == end[None, :])[changed].all()
    allies = (np.arange(10) // 5 == a[:, None] // 5) & alive
    count = allies.sum(1)
    solo = count == 1
    assert (count >= 1).all()
    enemy = allies.copy()
    enemy[np.arange(n), a] = False
    alternate = (updated[u, i] * aim[u, i] * enemy[u]).max(1)
    context = np.c_[initial, count[u] / 5, solo[u], solo[u] * initial[:, 12]]
    for h in range(2):
        print(
            "strict, inclusive, added solo, solo cases",
            (labels[0, h] < 10).sum(),
            (labels[1, h] < 10).sum(),
            (changed[h] & solo).sum(),
            solo.sum(),
        )
        ok = labels[1, h] < 10
        assert live[ok, labels[1, h, ok]].all()
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    names = d.pair.str.split("|", regex=False)
    rows = []
    calls = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not np.isin(ids[te], ids[tr]).any()
            masks.append((tr, te))
        train, test = map(np.stack, zip(*masks, strict=True))
        assert (test.sum(0) == 1).all()
        print(split, len(masks), flush=True)

        blocks = [(tr * wt / wt[tr].mean(), te) for tr, te in masks]
        for h, task in enumerate(("damage", "trade")):
            strict, y = labels[:, h]
            event = times[1, h]
            target = y < 10
            pred = {
                name: joint(feat, u, i, label, blocks)[:, :10]
                for name, feat, label in [
                    ("strict", initial, strict),
                    ("inclusive", initial, y),
                    ("context", context, y),
                    ("alternate", np.c_[context, alternate, alternate * initial[:, 10]], y),
                ]
            }
            for name, p in pred.items():
                assert not p[~live].any()
                mass = p.sum(1)
                for cut in [0.2, 0.4, 0.6]:
                    eligible = np.flatnonzero(mass >= cut)
                    order = eligible[np.lexsort((-mass[eligible], t[eligible], rounds[eligible]))]
                    take = order[np.unique(rounds[order], return_index=True)[1]]
                    good = take[target[take]]
                    calls.append(
                        dict(
                            split=split,
                            task=task,
                            model=name,
                            cut=cut,
                            positive_rounds=len(np.unique(rounds[target])),
                            calls=len(take),
                            correct=len(good),
                            false=len(take) - len(good),
                            expected=mass[take].sum(),
                            named=(p[good].argmax(1) == y[good]).sum(),
                            terminal=changed[h, good].sum(),
                            lead_s=np.median(event[good]) / 64 if len(good) else None,
                            quarter=(event[good] >= 16).sum(),
                        )
                    )
            for group, mask in [("all", np.ones(n, bool)), ("solo", solo), ("multiple", ~solo)]:
                w = wt * mask
                total = np.bincount(ids, weights=w)
                losses = {k: (v.sum(1) - target) ** 2 for k, v in pred.items()}
                for model, ref in [("inclusive", "strict"), ("context", "inclusive"), ("alternate", "context")]:
                    diff = losses[model] - losses[ref]
                    sums = np.bincount(ids, weights=w * diff)
                    low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            group=group,
                            n=mask.sum(),
                            positive=target[mask].sum(),
                            added=changed[h, mask].sum(),
                            model=model,
                            ref=ref,
                            brier=w @ losses[model] / w.sum(),
                            reference=w @ losses[ref] / w.sum(),
                            delta=w @ diff / w.sum(),
                            low=low,
                            high=high,
                            expected=pred[model][mask].sum(),
                            expected_ref=pred[ref][mask].sum(),
                        )
                    )
    for tag, values in dict(scores=rows, calls=calls).items():
        pd.DataFrame(values).to_csv(OUT / f"worldinjuryterminal16_{tag}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=partial(run, extension=study), with_log="helpers"))
