"""After a teammate dies, forecast each survivor's first enemy hit and own death. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldinjurylandmark16 import OUT, data, degrees, evaluate, joint, rotate, run
from worldpreaim16 import fit


def study(d, z, ix, t, at, age, log, a, live, u, i, j, trade, actor, delay, initial, features, clear, aim, recent):
    n = len(u)
    r = np.arange(n)
    loc = np.searchsorted(z["off"], at, side="right") - 1
    pose = z["x"][ix, loc].copy()
    earlier = np.searchsorted(z["off"], z["off"][loc] - 8)
    old = z["x"][ix, earlier]
    np.testing.assert_array_equal(z["off"][loc] - z["off"][earlier], np.full(len(d), 8))
    target = np.full(n, 10)
    death = np.full(n, 999)
    inclusive = np.zeros(n, bool)
    first = np.full(n, 999)
    damage = np.zeros((n, 10))
    for h, q in enumerate(u):
        key = z["r"][ix[q]]
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t[q]
        gone = (dt <= 0) & (dt > -at[q]) & (kind == 1) & (v >= 0) & (v < 10)
        pose[q, v[gone].astype(int), 5] = 0
        future = (dt > 0) & (dt <= 64 - at[q]) & (dt < z["remaining"][ix[q]] - at[q]) & (tick < z["plant"][ix[q]])
        death[h] = dt[future & (kind == 1) & (v == i[h])].min(initial=999)
        inclusive[h] = (
            (dt > 0)
            & (dt <= 64 - at[q])
            & (dt <= z["remaining"][ix[q]] - at[q])
            & (tick < z["plant"][ix[q]])
            & (kind == 1)
            & (v == i[h])
        ).any()
        hurt = (kind == 0) & (gun == 1) & (hp > 0) & (s >= 0) & (s < 10) & (v >= 0) & (v < 10) & (s // 5 != v // 5)
        past = hurt & (v == i[h]) & (dt <= 0) & (dt > -32)
        np.maximum.at(damage[h], s[past].astype(int), np.exp(dt[past] / 12))
        hit = hurt & future & (s == i[h]) & (dt <= death[h])
        if hit.any():
            first[h] = dt[hit].min()
            dst = np.unique(v[hit & (dt == first[h])])
            if len(dst) == 1:
                target[h] = dst[0]
    enemies = (pose[u, :, 5] > 0) & (np.arange(10) // 5 == j[:, None] // 5)
    hit = target < 10
    assert enemies[r[hit], target[hit]].all()
    g, k = np.where(enemies)
    q = u[g]
    h = i[g]
    line = clear[q, h, k]
    reverse = clear[q, k, h]
    f = aim[q, h, k]
    back = aim[q, k, h]
    near = np.exp(-np.linalg.norm(pose[q, h, :3] - pose[q, k, :3], axis=1) / 600)
    common = np.c_[
        np.ones(len(g)),
        (64 - at[q]) / 64,
        age[q] / 8,
        pose[q, h, 5] / 100,
        pose[q, k, 5] / 100,
        k == a[q],
        near,
        line,
        reverse,
        recent[q, h, 0],
        recent[q, k, 0],
        initial[g, 9],
    ]

    def angles(source):
        temp = pose.copy()
        temp[:, :, 3:5] = source
        return np.exp(-degrees(temp)[q, h, k] / 16)

    swap = angles(pose[np.arange(len(d))[:, None], rotate(live), 3:5])
    prior = angles(old[:, :, 3:5])

    def directed(face):
        return np.c_[common, face, line * face, back, reverse * back]

    models = dict(
        base=common,
        aim=np.c_[common, f, line * f],
        both=directed(f),
        swap=directed(swap),
        prior=directed(prior),
        history=np.c_[directed(f), prior, line * (f - prior), damage[g, k]],
    )

    def pool(v):
        out = np.zeros(n)
        np.maximum.at(out, g, v)
        return out

    def risk(face):
        return np.c_[
            np.ones(n),
            (64 - at[u]) / 64,
            age[u] / 8,
            pose[u, i, 5] / 100,
            initial[:, 9],
            enemies.sum(1) / 5,
            pool(near),
            pool(reverse),
            pool(back * reverse),
            pool(recent[q, k, 0] * reverse),
            pool(face * line),
            pool(face * line * reverse * back),
        ]

    count = live.sum(1)[u]
    solo = count == 1
    print("solo, deaths", solo.sum(), int((death[solo] <= 64).sum()))
    context = np.c_[count / 4, solo, solo * pool(line * f), solo * pool(line * f * reverse * back)]
    np.testing.assert_allclose(swap[solo[g]], f[solo[g]])
    risks = dict(
        adjusted=np.c_[risk(f), context],
        adjusted_swap=np.c_[risk(swap), context],
        adjusted_base=np.c_[risk(f)[:, :-2], context],
        base=risk(f)[:, :-2],
        both=risk(f),
        swap=risk(swap),
        prior=risk(prior),
        history=np.c_[risk(f), pool(line * (f - prior)), pool(damage[g, k])],
    )
    multiple = hit & (enemies.sum(1) > 1)
    exposed = hit & (np.bincount(g, weights=line, minlength=n) >= 2)
    died = death <= 64
    assert inclusive[died].all()
    print("including end tick, solo", inclusive.sum(), inclusive[solo].sum())
    print(
        "helpers, hits, ties, multiple, exposed, killer, deaths",
        n,
        hit.sum(),
        ((first < 999) & ~hit).sum(),
        multiple.sum(),
        exposed.sum(),
        (target == j).sum(),
        died.sum(),
    )
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / (np.bincount(rounds[live.any(1)])[rounds[u]] * live.sum(1)[u])
    rounds = rounds[u]
    d = d.iloc[u].reset_index(drop=True)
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
        probs = {name: joint(v, g, k, target, blocks) for name, v in models.items()}
        for task, group in [
            ("joint", np.ones(n, bool)),
            ("identity", multiple),
            ("exposed", exposed),
            ("death", np.ones(n, bool)),
            ("death_inclusive", np.ones(n, bool)),
        ]:
            w = wt * group
            totals = np.bincount(ids, weights=w)
            losses = {}
            top = {}
            outcome = inclusive if task == "death_inclusive" else died
            if task.startswith("death"):
                fatal = {name: fit(v, outcome, None, ids, masks=masks, sample_weight=wt) for name, v in risks.items()}
            for name, p in (fatal if task.startswith("death") else probs).items():
                if task.startswith("death"):
                    losses[name] = (p - outcome) ** 2
                elif task == "joint":
                    losses[name] = ((p - np.eye(11)[target]) ** 2).sum(1)
                else:
                    norm = p[:, :10] / p[:, :10].sum(1, keepdims=True).clip(1e-30)
                    losses[name] = ((norm - np.eye(11)[target, :10]) ** 2).sum(1)
                    top[name] = (norm.argmax(1)[group] == target[group]).sum()
            for ref in losses:
                if ref == "both":
                    continue
                model = "adjusted" if ref in ("adjusted_swap", "adjusted_base") else "both"
                diff = losses[model] - losses[ref]
                sums = np.bincount(ids, weights=w * diff)
                low, high = np.quantile(sums[sample].sum(1) / totals[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        n=group.sum(),
                        model=model,
                        ref=ref,
                        brier=w @ losses[model] / w.sum(),
                        reference=w @ losses[ref] / w.sum(),
                        delta=w @ diff / w.sum(),
                        low=low,
                        high=high,
                        correct=top.get(model),
                        other_correct=top.get(ref),
                    )
                )
        p = probs["both"][:, :10]
        mass = p.max(1)
        for cut in [0.2, 0.4, 0.6]:
            eligible = np.flatnonzero(mass >= cut)
            order = eligible[np.lexsort((-mass[eligible], t[u[eligible]], rounds[eligible]))]
            take = order[np.unique(rounds[order], return_index=True)[1]]
            good = take[target[take] == p[take].argmax(1)]
            calls.append(
                dict(
                    split=split,
                    cut=cut,
                    calls=len(take),
                    correct=len(good),
                    false=len(take) - len(good),
                    expected=mass[take].sum(),
                    other=(target[good] != j[good]).sum(),
                    positive_rounds=len(np.unique(rounds[hit])),
                    lead_s=np.median(first[good]) / 64 if len(good) else None,
                    quarter=(first[good] >= 16).sum(),
                )
            )
    for name, values in dict(scores=rows, calls=calls).items():
        pd.DataFrame(values).to_csv(OUT / f"worldinjurytarget16_{name}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=partial(run, extension=study), with_log="helpers"))
