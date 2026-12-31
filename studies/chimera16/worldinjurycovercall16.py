"""Cover at kill time and first teammate damage before a competing death. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldinjurylandmark16 import OUT, data, degrees, evaluate, joint, rotate, run


def study(d, z, ix, t, at, age, log, a, live, u, i, j, trade, actor, delay, initial, features, updated, aim, recent):
    n = len(d)
    first = np.full(n, 999)
    who = np.full(n, 10)
    for q, key in enumerate(z["r"][ix]):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t[q]
        valid = (dt > 0) & (dt <= 64 - at[q]) & (dt < z["remaining"][ix[q]] - at[q]) & (tick < z["plant"][ix[q]])
        death = dt[valid & (kind == 1)].min(initial=999)
        if trade[q]:
            assert death == delay[q]
        hurt = (
            valid
            & (dt <= death)
            & (v == a[q])
            & (s >= 0)
            & (s < 10)
            & (s // 5 != a[q] // 5)
            & (kind == 0)
            & (gun == 1)
            & (hp > 0)
        )
        if hurt.any():
            first[q] = dt[hurt].min()
            sources = np.unique(s[hurt & (dt == first[q])]).astype(int)
            assert live[q, sources].all()
            if len(sources) == 1:
                who[q] = sources[0]
    hit = first <= 64
    print(
        "hits, ties, trade prehit, lethal tick, no gun hit",
        hit.sum(),
        (hit & (who == 10)).sum(),
        (trade & (first < delay)).sum(),
        (trade & (first == delay)).sum(),
        (trade & ~hit).sum(),
    )
    # Reconstruct kill-time pose only to rotate view angles at fixed locations.
    loc = np.searchsorted(z["off"], at, side="right") - 1
    p = z["x"][ix, loc].copy()
    assert initial.shape[1] == 18
    ready = (p[u, i, 8] > 0) & (p[u, i, 9] == 0)
    line = updated[u, i, j]
    f = aim[u, i, j]
    np.testing.assert_allclose(initial[:, 10:14], np.c_[line, f, line * f, line * f * ready])
    opponent = (np.arange(10) // 5 == a[:, None] // 5) & (np.arange(10) != a[:, None])
    other = (updated[u, i] * aim[u, i] * opponent[u]).max(1)
    strength = np.zeros((n, 10))
    strength[u, i] = line * f * ready
    peer = rotate(live)[u, i]
    p[u, i, 3:5] = p[u, peer, 3:5]
    wrong = np.exp(-degrees(p)[u, i, j] / 16)
    swap = initial.copy()
    swap[:, 11:14] = np.c_[wrong, line * wrong, line * wrong * ready]
    other_peer = (updated[u, peer] * aim[u, peer] * opponent[u]).max(1)
    other_line = (updated[u, i] & opponent[u]).any(1)
    models = dict(
        peer_other=np.c_[initial, other_peer, other_peer * line],
        line_other=np.c_[initial, other_line, other_line * line],
        base=initial[:, :10],
        line=np.c_[initial[:, :11], initial[:, 14]],
        update=initial,
        swap=swap,
        other=np.c_[initial, other, other * line],
    )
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
        probs = {k: joint(v, u, i, who, blocks)[:, :10] for k, v in models.items()}
        tradeprobs = {
            k: joint(models[k], u, i, actor, blocks)[:, :10] for k in ("update", "other", "peer_other", "line_other")
        }
        for task, preds, target in [("damage", probs, who != 10), ("trade", tradeprobs, trade)]:
            losses = {k: (v.sum(1) - target) ** 2 for k, v in preds.items()}
            totals = np.bincount(ids, weights=wt)
            pairs = [("update", k) for k in losses if k != "update"] + [
                ("other", "peer_other"),
                ("other", "line_other"),
            ]
            for model, ref in pairs:
                diff = losses[model] - losses[ref]
                sums = np.bincount(ids, weights=wt * diff)
                low, high = np.quantile(sums[sample].sum(1) / totals[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        n=n,
                        task=task,
                        positive=target.sum(),
                        model=model,
                        ref=ref,
                        brier=wt @ losses[model] / wt.sum(),
                        reference=wt @ losses[ref] / wt.sum(),
                        delta=wt @ diff / wt.sum(),
                        low=low,
                        high=high,
                    )
                )
        tradep = tradeprobs["update"]
        for name, score, cutoffs in [
            ("other_hit", probs["other"], [0.2, 0.4, 0.6]),
            ("hit", probs["update"], [0.2, 0.4, 0.6]),
            ("trade", tradep, [0.2, 0.4, 0.6]),
            ("angle", strength, [5, 10, 20]),
        ]:
            if name == "angle" and split != "series":
                continue
            mass = score.max(1) if name == "angle" else score.sum(1)
            for cut in cutoffs:
                selected = np.flatnonzero(mass >= (np.exp(-cut / 16) if name == "angle" else cut))
                order = selected[np.lexsort((-mass[selected], t[selected], rounds[selected]))]
                take = order[np.unique(rounds[order], return_index=True)[1]]
                good = take[who[take] != 10]
                named = good[score[good].argmax(1) == who[good]]
                tr = take[trade[take]]
                calls.append(
                    dict(
                        split="all" if name == "angle" else split,
                        model=name,
                        cut=cut,
                        calls=len(take),
                        positive_rounds=len(np.unique(rounds[who != 10])),
                        hits=len(good),
                        no_unique_hit=len(take) - len(good),
                        named=len(named),
                        trades=len(tr),
                        named_trades=(score[tr].argmax(1) == actor[tr]).sum(),
                        expected=mass[take].sum() if name != "angle" else None,
                        hit_s=np.median(first[good]) / 64 if len(good) else None,
                        named_quarter=(first[named] >= 16).sum(),
                        trade_s=np.median(delay[tr]) / 64 if len(tr) else None,
                        trade_pre_hit=(first[tr] < delay[tr]).sum(),
                    )
                )
    for name, values in dict(scores=rows, calls=calls).items():
        pd.DataFrame(values).to_csv(OUT / f"worldinjurycovercall16_{name}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=partial(run, extension=study), with_log="helpers"))
