"""At-kill and delayed trade alerts with one opportunity to call per round. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldinjurylandmark16 import OUT, data, degrees, evaluate, joint, rays, run


def study(
    d,
    z,
    ix,
    t,
    at,
    age,
    log,
    a,
    live,
    u,
    i,
    j,
    trade,
    actor,
    delay,
    initial,
    features,
    updated,
    aim,
    recent,
    *,
    extension=None,
):
    n = len(d)
    valid = (at + 8 < 64) & (at + 8 < z["remaining"][ix]) & (t + 8 < z["plant"][ix])
    cues = np.zeros_like(recent)
    for q, key in enumerate(z["r"][ix]):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t[q] - 8
        valid[q] &= not ((dt <= 0) & (dt > -8) & (kind == 1)).any()
        use = (dt <= 0) & (dt > -32) & (s >= 0) & (s < 10)
        for col, mask in enumerate([(kind == 2) & (gun == 1), kind == 3, (kind == 0) & (v == a[q]) & (hp > 0)]):
            ok = use & mask
            np.maximum.at(cues[q, :, col], s[ok].astype(int), np.exp(dt[ok] / 12))
    assert np.array_equal(valid & trade, trade & (delay > 8))
    e = np.flatnonzero(valid)
    loc = np.searchsorted(z["off"], at[e] + 8, side="right") - 1
    np.testing.assert_array_equal(at[e] + 8 - z["off"][loc], age[e])
    pose = np.zeros_like(z["x"][ix, 0])
    pose[e] = z["x"][ix[e], loc]
    assert (pose[e, a[e], 5] > 0).all() and (pose[:, :, 5][live & valid[:, None]] > 0).all()
    wall, fog = rays(d.iloc[e].reset_index(drop=True), pose[e], (t[e] + 8 - age[e] - z["start"][ix[e]]) / 64)
    clear = np.zeros_like(updated)
    clear[e] = wall & ~fog & (pose[e, :, 14, None] < 0.1)
    facing = np.exp(-degrees(pose) / 16)
    fresh = features(pose, clear, facing)
    was = updated[u, i, j]
    now = clear[u, i, j]
    full = np.c_[fresh, cues[u, i]]
    variants = dict(
        stale=initial,
        pose=np.c_[fresh, recent[u, i]],
        refresh=full,
        change=np.c_[full, was & now, was & ~now, ~was & now, aim[u, i, j] * was],
    )
    print("unresolved, trades, lost", len(e), trade[e].sum(), trade[~valid].sum())
    if extension is not None:
        return extension(d, t, u, i, actor, trade, delay, valid, initial, full)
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
        immediate = joint(initial, u, i, actor, blocks)[:, :10]
        # Fit only unresolved rows. Zero predictions on ineligible rows prevent alerts.
        eligible = valid[u]
        delayed = [(tr * valid * wt / wt[tr & valid].mean(), te) for tr, te in masks]
        probs = {k: joint(v[eligible], u[eligible], i[eligible], actor, delayed)[:, :10] for k, v in variants.items()}
        assert all(not p[~valid].any() for p in probs.values())
        w = wt * valid
        totals = np.bincount(ids, weights=w)
        loss = {k: (p.sum(1) - trade) ** 2 for k, p in probs.items()}
        for ref in ["stale", "pose", "change"]:
            diff = loss["refresh"] - loss[ref]
            sums = np.bincount(ids, weights=w * diff)
            low, high = np.quantile(sums[sample].sum(1) / totals[sample].sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    n=len(e),
                    positive=trade[e].sum(),
                    lost=trade[~valid].sum(),
                    model="refresh",
                    ref=ref,
                    brier=w @ loss["refresh"] / w.sum(),
                    reference=w @ loss[ref] / w.sum(),
                    delta=w @ diff / w.sum(),
                    low=low,
                    high=high,
                )
            )
        # Earliest qualifying forecast across all events, including overlapping windows.
        for name, options in dict(
            immediate=[(0, immediate)], wait=[(8, probs["refresh"])], both=[(0, immediate), (8, probs["refresh"])]
        ).items():
            label = np.tile(np.arange(n), len(options))
            lag = np.repeat([h for h, _ in options], n)
            p = np.vstack([v for _, v in options])
            mass = p.sum(1)
            for cut in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
                selected = np.flatnonzero(mass >= cut)
                idx = label[selected]
                order = selected[np.lexsort((-mass[selected], t[idx] + lag[selected], rounds[idx]))]
                take = order[np.unique(rounds[label[order]], return_index=True)[1]]
                good = take[trade[label[take]]]
                lead = delay[label[good]] - lag[good]
                assert (lead > 0).all()
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        cut=cut,
                        rounds=len(np.unique(rounds)),
                        positive_rounds=len(np.unique(rounds[trade])),
                        calls=len(take),
                        correct=len(good),
                        false=len(take) - len(good),
                        expected=mass[take].sum(),
                        actor_correct=(p[good].argmax(1) == actor[label[good]]).sum(),
                        lead_s=np.median(lead) / 64 if len(good) else None,
                        quarter=(lead >= 16).sum(),
                        half=(lead >= 32).sum(),
                    )
                )
    for tag, values in dict(scores=rows, calls=calls).items():
        pd.DataFrame(values).to_csv(OUT / f"worldinjurywait16_{tag}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=partial(run, extension=study), with_log="helpers"))
