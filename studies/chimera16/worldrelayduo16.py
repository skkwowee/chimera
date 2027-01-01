"""First firearm damage from another opponent to a helper after +32. Development only."""

import numpy as np
import pandas as pd
from worldrelayland16 import OUT, degrees, run
from worldrelaytrade16 import read
from worldrelaywho16 import choose


def evaluate(clock, d, lead, i, pose, helpers, others, clear, death, trader, log, series, sample, *, delayed=None):
    if clock != 32:
        return
    tick = d.clock.to_numpy() + lead + clock
    end = read()["remaining"][d.source_row.to_numpy()] - 8 - lead - clock
    n = len(d)
    live = others[:, :, None] & helpers[:, None, :]
    first = np.full_like(live, 999, dtype=int)
    hurt = np.zeros_like(live)
    cues = np.zeros((4, n, 10))
    for k, key in enumerate(d.key):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, t, a, v, g, kind, hp = log[lo:hi].T
        dt = t - tick[k]
        ok = (a >= 0) & (a < 10)
        damage = ok & (v >= 0) & (v < 10) & (kind == 0) & (hp > 0) & (g == 1)
        before = damage & (dt > -32) & (dt <= 0)
        hurt[k, a[before], v[before]] = True
        after = damage & (dt > 0) & (dt <= min(64, end[k]))
        np.minimum.at(first[k], (a[after], v[after]), dt[after])
        for shift in [0, 32]:
            for col, mask in enumerate([(kind == 2) & (g == 1), kind == 3]):
                sel = ok & mask & (dt + shift > -32) & (dt + shift <= 0)
                np.maximum.at(cues[col + shift // 16, k], a[sel], np.exp((dt[sel] + shift) / 16))
    keep = live.any((1, 2))
    r = np.flatnonzero(keep)
    # Pack at most four attackers x four helpers.
    u = np.argsort(~others[r], axis=1)[:, :4]
    w = np.argsort(~helpers[r], axis=1)[:, :4]
    idx = (r[:, None, None], u[:, :, None], w[:, None, :])
    rev = (idx[0], idx[2], idx[1])
    edge = live[idx]
    assert edge.sum() == live.sum()
    times = np.where(edge, first[idx], 999)
    when = times.min((1, 2))
    hit = (times == when[:, None, None]) & (times < 999)
    count = hit.sum((1, 2))
    unique = count == 1
    truth = np.c_[(hit & unique[:, None, None]).reshape(len(r), 16), count == 0, count > 1]
    valid = np.c_[edge.reshape(len(r), 16), np.ones((len(r), 2), bool)]
    assert truth.sum() == len(r) and valid[truth].all()
    aim = np.exp(-degrees(pose) / 16)
    near = np.exp(-np.linalg.norm(pose[:, :, None, :3] - pose[:, None, :, :3], axis=-1) / 600)

    def both(x):
        return [
            np.broadcast_to(x[r[:, None], u][:, :, None], edge.shape),
            np.broadcast_to(x[r[:, None], w][:, None, :], edge.shape),
        ]

    base = [
        near[idx],
        clear[idx],
        aim[idx],
        aim[rev],
        clear[idx] * aim[idx],
        clear[rev] * aim[rev],
        hurt[idx],
        hurt[rev],
        *both(pose[:, :, 5] / 100),
        *both(pose[:, :, 7] / 5000),
    ]
    x = np.stack(base + [item for z in cues for item in both(z)], axis=-1)
    if delayed is not None:
        return delayed(
            d,
            lead,
            clock,
            pose,
            helpers,
            others,
            r,
            idx,
            edge,
            when,
            count,
            truth,
            end,
            x[:, :, :, :-4],
            series[r],
            sample,
        )
    design = np.zeros((len(r), 18, x.shape[-1] + 2))
    design[:, :16, 2:] = x.reshape(len(r), 16, -1)
    design[:, 16, 0] = 4
    design[:, 17, 1] = 4
    masks = np.ones((5, design.shape[-1]))
    masks[:4, -4:] = 0
    masks[0, -8:] = 0
    masks[1, -6:] = 0
    masks[2, -8:-6] = 0
    masks[4, -8:-4] = 0
    series = series[r]
    group = np.unique(d.key.to_numpy()[r], return_inverse=True)[1]
    wt = 1 / np.bincount(group)[group]
    fresh = ~((hurt[idx] | hurt[rev]) & edge).any((1, 2))
    rows = []
    names = d.pair.iloc[r].str.split("|", regex=False)
    for split, fold in [
        ("series", series % 5),
        ("maps", np.unique(d["map"].to_numpy()[r], return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy()[r], return_inverse=True)[1]),
    ]:
        folds = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not np.isin(series[tr], series[te]).any()
            folds.append((tr, te))
        preds = choose(design, valid, np.ones(len(r), bool), truth, wt, folds, masks)
        p = preds[3, :, :16].reshape(-1, 4, 4)
        outer = p.sum(2, keepdims=True) * p.sum(1, keepdims=True) / p.sum((1, 2), keepdims=True)
        np.testing.assert_allclose(outer.sum(1), p.sum(1), atol=1e-7)
        np.testing.assert_allclose(outer.sum(2), p.sum(2), atol=1e-7)
        independent = np.c_[outer.reshape(-1, 16), preds[3, :, 16:]]
        ref = ((truth - preds[3]) ** 2).sum(1)
        for name, q in zip(
            ["base", "fire", "step", "both", "shift", "independent"], [*preds, independent], strict=True
        ):
            loss = ((truth - q) ** 2).sum(1)
            best = q[:, :16].argmax(1)
            prob = q[np.arange(len(r)), best]
            right = truth[np.arange(len(r)), best]
            for subset, sel in [("all", np.ones(len(r), bool)), ("fresh", fresh)]:
                weight = wt * sel

                def boot(x, weight=weight, series=series):
                    return np.bincount(series, weights=x * weight, minlength=sample.shape[1])[sample].sum(1)

                lo, hi = np.quantile(boot(loss - ref) / boot(1), [0.025, 0.975])
                calls = sel & (prob >= 0.3)
                rows.append(
                    dict(
                        split=split,
                        subset=subset,
                        model=name,
                        n=sel.sum(),
                        unique=sum(unique & sel),
                        ties=sum((count > 1) & sel),
                        brier=np.average(loss, weights=weight),
                        delta=np.average(loss - ref, weights=weight),
                        low=lo,
                        high=hi,
                        correct=sum(right & sel),
                        calls=calls.sum(),
                        expected=prob[calls].sum(),
                        hits=sum(right & calls),
                        lead=np.median(when[right & calls]) if (right & calls).any() else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    print(out.query("split=='series' or subset=='all'").to_string(index=False))
    out.to_csv(OUT / "worldrelayduo16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run(evaluate)
