"""Can nearby demo cues and CT support predict timely defuse starts?"""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapbrake16 import OUT, compare, folds, prepare
from crocoiteeuclaseaixtapbudget16 import forecasts
from fuseclock16 import rounds


def features(d, o, z, mate):
    x = o["x"]
    u = o["u"]
    j = np.arange(len(u))
    events = np.zeros((len(u), 32, 10, 2), bool)
    found = np.zeros(len(u), bool)
    for r, start, _, frames, e in rounds(d):
        ix = np.flatnonzero(o["r"] == r)
        if not len(ix):
            continue
        t = o["tick"][ix] - start
        assert (t >= 32).all()
        np.testing.assert_allclose(frames[t], x[ix, -1])
        events[ix] = e[t[:, None] + np.arange(-31, 1)][:, :, :, [4, 6]]
        found[ix] = True
    assert found.all()
    pos = x[:, -1, :, 2:5]
    gap = np.linalg.norm(pos - pos[j, u, None], axis=2)
    live = x[:, -1, :, 0] > 0
    assert live[:, :5].any(1).all()
    enemy = np.where(live[:, :5], gap[:, :5], np.inf).argmin(1)
    wrong = np.where(live[:, :5], gap[:, :5], -1).argmax(1)
    near = np.exp(-gap[j, enemy] / 800)
    partner = mate != u

    def fields(slot, end):
        cue = events[j, end - 16 : end, slot].any(1) * near[:, None]
        ally = events[j, end - 16 : end, mate].any(1) * partner[:, None]
        p = x[j, end, mate]
        yaw, pitch = np.deg2rad(p[:, 5:7]).T
        look = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        vec = x[j, end, slot, 2:5] - p[:, 2:5]
        aim = partner * (look * vec).sum(1) / np.linalg.norm(vec, axis=1).clip(1)
        return np.c_[cue, ally, aim, aim * cue[:, 0], aim * cue[:, 1]]

    f = fields(enemy, 32)
    base = z["path"]
    print("reads, nearby gun, step, different enemy", len(j), (f[:, :2] > 0).sum(0), (enemy != wrong).sum())
    return dict(
        path=base,
        gun=np.c_[base, f[:, 0]],
        step=np.c_[base, f[:, 1]],
        enemy=np.c_[base, f[:, :2]],
        support=np.c_[base, f[:, 2:5]],
        joint=np.c_[base, f],
        prior=np.c_[base, fields(enemy, 16)],
        wrong=np.c_[base, fields(wrong, 32)],
    )


def main():
    b, d, r, ids, lag, delay, y, z, source = prepare(features)
    series = np.unique(d.iloc[r].series, return_inverse=True)[1]
    inner = np.random.default_rng(981).permutation(series.max() + 1)[series] % 4
    rows, rates = [], []
    for k, tr, te in folds(b, source):
        train = tr[np.unique(te)]
        fold = np.searchsorted(np.unique(te), te)
        losses = {}
        for name, x in z.items():
            scores, peaks = forecasts(x, train, fold, inner, r, ids, lag, delay)
            timely = y[ids] & (delay[ids] >= lag + 32)
            losses[name] = np.c_[(scores - timely) ** 2]
            maximum = np.zeros(len(r))
            np.maximum.at(maximum, ids, scores)
            cuts = np.array([np.sort(p[m])[-round(m.sum() * 0.35)] for p, m in zip(peaks, train, strict=True)])
            for mode, cut in [("nested", cuts[fold]), ("review", np.full(len(r), np.sort(maximum)[-93]))]:
                hits = np.flatnonzero(scores >= cut[ids])
                ix, first = np.unique(ids[hits], return_index=True)
                lead = delay[ix] - lag[hits[first]]
                good = y[ix] & (lead >= 32)
                rates.append(
                    dict(
                        split=k[:-1],
                        model=name,
                        mode=mode,
                        alerts=len(ix),
                        timely=good.sum(),
                        late=(y[ix] & ~good).sum(),
                        false_alerts=(~y[ix]).sum(),
                        median_ticks=np.median(lead[good]),
                    )
                )
        pairs = [(name, "path") for name in ["gun", "step", "enemy", "support", "joint"]] + [
            ("joint", "prior"),
            ("joint", "wrong"),
        ]
        for t in [-1, 0, 16, 32, 48, 64]:
            compare(
                rows,
                d,
                r[ids],
                lag >= 0 if t == -1 else lag == t,
                t,
                "all" if t == -1 else "eligible",
                k[:-1],
                losses,
                pairs,
                ["timely"],
            )
    for name, values in [("tapcue", rows), ("tapcuerates", rates)]:
        pd.DataFrame(values).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
