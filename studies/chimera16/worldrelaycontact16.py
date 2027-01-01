"""First damage after sampled opening. Development only."""

import numpy as np
import pandas as pd
from worldrelayland16 import OUT, degrees, rays, read, run
from worldrelaywho16 import choose


def evaluate(clock, d, lead, i, pose, helpers, others, clear, death, trader, log, series, sample, *, project=None):
    if clock:
        return
    t = np.arange(len(d))
    blocked = helpers & ~clear[t, :, i]
    assert blocked.sum() == 8897
    z = read()
    src = d.source_row.to_numpy()
    end = z["remaining"][src] - 8 - lead
    offset = z["off"][None, :] - 8 - lead[:, None]
    stop = np.minimum(death[t, i], end)
    r, h = np.where((offset > 0) & (offset <= 128) & (offset < stop[:, None]) & blocked.any(1)[:, None])
    live = z["x"][src[r], h]
    stamp = offset[r, h]
    seconds = (z["tick"][src[r]] + z["off"][h] - z["start"][src[r]]) / 64
    wall, smoke = rays(d.iloc[r].reset_index(drop=True), live, seconds)
    sight = wall & ~smoke & (live[:, :, 14, None] < 0.1)
    rec, v = np.where(blocked[r] & (death[r] > stamp[:, None]) & sight[np.arange(len(r)), :, i[r]])
    _, first = np.unique(10 * r[rec] + v, return_index=True)
    rec, v = rec[first], v[first]
    a = r[rec]
    k = i[a]
    delay = stamp[rec]
    current = live[rec]
    start = d.clock.to_numpy()[a] + lead[a]
    label = np.full(len(a), 5)
    when = np.full(len(a), 999)
    recent = np.zeros((len(a), 4))
    for l, key in enumerate(d.key.to_numpy()[a]):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, att, vic, gun, kind, hp = log[lo:hi].T
        dt = tick - start[l]
        deadline = min(192, stop[a[l]], death[a[l], v[l]])
        dmg = (kind == 0) & (hp > 0) & (gun == 1) & (att >= 0) & (att < 10) & (dt >= 0) & (dt <= deadline)
        races = [
            (att == v[l]) & (vic == k[l]),
            (att == k[l]) & (vic == v[l]),
            (att // 5 == k[l] // 5) & (att != k[l]) & (vic == v[l]),
        ]
        times = np.array([dt[dmg & test].min(initial=999) for test in races])
        lag = dt - delay[l]
        for j, slot in enumerate([v[l], k[l]]):
            for b, cue in enumerate([(kind == 2) & (gun == 1), kind == 3]):
                recent[l, 2 * j + b] = np.exp(lag[cue & (att == slot) & (lag <= 0) & (lag > -32)] / 16).max(initial=0)
        if times.min() <= delay[l]:
            label[l] = -1
        elif times.min() < 999:
            label[l] = times.argmin() if (times == times.min()).sum() == 1 else 3
            when[l] = times.min() - delay[l]
        elif deadline < 192:
            label[l] = 4
    valid = label >= 0
    print("openings, prior hits, outcomes", len(a), sum(~valid), np.bincount(label[valid], minlength=6), flush=True)
    idx = np.arange(len(a))
    opponents = (
        (current[:, :, 5] > 0)
        & (np.arange(10) // 5 == k[:, None] // 5)
        & (np.arange(10) != k[:, None])
        & (death[a] > delay[:, None])
    )
    other_access = opponents & sight[rec, :, v]
    reverse = sight[rec, k, v]
    distance = np.linalg.norm(current[idx, v, :3] - current[idx, k, :3], axis=1)
    prev = z["x"][src[a], h[rec] - 1]
    dt = (z["off"][h[rec]] - z["off"][h[rec] - 1]) / 64
    speed = np.linalg.norm(current[:, :, :3] - prev[:, :, :3], axis=-1) / dt[:, None]
    base = np.c_[
        np.ones(len(a)) * 3,
        delay / 128,
        np.exp(-distance / 600),
        reverse,
        other_access.sum(1),
        opponents.sum(1) / 4,
        current[idx, v, 5] / 100,
        current[idx, k, 5] / 100,
        current[idx, v, 7] / 5000,
        current[idx, k, 7] / 5000,
        speed[idx, v] / 250,
        speed[idx, k] / 250,
        recent,
    ]

    def align(p):
        aim = np.exp(-degrees(p) / 16)
        return np.c_[aim[idx, v, k], aim[idx, k, v] * reverse, (aim[idx, :, v] * other_access).max(1)]

    if project is not None:
        return project(
            d.iloc[a[valid]]
            .reset_index(drop=True)
            .assign(
                contact_index=h[rec][valid],
                contact_tick=(start + delay)[valid],
                contact_stop=(start + np.minimum(192, np.minimum(stop[a], death[a, v])))[valid],
            ),
            base[valid],
            current[valid],
            prev[valid],
            dt[valid],
            v[valid],
            k[valid],
            reverse[valid],
            align(current)[valid],
            label[valid],
            when[valid],
            series[a[valid]],
            sample,
        )
    frozen = current.copy()
    frozen[:, :, 3:5] = prev[:, :, 3:5]
    x = np.c_[base, align(current), align(frozen)][valid]
    names = ["geometry", "helper", "killer", "duel", "all", "frozen"]
    masks = np.ones((len(names), x.shape[1]))
    masks[:, -6:] = 0
    masks[1, -6] = 1
    masks[2, -5] = 1
    masks[3, -6:-4] = 1
    masks[4, -6:-3] = 1
    masks[5, -3:] = 1
    design = (x[:, None, None, :] * np.eye(6)[None, :, :, None]).reshape(len(x), 6, -1)
    masks = np.tile(masks, (1, 6))
    target = np.eye(6)[label[valid]]
    frame = d.iloc[a[valid]].reset_index(drop=True)
    groups = np.unique(frame.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    s = series[a[valid]]
    teams = frame.pair.str.split("|", regex=False)
    rows = []

    def boot(x):
        return np.bincount(s, weights=wt * x, minlength=sample.shape[1])[sample].sum(1)

    for split, fold in [
        ("series", s % 5),
        ("maps", np.unique(frame["map"], return_inverse=True)[1]),
        ("teams", np.unique(frame.pair, return_inverse=True)[1]),
    ]:
        folds = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "teams":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not np.isin(s[tr], s[te]).any()
            folds.append((tr, te))
        pred = choose(design, np.ones_like(target, bool), np.ones(len(x), bool), target, wt, folds, masks)
        loss = ((pred - target) ** 2).sum(2)
        for name, p, err in zip(names, pred, loss, strict=True):
            diff = err - loss[4]
            lo, hi = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
            prob = p[:, :3].max(1)
            order = np.argsort(-prob)
            calls = order[np.sort(np.unique(groups[order], return_index=True)[1])[:100]]
            hits = calls[p[calls, :3].argmax(1) == label[valid][calls]]
            rows.append(
                dict(
                    split=split,
                    model=name,
                    n=len(x),
                    rounds=frame.key.nunique(),
                    brier=np.average(err, weights=wt),
                    minus_all=np.average(diff, weights=wt),
                    low=lo,
                    high=hi,
                    expected=prob[calls].sum(),
                    hits=len(hits),
                    median_ticks=np.median(when[valid][hits]),
                )
            )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "worldrelaycontact16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run(evaluate)
