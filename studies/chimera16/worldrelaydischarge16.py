"""Distinguish first discharge from first damage at new trade angles."""

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaycontact16 import OUT, choose, evaluate, run


def project(frame, base, now, prev, dt, v, k, reverse, aim, label, when, s, sample):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    n = len(frame)
    shot = np.full(n, 4)
    wait = np.full(n, 999)
    converted = np.zeros(n, bool)
    multi = np.zeros(n, bool)
    for j, key in enumerate(frame.key):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, a, b, gun, kind, hp = log[lo:hi].T
        lag = tick - frame.contact_tick.iloc[j]
        stop = frame.contact_stop.iloc[j]
        valid = (lag > 0) & (tick <= stop) & (gun == 1)
        fire = valid & (kind == 2)
        times = np.array([lag[fire & (a == slot)].min(initial=999) for slot in [v[j], k[j]]])
        start = times.min()
        wait[j] = start
        if start == 999:
            if stop < frame.contact_tick.iloc[j] + 192 - round(base[j, 1] * 128):
                shot[j] = 3
            continue
        if times[0] == times[1]:
            shot[j] = 2
            continue
        shot[j] = times.argmin()
        shooter, target = (v[j], k[j]) if shot[j] == 0 else (k[j], v[j])
        next_fire = lag[fire & (a == shooter) & (lag > start)].min(initial=999)
        hit = valid & (kind == 0) & (a == shooter) & (hp > 0) & (lag >= start) & (lag < next_fire) & (lag <= start + 2)
        multi[j] = len(np.unique(b[hit])) > 1
        converted[j] = (hit & (b == target)).any()
    rows = []
    for h, name in enumerate(["helper", "killer", "tie", "exit", "silent"]):
        sel = shot == h
        rows.append(
            dict(
                first=name,
                n=sel.sum(),
                converted=converted[sel].sum(),
                multi=multi[sel].sum(),
                helper_first=sum(sel & (label == 0)),
                killer_first=sum(sel & (label == 1)),
                other_first=sum(sel & (label == 2)),
                tie_or_exit_or_silent=sum(sel & (label >= 3)),
                median_ticks=np.median(wait[sel]) if h < 3 and sel.any() else np.nan,
            )
        )
    counts = pd.DataFrame(rows)
    print(counts.to_string(index=False), flush=True)
    assert counts.n.sum() == 662
    groups = np.unique(frame.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    teams = frame.pair.str.split("|", regex=False)
    x = np.c_[base, aim]
    branch = np.minimum(shot, 2)

    def predict(y, num, folds, sel):
        design = (x[:, None, None, :] * np.eye(num)[None, :, :, None]).reshape(n, num, -1)
        truth = np.eye(num)[y]
        assert all((tr & sel).any() for tr, _ in folds)
        return choose(design, np.ones_like(truth, bool), sel, truth, wt, folds, np.ones((1, design.shape[-1])))[0]

    def boot(w):
        return np.bincount(s, weights=w * wt, minlength=sample.shape[1])[sample].sum(1)

    prior = pd.read_csv(Path(__file__).parent / "development/worldrelaycontact16_scores.csv")
    out = []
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
            assert not np.isin(s[tr], s[te]).any()
            folds.append((tr, te))
        all_rows = np.ones(n, bool)
        first = predict(branch, 3, folds, all_rows)
        for task, y, num in [("damage", label, 6), ("conversion", np.where(converted, shot, 2), 3)]:
            target = np.eye(num)[y]
            direct = predict(y, num, folds, all_rows)
            if task == "damage":
                staged = sum(first[:, j, None] * predict(y, num, folds, branch == j) for j in range(3))
                ref = prior.query("split==@split and model=='all'").brier.iloc[0]
                np.testing.assert_allclose(np.average(((direct - target) ** 2).sum(1), weights=wt), ref, atol=1e-6)
            else:
                c = np.column_stack(
                    [first[:, j] * predict(converted.astype(int), 2, folds, branch == j)[:, 1] for j in range(2)]
                )
                staged = np.c_[c, 1 - c.sum(1)]
            np.testing.assert_allclose(staged.sum(1), 1, atol=1e-6)
            for name, p in [("direct", direct), ("staged", staged)]:
                err = ((p - target) ** 2).sum(1)
                diff = err - ((direct - target) ** 2).sum(1)
                lo, hi = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
                width = 3 if task == "damage" else 2
                prob = p[:, :width].max(1)
                order = np.argsort(-prob)
                calls = order[np.sort(np.unique(groups[order], return_index=True)[1])[:100]]
                hits = calls[p[calls, :width].argmax(1) == y[calls]]
                out.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        brier=np.average(err, weights=wt),
                        delta=np.average(diff, weights=wt),
                        low=lo,
                        high=hi,
                        expected=prob[calls].sum(),
                        hits=len(hits),
                        median_ticks=np.median((when if task == "damage" else wait)[hits]),
                    )
                )
    scores = pd.DataFrame(out)
    print(scores.to_string(index=False))
    for suffix, table in [("counts", counts), ("scores", scores)]:
        table.to_csv(OUT / f"worldrelaydischarge16_{suffix}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run(partial(evaluate, project=project))
