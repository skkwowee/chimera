"""Projected target alignment at sampled openings. Development only."""

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaycontact16 import OUT, choose, degrees, evaluate, run


def project(frame, base, now, prev, dt, v, k, reverse, aim, label, when, s, sample):
    n = len(frame)
    t = np.arange(n)
    assert n == 662 and (dt > 0).all()
    for actor in [v, k]:
        assert (prev[t, actor, 5] > 0).all()
    delta = (now[:, :, :3] - prev[:, :, :3]) * (0.125 / dt[:, None, None])

    def align(change, mirror=False):
        out = []
        for a, b in [(v, k), (k, v)]:
            pose = now.astype(float)
            pose[t, b, :3] += change[t, b]
            if mirror:
                d = now[t, b, :2] - now[t, a, :2]
                pose[t, a, 3] = 2 * np.rad2deg(np.arctan2(d[:, 1], d[:, 0])) - now[t, a, 3]
            out.append(degrees(pose)[t, a, b])
        return np.stack(out, axis=1)

    angle = align(delta * 0)
    np.testing.assert_allclose(angle, align(delta * 0, True), atol=0.001)

    def focus(z):
        return np.exp(-z / 5) * np.c_[np.ones(n), reverse]

    lateral = delta[:, :, [1, 0, 2]] * [-1, 1, 1]
    variants = [angle, align(delta), align(-delta), align(lateral), align(delta, True)]
    x = np.c_[base, aim, np.concatenate([focus(z) for z in variants], axis=1)]
    names = ["current", "tight", "forward", "reverse", "lateral", "mirror"]
    mask = np.ones((len(names), x.shape[1]))
    mask[:, -10:] = 0
    mask[1:, -10:-8] = 1
    for j in range(2, 6):
        mask[j, x.shape[1] - 10 + 2 * (j - 1) : x.shape[1] - 8 + 2 * (j - 1)] = 1
    score(frame, x, names, mask, label, when, s, sample, "worldrelayahead16", "forward")


def score(frame, x, names, mask, label, when, s, sample, prefix, reference):
    n = len(frame)
    groups = np.unique(frame.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    teams = frame.pair.str.split("|", regex=False)
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelaycontact16_scores.csv")
    late = (label < 3) & (when >= 16)
    delayed = np.where(late, label + 6, label)
    print("outcomes", np.bincount(delayed), flush=True)

    def boot(x):
        return np.bincount(s, weights=wt * x, minlength=sample.shape[1])[sample].sum(1)

    rows = []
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
        for task, classes, labels in [("any", 6, label), ("late", 9, delayed)]:
            target = np.eye(classes)[labels]
            design = (x[:, None, None, :] * np.eye(classes)[None, :, :, None]).reshape(n, classes, -1)
            pred = choose(
                design, np.ones_like(target, bool), np.ones(n, bool), target, wt, folds, np.tile(mask, (1, classes))
            )
            if task == "late":
                pred = pred[:, :, 6:]
                target = target[:, 6:]
            loss = ((pred - target) ** 2).sum(2)
            if task == "any":
                ref = prior.query("split==@split and model=='all'").brier.iloc[0]
                np.testing.assert_allclose(np.average(loss[0], weights=wt), ref, atol=1e-6)
            for name, p, err in zip(names, pred, loss, strict=True):
                diff = err - loss[names.index(reference)]
                lo, hi = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
                prob = p[:, :3].max(1)
                order = np.argsort(-prob)
                calls = order[np.sort(np.unique(groups[order], return_index=True)[1])[:100]]
                hits = calls[target[calls, p[calls, :3].argmax(1)] > 0]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        n=n,
                        events=target[:, :3].sum(),
                        brier=np.average(err, weights=wt),
                        **{"minus_" + reference: np.average(diff, weights=wt)},
                        low=lo,
                        high=hi,
                        expected=prob[calls].sum(),
                        hits=len(hits),
                        median_ticks=np.median(when[hits]),
                    )
                )
    out = pd.DataFrame(rows)
    print(out.query("split=='series' or model in ['tight','forward']").to_string(index=False))
    out.to_csv(OUT / f"{prefix}_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run(partial(evaluate, project=project))
