"""Joint vs factored next victim with nested first-call thresholds."""

import numpy as np
import pandas as pd
from worldrelaytarget16 import OUT, observations, rotate
from worldrelaywho16 import choose


def inputs():
    d, m, x, i, j, aim, clear, fire, step, y, when, early = observations()
    r = np.flatnonzero(~early)
    n = len(r)
    t = np.arange(n)
    v = j[r]
    k = i[r]
    other = m[r]
    frame = d.iloc[r].reset_index(drop=True)
    groups = np.unique(frame.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    s = np.unique(frame.series, return_inverse=True)[1]
    alt = np.argsort(~other, axis=1)[:, :4]
    ok = other[t[:, None], alt]
    assert ok.sum() == other.sum()
    angles = aim[r, k, :]
    seen = clear[r, k, :]
    dist = np.linalg.norm(x[r, :, :3] - x[r, k, None, :3], axis=2)
    feat = np.stack(
        [
            np.exp(-dist / 600),
            angles,
            seen,
            seen * angles,
            clear[r, :, k] * aim[r, :, k],
            fire[r],
            step[r],
            x[r, :, 5] / 100,
        ],
        axis=2,
    )
    candidates = feat[t[:, None], alt]
    state = np.c_[
        np.ones(n) * 4, feat[t, v], (candidates * ok[:, :, None]).max(1), fire[r, k], x[r, k, 5] / 100, ok.sum(1) / 4
    ]
    # Six branches are switch, repeat, quiet, tied, death exit and round exit.
    code = np.where(y[r] < 0, 1 - y[r], (y[r] == v).astype(int))
    event = code == 0
    identity = (alt == y[r, None]) & ok
    assert event.sum() == 150 and np.array_equal(identity.any(1), event)
    return frame, groups, wt, s, state, candidates, ok, code, identity, when[r]


def run():
    frame, groups, wt, s, state, candidates, ok, code, identity, when = inputs()
    n = len(frame)
    t = np.arange(n)
    fold = s % 5
    event = code == 0
    target = np.c_[identity, np.eye(6)[code, 1:]]
    active = np.c_[ok, np.ones((n, 5), bool)]
    gate = (state[:, None, None, :] * np.eye(6)[None, :, :, None]).reshape(n, 6, -1)
    full = np.concatenate([gate[:, [0, 0, 0, 0, 1, 2, 3, 4, 5]], np.pad(candidates, ((0, 0), (0, 5), (0, 0)))], axis=2)

    def fit(rows, splits):
        assert all((event[rows][tr]).any() and not np.isin(s[rows][tr], s[rows][te]).any() for tr, te in splits)

        def model(a, b, c, e):
            return choose(a[rows], b[rows], e[rows], c[rows], wt[rows], splits, np.ones((1, a.shape[-1])))[0]

        allrows = np.ones(n, bool)
        joint = model(full, active, target, allrows)
        p = model(gate, np.ones((n, 6), bool), np.eye(6)[code], allrows)
        choice = model(candidates, ok, identity, event)
        staged = np.c_[choice * p[:, :1], p[:, 1:]]
        wrong = choice[np.arange(rows.sum())[:, None], rotate(np.pad(ok[rows], ((0, 0), (0, 6))))[:, :4]] * ok[rows]
        out = np.stack([joint, staged, np.c_[wrong * p[:, :1], p[:, 1:]]])
        np.testing.assert_allclose(out.sum(2), 1, atol=1e-6)
        assert not out[:, ~active[rows]].any()
        return out

    splits = [(fold != f, fold == f) for f in range(5)]
    pred = fit(np.ones(n, bool), splits)
    models = ["joint", "staged", "wrong"]
    calls = {(j, h): [] for j in range(3) for h in [1, 16]}

    def first(ids, probs, level):
        chosen = ids[probs[ids] >= level]
        return chosen[np.unique(groups[chosen], return_index=True)[1]]

    order = np.lexsort((t, frame.clock.to_numpy()))
    for tr, te in splits:
        sub = fold[tr]
        inner = fit(tr, [(sub != f, sub == f) for f in np.unique(sub)])
        train = order[tr[order]]
        test = order[te[order]]
        for j in range(3):
            q = pred[j].copy()
            q[tr] = inner[j]
            prob = q[:, :4].max(1)
            right = identity[t, q[:, :4].argmax(1)]
            for horizon in [1, 16]:
                success = right & (when >= horizon)
                threshold = 1.01
                for level in np.arange(100, 0, -1) / 100:
                    selected = first(train, prob, level)
                    if sum(~success[selected]) > len(np.unique(groups[train])) // 20:
                        break
                    threshold = level
                calls[j, horizon].extend(first(test, prob, threshold))
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(value):
        return np.bincount(s, weights=wt * value)[sample].sum(1)

    loss = ((pred - target) ** 2).sum(2)
    rows = []
    for j, name in enumerate(models):
        q = pred[j, :, :4]
        diff = loss[j] - loss[0]
        lo, hi = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
        correct = identity[t, q.argmax(1)]
        for horizon in [1, 16]:
            sel = np.asarray(calls[j, horizon], int)
            assert len(np.unique(groups[sel])) == len(sel)
            hits = sel[correct[sel] & (when[sel] >= horizon)]
            rows.append(
                dict(
                    model=name,
                    horizon=horizon,
                    n=n,
                    rounds=frame.key.nunique(),
                    joint=np.average(loss[j], weights=wt),
                    delta=np.average(diff, weights=wt),
                    low=lo,
                    high=hi,
                    switch=np.average((q.sum(1) - event) ** 2, weights=wt),
                    identified=correct.sum(),
                    possible=len(np.unique(groups[event & (when >= horizon)])),
                    calls=len(sel),
                    hits=len(hits),
                    expected=q[sel].max(1).sum(),
                    false20=20 * (len(sel) - len(hits)) / frame.key.nunique(),
                    lead=np.median(when[hits]) if hits.size else np.nan,
                )
            )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "worldrelaybranch16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
