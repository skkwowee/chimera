"""Compare velocity assignments across paired seeds and prediction ensembles."""

import sys

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from partner15 import targets
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def main(teams_only):
    from features14 import development

    dev, _, _ = load_forecasts()
    n = len(dev)
    _, h, _, _ = development()
    first, groups = windows(dev, h)
    prev = np.where(first >= 0, first[first], -1)
    eligible, _, later = targets(h[:n], prev)
    stable = np.zeros(n, bool)
    end = np.flatnonzero(prev >= 0)
    live = h[:n, -1, :, 5] > 0
    stable[prev[end]] = (live[prev[end]] == live[end]).all(1)
    rows = []
    for suffix in ("",) if teams_only else ("", "maps"):
        pred = {}
        paired = {}
        for mode in ("swapped", "moving"):
            v = []
            p = []
            for name in ("partnerlong", "partnerrepeat"):
                v.append(np.load(DEST / f"{name}{suffix}-{mode}.npy"))
                p.append(np.load(DEST / f"{name}{suffix}-local-{mode}.npy"))
            assert all(x.shape == (6, n) and np.isfinite(x).all() for x in v)
            paired[mode] = np.concatenate(v)
            pred[mode] = dict(
                original=(v[0].mean(0), p[0]),
                repeat=(v[1].mean(0), p[1]),
                pooled=(paired[mode].mean(0), (p[0] + p[1]) / 2),
            )
        for series in ("original", "repeat", "pooled"):
            for task in ("win", "team", "opponents"):
                if task == "win":
                    mask = np.ones(n, bool)
                    losses = [(pred[k][series][0] - dev.win.to_numpy()) ** 2 for k in ("swapped", "moving")]
                else:
                    s = int(task == "opponents")
                    valid = (later[:, s] >= 0) & stable[:, None]
                    mask = valid.any(1)
                    losses = []
                    for mode in ("swapped", "moving"):
                        p = pred[mode][series][1][:, s]
                        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
                        assert (p[valid][~eligible[:, s][valid]] == 0).all()
                        errors = ((p - np.eye(10)[later[:, s].clip(min=0)]) ** 2).sum(-1)
                        losses.append((errors * valid).sum(1) / valid.sum(1).clip(min=1))
                for group, ix in (("all", mask), ("quiet", mask & groups["quiet"])):
                    frame = dev[ix]
                    w = weights(frame)
                    old, new = [z[ix] for z in losses]
                    row = dict(
                        split=suffix or "teams",
                        batch=series,
                        task=task,
                        group=group,
                        windows=len(frame),
                        reference=w @ old,
                        brier=w @ new,
                        **interval(frame, w, old - new),
                    )
                    if task == "win":
                        batch = {"original": slice(6), "repeat": slice(6, 12), "pooled": slice(12)}[series]
                        before, after = [
                            (paired[k][batch][:, ix] - frame.win.to_numpy()) ** 2 for k in ("swapped", "moving")
                        ]
                        row["seed_wins"] = int(((before - after) @ w > 0).sum())
                    rows.append(row)
    table = pd.DataFrame(rows)
    print(table.query("task=='win' or (group=='all' and batch=='repeat')").round(6).to_string(index=False))
    if not teams_only:
        table[table.task == "win"].to_csv(DEST / "partnerpool.csv", index=False)
        table[table.task != "win"].drop(columns="seed_wins").to_csv(DEST / "partnerpool_moves.csv", index=False)


if __name__ == "__main__":
    main("--teams-only" in sys.argv)
