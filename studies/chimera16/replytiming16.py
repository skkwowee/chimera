"""Timing diagnostic conditional on a credited reply under replyedge16.

Intervening deaths are allowed. The first pair and presence of a reply
are given. The actor variant also knows who responds. Oracle winner
diagnostics use realized timing only to estimate its incremental value.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from forkmix16 import fit, interval
from history16 import OUT, development, folds, load_forecasts
from replychain16 import design
from replyedge16 import I, J, labels
from sklearn.metrics import roc_auc_score


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    state = h[:, -1]
    live = state[..., 5] > 0
    _, reply = labels(live)
    r, e = np.where(reply)
    k, v = I[e], J[e]
    death = np.load(OUT / "outcomes-local.npz")
    ticks = death["when"]
    j = death["who"][r, k]
    lag = ticks[r, k] - ticks[r, v]
    assert ((lag > 0) & (lag <= 128)).all()
    side = v // 5
    win = np.where(side == 0, d.win.to_numpy()[r], 1 - d.win.to_numpy()[r])
    a, b, _, fields = design(h)
    keep = reply[a, b]
    np.testing.assert_array_equal(a[keep], r)
    np.testing.assert_array_equal(b[keep], e)
    x = {key: z[keep] for key, z in fields.items() if key in ("base", "exact", "matched", "static")}
    del fields
    aim = np.exp(-degrees(state)[r, j, k] / 20)
    near = np.exp(-np.linalg.norm(state[r, j, :3] - state[r, k, :3], axis=1) / 700)
    view = np.load(OUT / "pastview-local.npz")["possible"][r, -1, j, k]
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[r, j * 5 + k % 5, 0, :2].mean((2, 3), dtype=float).max(1)
    x["actor"] = np.c_[x["exact"], aim, near, view, grid, aim * grid]
    # Value to the responding side after removing the two known casualties.
    survivors = live[r].copy()
    row = np.arange(len(r))
    survivors[row, k] = False
    survivors[row, v] = False
    own = np.arange(10) // 5 == side[:, None]
    cols = [side, state[r, 0, 13], d.seconds.to_numpy()[r] / 100]
    for mask in [own, ~own]:
        available = mask & survivors
        cols.extend(
            [available.sum(1), *(np.sum(state[r, :, i] * available, 1) / scale for i, scale in [(5, 100), (7, 5000)])]
        )
    common = np.column_stack(cols)
    sel = r < n
    frame = d.iloc[r[sel]]
    w = np.ones(len(frame)) / len(frame)
    rows = []
    for cutoff in (32, 64):
        early = lag <= cutoff
        print(
            "cut, replies, early, early responder wins, late responder wins",
            cutoff,
            sel.sum(),
            early[sel].sum(),
            win[early & sel].mean(),
            win[~early & sel].mean(),
            flush=True,
        )
        for split in ("teams", "maps"):
            p = {key: np.full(sel.sum(), np.nan) for key in ["prior", *x]}
            q = {key: np.full(sel.sum(), np.nan) for key in ["base", "oracle", "predicted"]}
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(r, tr)
                test = np.flatnonzero(np.isin(r, te))
                if not len(test):
                    continue
                assert not train[test].any()
                p["prior"][test] = early[train].mean()
                for key, z in x.items():
                    p[key][test] = fit(z, early, train, test)
                q["base"][test] = fit(common, win, train, test)
                # Marginalize two counterfactual timing categories with the
                # fold-local estimated early probability, conditional on reply.
                z = np.c_[common, early]
                q["oracle"][test] = fit(z, win, train, test)
                z[test, -1] = 0
                late = fit(z, win, train, test)
                z[test, -1] = 1
                fast = fit(z, win, train, test)
                q["predicted"][test] = late + p["exact"][test] * (fast - late)
            for task, models, y, pairs in [
                (
                    "early",
                    p,
                    early[sel].astype(float),
                    [
                        ("prior", "base"),
                        ("prior", "exact"),
                        ("base", "exact"),
                        ("matched", "exact"),
                        ("static", "exact"),
                        ("exact", "actor"),
                    ],
                ),
                ("responder_win", q, win[sel], [("base", "oracle"), ("base", "predicted")]),
            ]:
                for control, key in pairs:
                    u = (models[control] - y) ** 2
                    v = (models[key] - y) ** 2
                    rows.append(
                        dict(
                            split=split,
                            cutoff_ticks=cutoff,
                            task=task,
                            control=control,
                            model=key,
                            replies=len(y),
                            early=early[sel].sum(),
                            early_win=win[early & sel].mean(),
                            late_win=win[~early & sel].mean(),
                            auc=roc_auc_score(y, models[key]),
                            reference=w @ u,
                            brier=w @ v,
                            **interval(frame, w, u - v),
                        )
                    )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "replytiming.csv", index=False)
    print(result.drop(columns=["early_win", "late_win"]).to_string(index=False))


if __name__ == "__main__":
    main()
