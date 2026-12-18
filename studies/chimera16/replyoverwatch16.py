"""Compare overlapping sight of a possible attacker route with general coverage."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from replychain16 import design
from replyedge16 import I, J, labels
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    first, reply = labels(live)
    r, e, can, x = design(h)
    old = np.load(OUT / "forkpath-local.npz")["source"] > 0
    use = old[r] & (I[e] < 5) & can
    base = x["exact"][use]
    r, e = r[use], e[use]
    k, v = I[e], J[e] - 5
    watch = np.load(OUT / "forklane-local.npz")["watch"]
    other = peer_index(live)[r, k]

    def angles(target, channel):
        points = watch[r, :, target, :, :, channel].reshape(len(r), 8, 5)
        own = points[np.arange(len(r)), :, v]
        points[np.arange(len(r)), :, v] = False
        backup = points.any(2)
        common = backup & own
        return np.c_[own.any(1), backup.any(1), own.sum(1) / 8, backup.sum(1) / 8, common.any(1), common.sum(1) / 8]

    wall = angles(k, 0)
    view = angles(k, 1)
    shared = np.c_[base, wall]
    fields = dict(
        base=base,
        wall=shared,
        view=np.c_[shared, view],
        counts=np.c_[shared, view[:, :4]],
        swap=np.c_[shared, angles(other, 1)],
        turn=np.c_[shared, angles(k, 2)],
        aim=np.c_[shared, angles(k, 3)],
    )
    selected = first[r, e]
    label = reply[r, e]
    test = r < n
    conditional = test & selected
    idx = np.flatnonzero(old[:n])
    audit = []
    for key, m in [("view", view), ("wall", wall)]:
        for name, flag in [("shared", m[:, 4] > 0), ("solo", (m[:, 0] > 0) & (m[:, 4] == 0)), ("absent", m[:, 0] == 0)]:
            q = flag & conditional
            audit.append(
                dict(
                    geometry=key,
                    scope=name,
                    windows=q.sum(),
                    traded=label[q].sum(),
                    series=d.series.iloc[r[q]].nunique(),
                    t_wins=d.win.iloc[r[q]].sum(),
                )
            )
    pd.DataFrame(audit).to_csv(OUT / "replyoverwatchaudit.csv", index=False)
    rows = []
    for split in ("teams", "maps"):
        grid = np.load(OUT / f"replyedge-{split}-local.npz")["grid"]
        pred = {k: np.zeros((n, 25)) for k in fields}
        for _, _, tr, te in folds(d, split == "maps"):
            a = selected & np.isin(r, tr)
            b = np.isin(r, te)
            if not b.any():
                continue
            for key, z in fields.items():
                model = LogisticRegression(C=0.25, max_iter=400).fit(z[a], label[a])
                pred[key][r[b], e[b]] = model.predict_proba(z[b])[:, 1]
        for scope, f, y, p in [
            (
                "pair_known",
                dev.iloc[r[conditional]],
                label[conditional].astype(float),
                {k: v[r[conditional], e[conditional]] for k, v in pred.items()},
            ),
            (
                "prospective",
                dev.iloc[idx],
                reply[idx, :25].any(1).astype(float),
                {k: (grid[idx, :25] * v[idx]).sum(1) for k, v in pred.items()},
            ),
        ]:
            w = weights(f)
            for key, v in p.items():
                if key == "view":
                    continue
                u = (v - y) ** 2
                loss = (p["view"] - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        windows=len(f),
                        control=key,
                        trades=y.sum(),
                        reference=w @ u,
                        brier=w @ loss,
                        ece=score(p["view"], y, w)["ece"],
                        **interval(f, w, u - loss),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "replyoverwatch.csv", index=False)


if __name__ == "__main__":
    main()
