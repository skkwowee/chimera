"""Hypothetical recovery at the current carrier position.

The current carrier may plant or move before dying. Five-second death is
only a training label and retrospective stratum, never a recovery label.
"""

import numpy as np
import pandas as pd
from forkmix16 import OUT, development, fit, folds, inputs, interval, load_forecasts, weights
from social16 import peer_index


def design(d, h):
    ix, x = inputs(d, h)
    live = h[ix, -1, :, 5] > 0
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    r = np.arange(len(ix))
    peer = peer_index(live)[r, c]
    paths = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[ix, -1]
    sight = np.load(OUT / "pastview-local.npz")["possible"][ix, -1]
    context = np.c_[x["both"], sight[r, 5:, c].sum(1), sight[r, c, 5:].sum(1)]

    def fields(target, channel=3, rev=False):
        available = live.copy()
        available[r, target] = False
        dist = paths[r, target, :, channel] if rev else paths[r, :, target, channel]
        nearest = np.where(available, dist, 3000).clip(0, 3000).reshape(-1, 2, 5).min(2)
        close = (np.exp(-dist / 500) * available).reshape(-1, 2, 5)
        margin = (nearest[:, 1] - nearest[:, 0]).clip(-1500, 1500) / 1000
        return np.c_[context, nearest / 1000, close.sum(2), close.max(2), margin, margin * close[:, 1].max(1)]

    return (
        ix,
        c,
        dict(
            routes=x["both"],
            context=context,
            straight=fields(c, 0),
            reverse=fields(c, rev=True),
            peer=fields(peer),
            nav=fields(c),
        ),
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, c, x = design(d, h)
    test = ix[ix < len(dev)]
    m = len(test)
    np.testing.assert_array_equal(test, ix[:m])
    win = d.win.to_numpy()[ix]
    dead = np.load(OUT / "outcomes-local.npz")["when"][ix, c] > 0
    print("windows and deaths", m, dead[:m].sum(), flush=True)
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"forkmix-{split}-local.npz")
        np.testing.assert_array_equal(cache["ix"], test)
        base = cache["both"]
        raw = {k: np.full(m, np.nan) for k in x}
        cond = {k: np.full(m, np.nan) for k in x if k != "routes"}
        risk = np.full(m, np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.isin(ix, tr)
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not a[b].any()
            risk[b] = fit(x["context"], dead, a, b)
            for k, z in x.items():
                raw[k][b] = fit(z, win, a, b)
                if k in cond:
                    cond[k][b] = fit(z, win, a & dead, b)
        delta = {k: p - raw["routes"] for k, p in raw.items()}
        delta.update({k + "_loss": risk * (p - cond["context"]) for k, p in cond.items() if k != "context"})
        pred = {}
        for k, v in delta.items():
            assert np.isfinite(v).all()
            pred[k] = base.copy()
            pred[k][test] = np.clip(base[test] + 0.5 * v, 0, 1)
        for task, frame, pairs, models in [
            (
                "winner",
                dev,
                [("routes", k) for k in pred if k != "routes"] + [(k, "nav") for k in cond if k != "nav"],
                pred,
            ),
            (
                "winner_given_death",
                dev.iloc[test[dead[:m]]],
                [(k, "nav") for k in cond if k != "nav"],
                {k: v[dead[:m]] for k, v in cond.items()},
            ),
        ]:
            w = weights(frame)
            y = frame.win.to_numpy()
            for ref, model in pairs:
                u = (models[ref] - y) ** 2
                v = (models[model] - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        windows=len(y),
                        control=ref,
                        model=model,
                        reference=w @ u,
                        brier=w @ v,
                        **interval(frame, w, u - v),
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "forkrecover.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
