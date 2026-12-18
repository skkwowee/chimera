"""Separate earlier and later defensive movement around a sampled sighting."""

import numpy as np
import pandas as pd
from forkscore16 import build
from history16 import OUT, development, folds, load_forecasts
from navscore16 import correction, health
from order16 import interval, score, sequence, weights
from routescore16 import forecast
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix, x = build(d, h)
    test = ix[ix < n]
    carrier = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    live = h[ix, -1, :, 5] > 0
    ct = live[:, 5:]
    perm = peer_index(live)[:, 5:] - 5
    v = np.load(OUT / "pastview-local.npz")["possible"][ix, -5:, 5:, :5]
    r = np.arange(len(ix))
    hidden = ~v[r, :, :, carrier][:, :3].any((1, 2))
    v[r, :, :, carrier] = False
    prev = v[:, :3].any((1, 3)) & ct
    now = v[:, 2].any(2) & ct
    dist = np.load(OUT / "forkpath-local.npz")["dist"][ix, ..., 0]
    order = dist[r, :, -1, carrier].argsort(1)
    a = dist[r[:, None], order, :, 5:]
    first = (a[:, :, 0] - a[:, :, 1]).clip(-250, 250) / 250 * ct[:, None]
    last = (a[:, :, 1] - a[:, :, 2]).clip(-250, 250) / 250 * ct[:, None]
    whole = (a[:, :, 0] - a[:, :, 2]).clip(-500, 500) / 500 * ct[:, None]

    def block(who, move):
        delta = (move * who[:, None]).sum(2)
        return np.c_[delta, delta * hidden[:, None]]

    base = x["motion"]
    pooled = prev.sum(1, keepdims=True) * ct / ct.sum(1, keepdims=True)
    reverse = np.take_along_axis(prev, perm.argsort(1), axis=1)
    fields = dict(
        base=base,
        actual=np.c_[base, block(prev, whole)],
        reverse=np.c_[base, block(reverse, whole)],
        pool=np.c_[base, block(pooled, whole)],
        forward=x["observer"],
    )
    more = np.c_[base, first.sum(2), last.sum(2), now.sum(1), block(now, np.exp(-a[:, :, 1] / 700))]
    fields.update(
        control=more,
        before=np.c_[more, block(now, first)],
        after=np.c_[more, block(now, last)],
        wrong=np.c_[more, block(np.take_along_axis(now, perm, 1), last)],
    )
    np.testing.assert_allclose(
        fields["actual"][:, -4:],
        x["actual"][:, [-16, -2, -15, -1]],
    )
    rows = []
    for split in ("teams", "maps"):
        ref = forecast(split, {"hp": health(split)}, np.arange(n), np.eye(8)[sequence()[:n]])[0]["hp"]
        post = np.load(OUT / f"navvictim-{split}-local.npz")["ix"]
        ref[post] = np.clip(ref[post] + correction(d, h, split, post), 0, 1)
        raw = {k: np.full(len(test), np.nan) for k in fields}
        for _, _, tr, te in folds(d, split == "maps"):
            u = np.isin(ix, tr)
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not np.intersect1d(tr, te).size
            for k, z in fields.items():
                m = LogisticRegression(C=0.25, max_iter=500).fit(z[u], d.win.to_numpy()[ix[u]])
                raw[k][b] = m.predict_proba(z[b])[:, 1]
        for group, anchor, keys in [
            ("whole", "base", ["actual", "forward", "reverse", "pool"]),
            ("time", "control", ["after", "before", "wrong"]),
        ]:
            pred = {anchor: ref}
            for key in keys:
                v = ref.copy()
                v[test] = np.clip(ref[test] + 0.5 * (raw[key] - raw[anchor]), 0, 1)
                pred[key] = v
            for k in [anchor, *keys[1:]]:
                for scope, idx in [
                    ("all", np.arange(n)),
                    ("exposed", test[(prev if group == "whole" else now)[: len(test)].any(1)]),
                ]:
                    frame = dev.iloc[idx]
                    w = weights(frame)
                    y = frame.win.to_numpy()
                    p = pred[keys[0]][idx]
                    a = (pred[k][idx] - y) ** 2
                    b = (p - y) ** 2
                    rows.append(
                        dict(
                            split=split,
                            group=group,
                            scope=scope,
                            windows=len(frame),
                            control=k,
                            model=keys[0],
                            reference=w @ a,
                            brier=w @ b,
                            ece=score(p, y, w)["ece"],
                            **interval(frame, w, a - b),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "forkturn.csv", index=False)


if __name__ == "__main__":
    main()
