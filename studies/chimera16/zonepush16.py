"""Does pressure around a previously observed plant location predict the next plant?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from plantvalue16 import features, future_plant
from sklearn.ensemble import HistGradientBoostingClassifier
from social16 import peer_index


def model(x, y):
    return HistGradientBoostingClassifier(
        max_iter=42, max_leaf_nodes=6, min_samples_leaf=50, l2_regularization=4, early_stopping=False, random_state=16
    ).fit(x, y)


def build(d, h, r):
    cache = np.load(OUT / "priorzone-local.npz")
    eligible = cache["source"] > 0
    assert (cache["source"] < d["round"].to_numpy()).all()
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[:, -5:].any(2)
    agg, z, live = features(d, h, r)
    c = inv.argmax(1)
    row = np.arange(len(h))
    assert (live[row, c][eligible]).all() and (inv.sum(1)[eligible] == 1).all()
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    cue = seen[:, -5:-2, 5:, :5].any(1)
    active = live[:, 5:]
    observed = cue.any(2)
    called = cue.any(1)
    cuebase = np.column_stack([observed.sum(1), called.sum(1), called[row, c], seen[:, -1, 5:, :5].sum((1, 2))])
    base = np.column_stack([agg, z[row, c], zone[:, -1], zone.sum(1), cuebase])
    dist = cache["dist"]
    modes = {"base": base}
    for channel in (1, 0):
        past, mid, now = dist[..., channel].transpose(1, 0, 2)
        close = np.exp(-now / 700) * live
        change = ((mid - now) / 250).clip(-1, 1) * live
        old = ((past - mid) / 250).clip(-1, 1) * live
        anchor = np.column_stack([now[row, c], close[row, c], change[row, c], old[row, c]])
        positional = []
        for team in (slice(0, 5), slice(5, 10)):
            q = close[:, team]
            positional.extend([q.max(1), q.sum(1), (q > 0.35).sum(1), (q > 0.6).sum(1)])
        fixed = np.column_stack([base, anchor, *positional])
        if channel == 0:
            modes["position"] = fixed

        def motion(a, close=close):
            approach = a[:, 5:]
            attack = a[:, :5]
            return np.column_stack(
                [
                    attack.sum(1),
                    (attack * close[:, :5]).sum(1),
                    approach.sum(1),
                    (approach * close[:, 5:]).sum(1),
                    approach.max(1),
                    approach.min(1),
                ]
            )

        extra = np.column_stack([fixed, motion(change), motion(old)])
        if channel == 1:
            modes["direct"] = extra
            continue
        modes["motion"] = extra
        peer = peer_index(live)[:, 5:] - 5
        for label, assignment in [("cue", observed), ("rotate", np.take_along_axis(observed, peer, axis=1))]:
            other = active & ~assignment
            swing = (change - old)[:, 5:]
            signal = np.column_stack(
                [(change[:, 5:] * other).sum(1), (swing * other).sum(1), (swing * other * close[:, 5:]).sum(1)]
            )
            signal *= observed.any(1)[:, None]
            modes[label] = np.column_stack([extra, signal, signal * called[row, c, None]])
    return eligible, modes


def main():
    d, h, r, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ok, modes = build(d, h, r)
    y = d.win.to_numpy()
    plant = np.load(OUT / "objective-labels-local.npy")[:, :, 0].any(1) | future_plant(d).astype(bool)
    ix = np.flatnonzero(ok[:n])
    rows = []
    for split in ("maps", "teams"):
        pred = {k: np.full(n, np.nan) for k in modes}
        effect = np.zeros(n)
        for f, name, tr, te in folds(d, split == "maps"):
            a, b = tr[ok[tr]], te[ok[te]]
            if not len(b):
                continue
            for key, x in modes.items():
                pred[key][b] = model(x[a], plant[a]).predict_proba(x[b])[:, 1]
            base = modes["base"]
            m = model(np.column_stack([base[a], plant[a]]), y[a])
            p = [m.predict_proba(np.column_stack([base[b], np.full(len(b), k)]))[:, 1] for k in (0, 1)]
            effect[b] = p[1] - p[0]
            print(split, f, name, flush=True)
        incumbent = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        np.savez(OUT / f"zonepush-{split}-local.npz", effect=effect, ix=ix, **pred)
        for key, control in [
            ("position", "base"),
            ("motion", "base"),
            ("motion", "position"),
            ("motion", "direct"),
            ("cue", "motion"),
            ("cue", "rotate"),
        ]:
            assert np.isfinite(pred[key][ix]).all()
            q = incumbent.copy()
            q[ix] = np.clip(q[ix] + (pred[key][ix] - pred[control][ix]) * effect[ix], 0, 1)
            for task, frame, p, ref, target in [
                ("plant", dev.iloc[ix], pred[key][ix], pred[control][ix], plant[ix]),
                ("win", dev, q, incumbent, y[:n]),
            ]:
                w = weights(frame)
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        mode=key,
                        control=control,
                        windows=len(frame),
                        events=int(target.sum()),
                        reference=w @ ((ref - target) ** 2),
                        **score(p, target, w),
                        **interval(frame, w, (ref - target) ** 2 - (p - target) ** 2),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "zonepush.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
