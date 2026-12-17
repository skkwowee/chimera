"""Use the change in predicted plant chance under carrier reassignment to revise winner odds."""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from reliability16 import score
from sklearn.ensemble import HistGradientBoostingClassifier
from social16 import peer_index

# isort: split
from firstweight15 import interval
from swing15 import weights


def features(d, h, r):
    live = h[:, -1, :, 5] > 0
    pos = h[:, -1, :, :3]

    def length(v):
        return np.linalg.norm(v, axis=-1)

    dist = length(pos[:, :5, None] - pos[:, None])
    speed = length(pos - h[:, -3, :, :3])
    movement = length(np.diff(h[:, -7:, :, :3], axis=1))
    own = [
        speed[:, :5],
        movement[:, -1, :5],
        movement[:, :, :5].sum(1),
        (movement[:, :, :5] < 3).sum(1),
        h[:, -1, :5, 5],
        h[:, -1, :5, 11],
        *r[:, -1, :5].transpose(2, 0, 1),
    ]
    context = [d.seconds.to_numpy()]
    for a in (0, 5):
        sl = slice(a, a + 5)
        active = live[:, sl]
        context.extend(
            [active.sum(1), (speed[:, sl] * active).sum(1), *((h[:, -1, sl, k] * active).sum(1) for k in (5, 6, 7))]
        )
        mask = active[:, None, :] & ((~np.eye(5, dtype=bool)) if a == 0 else True)
        delta = length(pos[:, :5, None] - h[:, None, -3, sl, :3]) - dist[:, :, sl]
        own.extend(
            [
                np.where(mask, dist[:, :, sl], 1e5).min(2),
                (mask & (dist[:, :, sl] < 550)).sum(2),
                np.where(mask, delta, 0).max(2),
                np.where(mask, delta, 0).min(2),
            ]
        )
    z = np.stack(own, -1)
    agg = np.column_stack(
        [*context, np.where(live[:, :5, None], z, np.inf).min(1), np.where(live[:, :5, None], z, -np.inf).max(1)]
    )
    return agg, z, live


def fit(x, y):
    return HistGradientBoostingClassifier(
        max_iter=50, max_leaf_nodes=7, min_samples_leaf=35, l2_regularization=3, early_stopping=False, random_state=16
    ).fit(x, y)


def future_plant(d):
    """Labels only. Times are relative to the original round start."""
    age = np.full(len(d), np.nan)
    names = d.series.astype(str) + "/" + d.demo
    for name, ix in d.groupby(names).indices.items():
        table = np.load(OUT.parent / "chimera15" / "clock_local" / (name.replace("/", "_") + ".npy"))
        age[ix] = table[d["round"].to_numpy()[ix] - 1, 0] - 64 * d.seconds.to_numpy()[ix]
    immediate = np.load(OUT / "objective-labels-local.npy")[:, :, 0].max(1)
    np.testing.assert_array_equal(np.where((age > 0) & (age <= 320), age, 0), immediate)
    return ((age > 320) & (age <= 640)).astype(float)


def main(later=False):
    profile = "laterplant" if later else "plantvalue"
    if "--escort" in sys.argv:
        assert later
        profile = "reverseescort" if "--reverse" in sys.argv else "escort"
    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    plant = future_plant(d) if later else np.load(OUT / "objective-labels-local.npy")[:, :, 0].any(1).astype(float)
    win = d.win.to_numpy(dtype=float)
    x, z, live = features(d, h, r)
    if "--escort" in sys.argv:
        from escort16 import escort

        z = np.dstack([z, escort(h, "--reverse" in sys.argv)])
    eligible = (inv.sum(1) == 1) & (live[:, :5].sum(1) > 1) & (h[:, -1, 0, 13] == 0)
    ix = np.flatnonzero(eligible[:n])
    c = inv.argmax(1)
    assert live[ix, c[ix]].all()
    peer = peer_index(live)[np.arange(len(d)), c]
    assert (peer[ix] != c[ix]).all()
    full = np.column_stack([x, z[np.arange(len(d)), c]])
    rows = []
    for split in ("teams", "maps"):
        pred = np.full((n, 5), np.nan)
        for _f, _name, tr, te in folds(d, split == "maps"):
            a, b = tr[eligible[tr]], te[eligible[te]]
            if not len(b):
                continue
            base = fit(x[a], plant[a]).predict_proba(x[b])[:, 1]
            model = fit(full[a], plant[a])
            q = np.stack([model.predict_proba(np.column_stack([x[b], z[b, k]]))[:, 1] for k in range(5)], 1)
            avg = np.average(q, axis=1, weights=live[b, :5].astype(float))
            conditional = fit(np.column_stack([x[a], plant[a]]), win[a])
            loss, gain = [conditional.predict_proba(np.column_stack([x[b], np.full(len(b), k)]))[:, 1] for k in (0, 1)]
            pred[b] = np.column_stack(
                [base, q[np.arange(len(b)), c[b]], q[np.arange(len(b)), peer[b]], avg, gain - loss]
            )
        assert np.isfinite(pred[ix]).all()
        base, true, rotated, avg, contrast = pred[ix].T
        incumbent = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"][ix].astype(float)
        frame = dev.iloc[ix]
        w = weights(frame)
        for task, y, control, p, reference in [
            ("plant", plant[ix], "context", true, base),
            ("plant", plant[ix], "rotated", true, rotated),
            ("plant", plant[ix], "average", true, avg),
            ("win", win[ix], "incumbent", np.clip(incumbent + (true - avg) * contrast, 0, 1), incumbent),
            ("placebo_win", win[ix], "incumbent", np.clip(incumbent + (rotated - avg) * contrast, 0, 1), incumbent),
        ]:
            old = (y - reference) ** 2
            rows.append(
                dict(
                    split=split,
                    task=task,
                    control=control,
                    windows=len(ix),
                    reference=w @ old,
                    **score(p, y, w),
                    **interval(frame, w, old - (y - p) ** 2),
                )
            )
        np.savez(OUT / f"{profile}-{split}-local.npz", ix=ix, pred=pred[ix])
        print(split, len(ix), plant[ix].sum(), flush=True)
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.reference - table.brier, table.gain)
    table.to_csv(OUT / f"{profile}.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main("--later" in sys.argv)
