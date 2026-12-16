"""Do historical event endpoints explain more than team totals and health losses?"""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from sklearn.linear_model import LogisticRegression
from stackmark15 import inputs
from swing15 import DEST, partition, round_weights, weights


def summarize(h, a):
    hp = h[..., 5]
    live = hp[:, -1] > 0
    pos = h[..., :3] / 1000
    shift = np.linalg.norm(pos[:, -1, None] - pos[:, 1:], axis=-1)
    dropped = np.maximum(0, -np.diff(hp, axis=1))
    side = lambda v: v.reshape(len(h), 2, 5).sum(2)
    control, detail, peer = [], [], []
    groups = live.reshape(-1, 2, 5)
    rank = groups.cumsum(2) - 1
    order = np.argsort(~groups, axis=2, kind="stable")
    idx = np.take_along_axis(order, (rank + 1) % groups.sum(2, keepdims=True).clip(min=1), 2)
    idx = np.where(groups, idx, np.arange(5)).reshape(len(h), 10) + 5 * (np.arange(10) // 5)
    for sl in (slice(-2, None), slice(None, -2)):
        links = a[:, sl]
        for v in (dropped[:, sl], dropped[:, sl] > 0, links.sum(3), links.sum(2)):
            control.extend((side(v.sum(1)), side(v.any(1)), side(v.any(1) * live)))
        network = links.any(1)
        for v in (network, network & network.transpose(0, 2, 1)):
            control.append(side(v.sum(2)))
        # Keep the event graph fixed and rotate the active source player's context.
        row, time, src, dst = np.nonzero(links)
        time = np.arange(16)[sl][time]
        for out, who in ((detail, src), (peer, idx[row, src])):
            assert np.array_equal(live[row, who], live[row, src])
            origin = pos[row, time + 1, dst]
            delta = np.linalg.norm(pos[row, -1, who] - origin, axis=1)
            start = np.linalg.norm(pos[row, time + 1, who] - origin, axis=1)
            for v in (hp[row, -1, who] / 100, shift[row, time, who], start, start - delta):
                val = v * live[row, who]
                out.append(np.bincount(2 * row + src // 5, val, minlength=2 * len(h)).reshape(-1, 2))
    return np.column_stack(control), np.column_stack(detail), np.column_stack(peer)


def main():
    d, h, y, dev, _, x = inputs()
    a = np.load(DEST / "contact_local.npy", mmap_mode="r")
    assert a.shape == (len(h), 16, 10, 10)
    np.testing.assert_array_equal(a.any(2) & (np.diff(h[..., 5], axis=1) >= 0), False)
    c, full, peer = summarize(h, a)
    cue = views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]
    base = np.column_stack([x, cue, c])
    stable = ((h[: len(dev), 0, :, 5] > 0) == (h[: len(dev), -1, :, 5] > 0)).all(1)
    compare(d, dev, y, base, full, peer, stable, a[: len(dev)].any((1, 2, 3)), "contactvalue")


def compare(d, dev, y, base, full, peer, stable, touched, name_out, subgroup="stable_link", comparator="peer"):
    n = len(dev)
    rows = []
    for split in ("teams", "maps"):
        folds = []
        for i in range(8):
            tr, te = partition(d, i)
            if split == "teams":
                folds.append((tr, te))
            else:
                for name in sorted(d.iloc[te]["map"].unique()):
                    same = d["map"].eq(name).to_numpy()
                    folds.append((tr[~same[tr]], te[same[te]]))
        for task, target in (("win", d.win.to_numpy()), ("direction", np.where(np.isin(y, [0, 2]), y == 2, -1))):
            losses = {}
            for key, design in (("totals", base), ("peer", np.c_[base, peer]), ("linked", np.c_[base, full])):
                pred = np.full(n, np.nan)
                for train, test in folds:
                    ix = train[target[train] >= 0]
                    wt = round_weights(d.iloc[ix])
                    mu, sd = design[ix].mean(0), design[ix].std(0).clip(min=1e-4)
                    z = ((design[ix] - mu) / sd).clip(-6, 6)
                    model = LogisticRegression(C=0.005, max_iter=400).fit(z, target[ix], sample_weight=wt / wt.mean())
                    pred[test] = model.predict_proba(((design[test] - mu) / sd).clip(-6, 6))[:, 1]
                assert np.isfinite(pred).all()
                losses[key] = (pred - target[:n]) ** 2
            for group, mask in (("all", np.ones(n, bool)), ("stable", stable), (subgroup, stable & touched)):
                keep = mask & (target[:n] >= 0)
                subset = dev[keep]
                w = weights(subset)
                for key in ("totals", "peer"):
                    ref, new = losses[key][keep], losses["linked"][keep]
                    by = pd.Series(w * (ref - new)).groupby(subset["map"].to_numpy()).sum()
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            group=group,
                            n=len(subset),
                            control=comparator if key == "peer" else key,
                            brier=w @ new,
                            maps=(by > 0).sum(),
                            **interval(subset, w, ref - new),
                        )
                    )
            print(split, task, flush=True)
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / f"{name_out}.csv", index=False)


if __name__ == "__main__":
    main()
