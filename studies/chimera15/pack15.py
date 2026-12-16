"""Does separating a cohesive trio from the other two players help a full-roster forecast?"""

from itertools import combinations

import numpy as np
import pandas as pd
from candidate15 import construct
from centroid15 import features
from checksubstitute15 import interval
from quietgate15 import gate
from sixscene15 import change, update
from sklearn.linear_model import LogisticRegression
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def pack(h, random=False):
    pos = h[:, ::4, :, :3].reshape(-1, 5, 2, 5, 3).astype(float) / 1000
    assert (h[..., 5] > 0).all()
    groups = np.array(list(combinations(range(5), 3)))
    a, b, c = groups.T

    def distances(i, j):
        return np.linalg.norm(pos[:, :, :, i] - pos[:, :, :, j], axis=-1)

    perimeter = distances(a, b) + distances(a, c) + distances(b, c)
    choice = perimeter.mean(1).argmin(2)
    if random:
        choice = np.random.default_rng(1515).integers(10, size=choice.shape)
    member = (groups[choice][..., None] == np.arange(5)).any(2)
    assert (member.sum(2) == 3).all()
    center = (pos * member[:, None, ..., None]).sum(3) / 3
    gap = np.linalg.norm(center[:, :, 0] - center[:, :, 1], axis=-1)
    radius = np.linalg.norm(pos - center[:, :, :, None], axis=-1)
    drift = np.linalg.norm(center - center[:, -1:], axis=-1)
    movement = np.linalg.norm(pos - pos[:, -1:], axis=-1)
    inside = (radius * member[:, None]).sum(3) / 3
    outside = (radius * ~member[:, None]).sum(3) / 2
    held = (np.exp(-movement / 0.2) * ~member[:, None]).sum(3) / 2
    return np.concatenate([gap[..., None], inside, outside, drift, held, held * drift], axis=-1)


def main():
    from features14 import development, make_blocks

    d, h, r, y = development()
    dev, _, m = load_forecasts()
    q = np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2)
    selected = {"change": change(update(construct(m["candidate"])["both"], q)), "win": m["candidate"]["win"][:, 1]}
    n = len(dev)
    ten = (h[:, -1, :, 5] > 0).all(1)
    quiet = gate(h, np.load(DEST / "observed_local.npy", mmap_mode="r"))
    b = make_blocks(d, h, r)
    pos = h[ten]
    a = pack(pos)
    order = [1, 3, 4, 0, 2, 6, 5, 8, 9, 7]
    np.testing.assert_allclose(pack(pos[:100, :, order]), a[:100], atol=1e-7)
    groups = {"now": a[:, -1, :5], "random": pack(pos, True).reshape(len(pos), -1), "pack": a.reshape(len(pos), -1)}
    groups["center"] = features(pos).reshape(len(pos), -1)
    step = np.linalg.norm(pos[:, ::4, :, :3] - pos[:, -1:, :, :3], axis=-1).reshape(len(pos), 5, 2, 5)
    groups["travel"] = np.stack([step.min(3), step.mean(3), step.max(3)], axis=-1).reshape(len(pos), -1)
    extra = {}
    for name, values in groups.items():
        extra[name] = np.zeros((len(d), values.shape[1]))
        extra[name][ten] = values
    state = np.c_[b["phase"], b["economy"], h[:, -1, 0, 13], b["route"]]
    rows = []
    for split in ("teams", "maps"):
        folds = []
        for f in range(8):
            tr, te = partition(d, f)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr if name is None else tr[~same[tr]]
                test = te if name is None else te[same[te]]
                folds.append((train[ten[train]], test[ten[test]]))
        for task, target in (("win", d.win.to_numpy()), ("change", np.where(y < 3, y != 1, -1))):
            preds = {}
            for key in ("state", *groups):
                p = np.full(n, np.nan)
                for tr, test in folds:
                    if not len(test):
                        continue
                    train = tr[target[tr] >= 0]
                    wt = round_weights(d.iloc[train])

                    def design(ix, train=train, key=key):
                        def scale(x):
                            return ((x[ix] - x[train].mean(0)) / x[train].std(0).clip(min=1e-4)).clip(-6, 6)

                        return scale(state) if key == "state" else np.c_[scale(state), 0.25 * scale(extra[key])]

                    model = LogisticRegression(C=0.005, max_iter=400).fit(
                        design(train), target[train], sample_weight=wt / wt.mean()
                    )
                    p[test] = model.predict_proba(design(test))[:, 1]
                assert np.array_equal(np.isfinite(p), ten[:n])
                preds[key] = p
            preds["selected"] = selected[task]
            for group, mask in (("ten", ten), ("quiet", quiet)):
                ix = np.flatnonzero(mask[:n] & (target[:n] >= 0))
                frame = dev.iloc[ix]
                w = weights(frame)
                for control in ("state", "now", "random", "center", "travel", "selected"):
                    ref = (preds[control][ix] - target[ix]) ** 2
                    new = (preds["pack"][ix] - target[ix]) ** 2
                    by = pd.Series(w * (ref - new)).groupby(frame["map"].to_numpy()).sum()
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            group=group,
                            control=control,
                            n=len(ix),
                            reference=w @ ref,
                            brier=w @ new,
                            maps=(by > 0).sum(),
                            **interval(frame, w, ref - new),
                        )
                    )
            print(split, task, flush=True)
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "pack.csv", index=False)


if __name__ == "__main__":
    main()
