"""Distinguish recent roster reductions from persistent cues on continuing players."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from markshift15 import fit_offsets, update
from stackmark15 import inputs
from swing15 import DEST, partition, weights


def main():
    d, h, y, dev, _, x = inputs()
    n = len(dev)
    dense = np.load(DEST / "dense_local.npy", mmap_mode="r")
    active = dense[..., 3] > 0
    mark = dense[..., 4]
    remains = active[:, [-1]]

    def summarize(v):
        return (
            np.stack([v[:, -1], v[:, -5:-1].mean(1), v[:, :4].mean(1)], 2)
            .reshape(len(v), 2, 5, 3)
            .sum(2)
            .reshape(len(v), 6)
        )

    recent = summarize(mark)
    now = recent[:, ::3]
    kept = summarize(mark * remains)
    lost = summarize(mark * ~remains)
    count = summarize((active & ~remains).astype(float))[:, [1, 2, 4, 5]]
    np.testing.assert_allclose(kept + lost, recent)
    feats = {
        "now": now,
        "recent": recent,
        "kept": kept,
        "lost": np.column_stack([now, lost]),
        "timing": np.column_stack([now, count]),
        "separate": np.column_stack([kept, lost]),
        "joint": np.column_stack([kept, lost, count]),
    }
    models = {}
    folds = [partition(d, i) for i in range(8)]
    t = np.where(np.isin(y, [0, 2]), y == 2, -1)
    base = np.load(DEST / "recentmark-initial.npy")
    for key, z in feats.items():
        shift = np.full(n, np.nan)
        for tr, te in folds:
            shift[te] = fit_offsets(d, x, z, t, tr, te)
        models[key] = shift
    w = weights(dev)
    truth = np.eye(5)[y[:n]]
    rows = []
    original = update(base, -models["recent"], "direction")
    scores = {k: ((update(original, v, "direction") - truth) ** 2).sum(1) for k, v in models.items()}
    np.testing.assert_allclose(scores["recent"], ((base - truth) ** 2).sum(1), atol=1e-6)
    changed = count[:n].sum(1) > 0
    dropped = lost[:n].sum(1) > 0
    for ctrl, key in [("now", k) for k in models if k != "now"] + [
        ("timing", "joint"),
        ("recent", "joint"),
        ("timing", "separate"),
    ]:
        delta = scores[ctrl] - scores[key]
        for group, mask in [
            ("all", np.ones(n, bool)),
            ("unchanged", ~changed),
            ("reduced", changed),
            ("lostcue", dropped),
        ]:
            rows.append(
                dict(
                    control=ctrl,
                    recipe=key,
                    group=group,
                    windows=mask.sum(),
                    reference=w @ scores[ctrl],
                    brier=w @ scores[ctrl] - w @ (delta * mask),
                    **interval(dev, w, delta * mask),
                )
            )
    table = pd.DataFrame(rows)
    print(table[table.group == "all"].round(7).to_string(index=False))
    table.to_csv(DEST / "cuebreak.csv", index=False)


if __name__ == "__main__":
    main()
