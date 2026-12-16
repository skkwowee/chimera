"""Does observed teammate occupation over the past five seconds improve a winner estimate?"""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from inherit15 import labels
from quietgate15 import gate
from sklearn.linear_model import LogisticRegression
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def summary(old, now):
    def total(v):
        return v.reshape(len(v), 2, 5).sum(2)

    move = np.linalg.norm(now[..., :3] - old[..., :3], axis=2)
    c = np.c_[total(move), total(move >= 400), total(move <= 100)]
    for x in (old, now):
        a = x[..., :3].reshape(len(x), 2, 5, 3)
        dist = np.linalg.norm(a[:, :, :, None] - a[:, :, None, :], axis=-1)
        c = np.c_[c, (dist < 400).sum((2, 3)), dist.mean((2, 3))]
    return c, labels(old, now).reshape(len(old), 2, 5, 3).sum(2).reshape(len(old), -1)


def main():
    from features14 import development, make_blocks

    dev, _, m = load_forecasts()
    d, h, r, _ = development()
    quiet = gate(h, np.load(DEST / "observed_local.npy", mmap_mode="r"))
    n = len(dev)
    selected = np.flatnonzero(quiet[:n])
    frame = dev.iloc[selected]
    w = weights(frame)
    y = d.win.to_numpy()
    base = m["candidate"]["win"][selected, 1]
    b = make_blocks(d, h, r)
    old, now = h[:, 6], h[:, -1]
    c, z = summary(old, now)
    _, reverse = summary(now, old)
    state = np.c_[b["phase"], b["economy"], now[:, 0, 13], c]
    rows = []
    for split in ("teams", "maps"):
        preds = {}
        for key, x in (("context", state), ("reverse", np.c_[state, reverse]), ("actual", np.c_[state, z])):
            p = np.full(n, np.nan)
            for fold in range(8):
                tr, te = partition(d, fold)
                for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                    same = d["map"].eq(name).to_numpy()
                    train = tr[quiet[tr] & ~same[tr]]
                    test = te[quiet[te] & (same[te] if name is not None else True)]
                    if not len(test):
                        continue
                    wt = round_weights(d.iloc[train])
                    mu, sd = x[train].mean(0), x[train].std(0).clip(min=1e-4)
                    model = LogisticRegression(C=0.005, max_iter=300).fit(
                        ((x[train] - mu) / sd).clip(-6, 6), y[train], sample_weight=wt / wt.mean()
                    )
                    p[test] = model.predict_proba(((x[test] - mu) / sd).clip(-6, 6))[:, 1]
            assert np.array_equal(np.isfinite(p), quiet[:n])
            preds[key] = p[selected]
        for control, ref in (("context", preds["context"]), ("reverse", preds["reverse"]), ("candidate", base)):
            oldloss = (ref - y[selected]) ** 2
            newloss = (preds["actual"] - y[selected]) ** 2
            by = pd.Series(w * (oldloss - newloss)).groupby(frame["map"].to_numpy()).sum()
            rows.append(
                dict(
                    split=split,
                    control=control,
                    windows=len(frame),
                    reference=w @ oldloss,
                    brier=w @ newloss,
                    maps=(by > 0).sum(),
                    **interval(frame, w, oldloss - newloss),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "inheritwin.csv", index=False)


if __name__ == "__main__":
    main()
