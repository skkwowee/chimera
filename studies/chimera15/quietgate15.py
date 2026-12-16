"""Evaluate a roster-specific winner fallback using only the last five observed seconds."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from sklearn.linear_model import LogisticRegression
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def gate(h, flags):
    past = h[:, -11:]
    stable = (past[..., 5] == past[:, :1, :, 5]).all((1, 2))
    objective = (past[:, :, 0, 13] == past[:, :1, 0, 13]).all(1)
    return stable & objective & ~flags[:, -11:, :, 0].any((1, 2)) & (past[:, -1, :, 5] > 0).all(1)


def main():
    from features14 import development, make_blocks

    dev, _, m = load_forecasts()
    d, h, r, _ = development()
    flags = np.load(DEST / "observed_local.npy", mmap_mode="r")
    quiet = gate(h, flags)
    np.testing.assert_array_equal(quiet, gate(h[:, -11:], flags[:, -11:]))
    n = len(dev)
    ten = (h[:, -1, :, 5] > 0).all(1)
    y = d.win.to_numpy()
    np.testing.assert_array_equal(y[:n], dev.win.to_numpy())
    base = m["candidate"]["win"][:, 1]
    b = make_blocks(d, h, r)
    context = np.c_[b["phase"], b["economy"], h[:, -1, 0, 13], np.load(DEST / "clock_local.npy")[:, 0]]
    movement = b["motion"].reshape(len(d), 3, 37)[:, :, np.r_[0:14, 21:35]].reshape(len(d), -1)
    space = np.c_[b["route"], movement]
    rows = []
    for split in ("teams", "maps"):
        folds = []
        for i in range(8):
            tr, te = partition(d, i)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr if name is None else tr[~same[tr]]
                test = te if name is None else te[same[te]]
                folds.append((train[ten[train]], test[quiet[test]]))
        for key, strength in (("state", 0), ("weak", 0.1), ("full", 1)):
            p = base.copy()
            seen = np.zeros(n, int)
            for train, test in folds:
                if not len(test):
                    continue
                w = round_weights(d.iloc[train])
                parts = []
                for block, scale in ((context, 1), (space, strength)):
                    mu, sd = block[train].mean(0), block[train].std(0).clip(min=1e-4)
                    parts.append(scale * ((block - mu) / sd).clip(-6, 6))
                z = np.column_stack(parts)
                model = LogisticRegression(C=0.005, max_iter=400).fit(z[train], y[train], sample_weight=w / w.mean())
                p[test] = model.predict_proba(z[test])[:, 1]
                seen[test] += 1
            np.testing.assert_array_equal(seen, quiet[:n])
            np.testing.assert_array_equal(p[~quiet[:n]], base[~quiet[:n]])
            for fraction in (0.5, 1):
                q = base + fraction * (p - base)
                for group, mask in (("all", np.ones(n, bool)), ("eligible", quiet[:n])):
                    frame = dev[mask]
                    w = weights(frame)
                    old = (base[mask] - y[:n][mask]) ** 2
                    loss = (q[mask] - y[:n][mask]) ** 2
                    diff = old - loss
                    by = pd.Series(w * diff).groupby(frame["map"].to_numpy()).sum()
                    rows.append(
                        dict(
                            split=split,
                            features=key,
                            fraction=fraction,
                            group=group,
                            n=len(frame),
                            reference=w @ old,
                            brier=w @ loss,
                            maps=(by > 0).sum(),
                            **interval(frame, w, diff),
                        )
                    )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "quietgate.csv", index=False)


if __name__ == "__main__":
    main()
