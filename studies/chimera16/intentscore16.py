"""Evaluate imminent shot and damage forecasts, then integrate changes by side."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    state = context(d, h)[1]
    gun = np.load(OUT / "nextfire-local.npy")
    hit = np.load(OUT / "outcomes-local.npz")["damage"]
    quiet = ~np.load(OUT / "fireclock-local.npz")["counts"][:n, -1].astype(bool)
    outcomes = dict(
        fire=(gun > 0) & (gun <= 32), damage=((hit > 0) & (hit <= 32)).any(2), instant=(gun > 0) & (gun <= 8)
    )
    rows = []
    for split in ("maps", "teams"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        data = dict(np.load(OUT / f"fireintent-{split}-local.npz"))
        for idx, (task, y) in enumerate(outcomes.items()):
            counts = (live & y).reshape(len(d), 2, 5).sum(2)
            x = np.c_[state, counts]
            slope = np.full((n, 2), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                if not len(te):
                    continue
                reg = LogisticRegression(C=0.25, max_iter=400).fit(x[tr], d.win.to_numpy()[tr])
                slope[te] = reg.coef_[0, -2:] * ref[te, None] * (1 - ref[te, None])
            for model, control in [
                ("motion", "base"),
                ("motion", "prior"),
                ("motion", "peer"),
                ("joint", "motion"),
                ("joint", "swap"),
                ("joint", "base"),
            ]:
                p, q = data[control][:, :, idx], data[model][:, :, idx]
                delta = np.where(live[:n], q - p, 0).reshape(n, 2, 5).sum(2)
                win = (ref + 0.5 * (delta * slope).sum(1)).clip(0, 1)
                for group in ("all", "quiet", "win"):
                    if group == "win":
                        a, b, f, t = ref, win, dev, dev.win.to_numpy()
                    else:
                        r, i = np.where(live[:n] & (quiet if group == "quiet" else True))
                        a, b, f, t = p[r, i], q[r, i], dev.iloc[r].reset_index(drop=True), y[r, i].astype(float)
                    w = weights(f)
                    loss = (a - t) ** 2
                    new = (b - t) ** 2
                    sc = score(b, t, w)
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            group=group,
                            model=model,
                            control=control,
                            n=len(f),
                            positive=t.sum(),
                            baseline=w @ loss,
                            brier=w @ new,
                            ece=sc["ece"],
                            auc=sc["auc"],
                            **interval(f, w, loss - new),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "intentscore.csv", index=False)


if __name__ == "__main__":
    main()
