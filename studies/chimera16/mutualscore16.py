"""Evaluate next-hit competition and endpoint agreement, development forecasts only."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from mutual16 import EDGES, targets
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression


def direction(p):
    return np.stack([p[:, :, :5].sum(2), p[:, :, 5:10].sum(2), p[:, :, 10]], 2)


def pool(p):
    return direction(p)[:, :, :2].reshape(len(p), 2, 5, 2).sum(2).reshape(len(p), 4)


def agree(p):
    a = p[:, :, :5].reshape(len(p), 50)
    b = p[:, :, 5:10].reshape(len(p), 50)[:, EDGES[:, 5:].flatten().argsort()]
    joint = np.minimum(a, b)[:, EDGES]
    return np.concatenate([joint, 1 - joint.sum(2, keepdims=True)], 2)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:n, -1, :, 5] > 0
    target = targets()
    state = np.c_[context(d, h)[1], pool(target)]
    w = weights(dev)
    y = dev.win.to_numpy()
    target = target[:n]
    active = live & (target[:, :, 10] == 0)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        slope = np.full((n, 4), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            model = LogisticRegression(C=0.25, max_iter=500).fit(state[tr], d.win.to_numpy()[tr])
            slope[te] = model.coef_[0, -4:] * ref[te, None] * (1 - ref[te, None])
        pred = dict(np.load(OUT / f"mutual-{split}-local.npz"))
        pred["minimum"] = agree(pred["cover"])
        pred["blend"] = (pred["minimum"] + pred["cover"]) / 2
        for k, p in pred.items():
            np.testing.assert_allclose(p.sum(2), 1, atol=1e-6)
            assert p.min() >= -1e-6 and p[:, :, 10][~live].min() > 0.999
            win = (ref + 0.5 * ((pool(p) - pool(pred["pair"])) * slope).sum(1)).clip(0, 1)
            dr = direction(p)
            loss = ((p - target) ** 2).sum(2)
            local = loss.sum(1) / live.sum(1).clip(min=1)
            baseline = ((pred["pair"] - target) ** 2).sum(2).sum(1) / live.sum(1).clip(min=1)
            stats = interval(dev, w, baseline - local)
            fake = ((pred["fake"] - target) ** 2).sum(2).sum(1) / live.sum(1).clip(min=1)
            versus_fake = interval(dev, w, fake - local)

            def credit(actual, prob):
                return np.take_along_axis(actual, prob.argmax(2)[..., None], axis=2)[active].mean()

            rows.append(
                dict(
                    split=split,
                    model=k,
                    live=live.sum(),
                    active=active.sum(),
                    brier=loss[live].mean(),
                    direction_brier=((dr - direction(target)) ** 2).sum(2)[live].mean(),
                    direction_accuracy=credit(direction(target), dr[:, :, :2]),
                    pair_accuracy=credit(target, p[:, :, :10]),
                    **{"vs_fake_" + key: v for key, v in versus_fake.items()},
                    win_brier=w @ (win - y) ** 2,
                    ece=score(win, y, w)["ece"],
                    **{"player_" + key: v for key, v in stats.items()},
                    **interval(dev, w, (ref - y) ** 2 - (win - y) ** 2),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "mutualscore.csv", index=False)


if __name__ == "__main__":
    main()
