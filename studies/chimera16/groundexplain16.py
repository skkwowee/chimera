"""Exact blocks of forecast change under teammate reassignment in a frozen collector model."""

from math import comb

import numpy as np
import pandas as pd
from groundrace16 import build, fit
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from scipy.special import softmax
from social16 import peer_index


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    z = pd.read_pickle(OUT / "groundclock-local.pkl")
    ix = z.row.to_numpy()
    y = np.load(OUT / "groundwho-local.npy")
    live, x, _ = build(d, h, z)
    n = (ix < len(dev)).sum()
    peer = peer_index(h[ix, -1, :, 5] > 0)[:, :5]
    personal = x["person"][:, :, -8:]
    assert personal.shape[2] == 8
    delta = personal - personal[np.arange(len(ix))[:, None], peer]
    groups = dict(movement=[0, 4], view=[1, 2, 3], fire=[5], resources=[6, 7])
    masks = np.arange(16)[:, None] >> np.arange(4) & 1
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"groundrace-{split}-local.npz")
        logit = np.zeros((n, 5))
        diff = np.zeros((n, 5, 4))
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(ix, tr))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            beta = fit(x["person"], live, y, a, b, coefficients=True)
            logit[b] = x["person"][b] @ beta
            for j, cols in enumerate(groups.values()):
                diff[b, :, j] = delta[b][:, :, cols] @ beta[-8:][cols]
        logits = logit[:, :, None] - diff @ (1 - masks).T
        probs = softmax(np.pad(np.where(live[:n, :, None], logits, -1000), ((0, 0), (0, 1), (0, 0))), axis=1)
        np.testing.assert_allclose(probs[:, :, -1], cache["person"], atol=1e-7)
        truth = np.eye(6)[y[:n]]
        f = dev.iloc[ix[:n]]
        w = weights(f)
        add = np.zeros_like(truth)
        local = {}
        for j, name in enumerate(groups):
            part = np.zeros_like(truth)
            for m in np.flatnonzero(masks[:, j] == 0):
                part += (probs[:, :, m + 2**j] - probs[:, :, m]) / (4 * comb(3, int(masks[m].sum())))
            add += part
            local[name] = part
            direct = probs[:, :, 15] - probs[:, :, 15 - 2**j]
            loss = ((truth - probs[:, :, 15] + direct) ** 2 - (truth - probs[:, :, 15]) ** 2).sum(1)
            rows.append(
                dict(
                    split=split,
                    group=name,
                    mean_mass=w @ (abs(part).sum(1) / 2),
                    mean_win_shift=w @ abs((part * cache["value"]).sum(1)),
                    **interval(f, w, loss),
                )
            )
        np.testing.assert_allclose(add, probs[:, :, 15] - probs[:, :, 0], atol=1e-9)
        np.testing.assert_allclose(add.sum(1), 0, atol=1e-9)
        np.savez(
            OUT / f"groundexplain-{split}-local.npz",
            row=ix[:n],
            original=probs[:, :, 15],
            rotated=probs[:, :, 0],
            **local,
        )
    pd.DataFrame(rows).to_csv(OUT / "groundexplain.csv", index=False)


if __name__ == "__main__":
    main()
