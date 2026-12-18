"""Change target assignment while keeping every prospective shooter probability fixed."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from replyedge16 import J, labels
from replytarget16 import design, fit
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    r, y, x, masks = design(h, all_pairs=True)
    rr, k = np.where(live)
    np.testing.assert_array_equal(rr, r)
    valid = masks["live"]
    truth = labels(live)[0]
    np.testing.assert_array_equal(y, truth[r[:, None], k[:, None] * 5 + np.arange(5)])
    state = context(d, h)[0]
    hp = h[:, -1, :, 5] / 100
    equipment = h[:, -1, :, 7] / 5000
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]

    def value_features(rows, edges):
        j = J[edges]
        side = 1 - 2 * (j // 5)
        return np.c_[
            state[rows],
            side,
            side * hp[rows, j],
            side * equipment[rows, j],
            side * inv[rows, j, 0],
            side * inv[rows, j, 10],
        ]

    rows = []
    for split in ("teams", "maps"):
        prior = np.load(OUT / f"replyedge-{split}-local.npz")["grid"]
        mass = prior[:, :50].reshape(n, 10, 5).sum(2)
        probs = {key: np.zeros((n, 10, 5)) for key in ("full", "static", "swap_motion", "swap_action")}
        values = np.full((n, 50), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            a = np.isin(r, tr) & y.any(1) & (valid.sum(1) > 1)
            b = np.isin(r, te) & valid.any(1)
            for key, p in probs.items():
                z = fit(x[key], y, valid, a, b)
                p[r[b], k[b]] = softmax(np.where(valid[b], z, -1e6), 1) * mass[r[b], k[b], None]
            t, e = np.where(truth[tr, :50])
            model = LogisticRegression(C=0.25, max_iter=500).fit(value_features(tr[t], e), d.win.to_numpy()[tr[t]])
            values[te] = model.predict_proba(value_features(np.repeat(te, 50), np.tile(np.arange(50), len(te))))[
                :, 1
            ].reshape(-1, 50)
        directed = {"edge": prior}
        for key, p in probs.items():
            np.testing.assert_allclose(p.sum(2), mass, atol=1e-8)
            directed[key] = np.c_[p.reshape(n, 50), prior[:, -1]]
        base = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        winner = {
            key: np.clip(base + 0.5 * ((p[:, :50] - prior[:, :50]) * values).sum(1), 0, 1)
            for key, p in directed.items()
        }

        def victim(p):
            out = np.zeros((n, 11))
            for j in range(10):
                out[:, j] = p[:, :50][:, j == J].sum(1)
            out[:, -1] = p[:, -1]
            return out

        w = weights(dev)
        for name, target, pred in [
            ("pair", truth[:n], directed),
            ("victim", victim(truth[:n]), {key: victim(p) for key, p in directed.items()}),
            ("win", dev.win.to_numpy(), winner),
        ]:
            for key, p in pred.items():
                if key == "full":
                    continue
                u = (p - target) ** 2
                v = (pred["full"] - target) ** 2
                if u.ndim == 2:
                    u, v = u.sum(1), v.sum(1)
                rows.append(
                    dict(
                        split=split,
                        task=name,
                        control=key,
                        reference=w @ u,
                        brier=w @ v,
                        ece=score(pred["full"], target, w)["ece"] if name == "win" else np.nan,
                        **interval(dev, w, u - v),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "replyassign.csv", index=False)


if __name__ == "__main__":
    main()
