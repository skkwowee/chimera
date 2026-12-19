"""Fold-trained opening gear interactions with time and surviving numbers, preplant only."""

import numpy as np
import pandas as pd
from freezeshift16 import design
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression
from weightbuy16 import gear


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    pre, pistol, phase, freeze = design(d, h)
    x = h[:, -1]
    f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:, 0]
    op = gear(f[:, :, 0], f[:, :, 2])[0]
    now = gear(x[:, :, 5], x[:, :, 7])[0]
    count = (x[:, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    balance = np.sign(count[:, 0] - count[:, 1])
    time = d.seconds.to_numpy()
    late = time >= 60
    lead = op >= 1000

    def sides(v):
        return np.c_[v >= 1000, v <= -1000]

    def cross(a, b):
        return (a[:, :, None] * b[:, None, :]).reshape(len(d), -1)

    status = np.c_[balance > 0, balance < 0]
    clock = np.c_[time / 100 - 0.5, late]
    main = np.c_[freeze, status, late, sides(op), sides(now)]
    pair = np.c_[
        main,
        cross(status, clock),
        cross(sides(op), clock),
        cross(sides(op), status),
        cross(sides(now), clock),
        cross(sides(now), status),
    ]
    models = dict(
        phase=phase,
        freeze=freeze,
        main=main,
        pair=pair,
        opening=np.c_[pair, cross(sides(op), cross(status, clock))],
        current=np.c_[pair, cross(sides(now), cross(status, clock))],
        smooth=np.c_[pair, cross(np.c_[op / 5000, abs(op) / 5000], cross(status, clock))],
    )
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        shift = np.load(OUT / f"clockweights-{split}-local.npz")
        gated = np.where(lead[:n], np.clip(ref + 0.5 * (shift["series"][1] - shift["window"][1]), 0, 1), ref)
        for mode in ("windows", "series"):
            raw = {k: np.zeros(n) for k in models}
            visited = np.zeros(n, int)
            for _, _, tr, te in folds(d, split == "maps"):
                tr = tr[pre[tr]]
                te = te[pre[te]]
                if not len(te):
                    continue
                assert not np.intersect1d(tr, te).size
                visited[te] += 1
                sw = 1 / d.iloc[tr].groupby("series").series.transform("size").to_numpy()
                for k, z in models.items():
                    fit = LogisticRegression(C=0.1, max_iter=400).fit(
                        z[tr], y[tr], sample_weight=sw / sw.mean() if mode == "series" else None
                    )
                    raw[k][te] = fit.predict_proba(z[te])[:, 1]
            np.testing.assert_array_equal(visited, pre[:n])
            if mode == "windows":
                saved = np.load(OUT / f"freezescore-{split}-local.npz")
                for key, old in [("phase", "both"), ("freeze", "freeze_weapons")]:
                    np.testing.assert_allclose(raw[key], saved[old], atol=1e-9)
            for k, control in [
                ("freeze", "phase"),
                ("main", "freeze"),
                ("pair", "main"),
                ("pair", "freeze"),
                ("opening", "pair"),
                ("current", "pair"),
                ("smooth", "pair"),
                ("opening", "freeze"),
                ("opening", "phase"),
            ]:
                p = np.clip(ref + 0.5 * (raw[k] - raw[control]), 0, 1)
                loss = (p - y[:n]) ** 2
                gain = (ref - y[:n]) ** 2 - loss
                by = pd.Series(w * gain).groupby(dev.series.to_numpy()).sum()
                keep = ~dev.series.isin(by.nlargest(2).index).to_numpy()
                rows.append(
                    dict(
                        split=split,
                        fit=mode,
                        model=k,
                        control=control,
                        brier=w @ loss,
                        ece=score(p, y[:n], w)["ece"],
                        vs_gate=w @ ((gated - y[:n]) ** 2 - loss),
                        omit_two=np.average(gain[keep], weights=w[keep]),
                        late_t=w @ (gain * (late & lead)[:n]),
                        pistol=w @ (gain * pistol[:n]),
                        **interval(dev, w, gain),
                    )
                )
            np.savez(OUT / f"buytempo-{split}-{mode}-local.npz", **raw)
    pd.DataFrame(rows).to_csv(OUT / "buytempo.csv", index=False)


if __name__ == "__main__":
    main()
