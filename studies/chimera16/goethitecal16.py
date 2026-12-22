"""Goethite. Are named surviving trade forecasts too conservative?

After inspecting the strict 12% alerts, explore multiplying odds of
the ten named outcomes against the residual by 1.3. Compare a sharper
conditional identity distribution, an alert-specific adjustment, and
adapting with previously finished rounds. Never update within a round.
These are development diagnostics selected on this footage.
"""

import numpy as np
import pandas as pd
from goethitescore16 import CHAIN, OUT, assess, development, outcomes, sample, summary
from scipy.special import softmax


def past(frame, q, y):
    a = frame.groupby(["series", "demo"]).ngroup().to_numpy()
    rd = frame["round"].to_numpy()
    out = np.zeros(len(y))
    for g in np.unique(a):
        index = np.flatnonzero(a == g)
        seen = expected = 2.0
        for k in np.unique(rd[index]):
            now = index[rd[index] == k]
            out[now] = seen / expected
            seen += y[now].mean()
            expected += q[now].mean()
    return out.clip(0.6, 1.7)


def main():
    z = sample()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    idx = outcomes(z)
    obs = np.zeros((len(idx), 551), "f")
    obs[np.arange(len(idx)), idx] = 1
    y = summary(obs[:, :550].reshape(-1, 50, 11), idx)["survive"]
    rows = []
    for s in ("strict", "teams", "maps"):
        with np.load(CHAIN) as h:
            for k in ("r", "tick"):
                np.testing.assert_array_equal(h[k], z[k])
            v = h[s + "_chain"][:, :550].reshape(-1, 50, 11)
        base = summary(v, idx)["survive"].astype(float)
        p = 1 - base[:, -1]
        scale = past(frame, p, 1 - y[:, -1])
        top = base[:, :10].max(1)
        pick = base[:, :10].argmax(1)

        def adjust(w, base=base):
            a = base * np.broadcast_to(np.asarray(w), len(base))[:, None]
            a[:, -1] = base[:, -1]
            return a / a.sum(1, keepdims=True)

        sharp = softmax(np.log(base[:, :10].clip(1e-25)) * 1.25, axis=1)
        preds = dict(
            raw=base,
            extra=adjust(1.3),
            small=adjust(1.15),
            alert=adjust(np.where(top >= 0.05, 1.3, 1)),
            previous=adjust(scale),
            reverse=adjust(1 / scale),
            strong=adjust(1.55),
            sharp=np.c_[sharp * p[:, None], 1 - p],
        )
        assess(rows, z, frame, s, "survive", y, preds, ["extra", "previous"])
        for cut in (0.05, 0.12):
            ids = np.flatnonzero(top >= cut)
            i = ids[np.unique(z["r"][ids], return_index=True)[1]]
            score = {k: a[i, pick[i]] for k, a in preds.items()}
            assess(rows, dict(r=z["r"][i]), frame.iloc[i], s, f"rate_{cut}", y[i, pick[i]], score, ["extra"])
    pd.DataFrame(rows).to_csv(OUT / "goethitecal.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
