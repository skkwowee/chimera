"""Quartz. Does the preplant correction transport to another outcome?

Use precisely the earlier-clock Sumac versus Credit logit shift on
5v4 openings. Test the direction implied by a stronger leader on losing
numerical superiority, finishing level or behind, the original killer
falling on equalization and another teammate falling instead. The
magnitudes are fixed sensitivity checks chosen after the win study.
No forecast training. No current outcome enters prediction. An apparent
effect on the winner alone cannot establish improved action reasoning.
"""

import numpy as np
import pandas as pd
from quartzscore16 import OUT, SPLITS, bootstrap, development, labels, load, panels, parts, read, targets, values
from scipy.special import expit, logit


def shift(z, s, ix):
    with np.load(OUT / "islegrid-local.npz") as f:
        mask = f[s + "_test"].any(0)
        row = f["r"][mask]
    with np.load(OUT / "estuarygrid-local.npz") as f:
        np.testing.assert_array_equal(f["row"][mask], row)
        round_id = f["r"][mask]
        event = f["tick"][mask]
    with np.load(OUT / f"sumacblend-{s}-clock-local.npz") as f:
        np.testing.assert_array_equal(row, f["r"])
        new = f["average"]
    with np.load(OUT / f"rowanblend-{s}-clock-local.npz") as f:
        np.testing.assert_array_equal(row, f["r"])
        old = f["credit"]
    delta = (logit(new.clip(0.001, 0.999)) - logit(old.clip(0.001, 0.999))).clip(-0.75, 0.75)
    pauses = dict()
    for j, r in enumerate(round_id):
        pauses.setdefault(r, []).append(j)
    use = np.zeros(len(ix))
    for k, j in enumerate(ix):
        earlier = [idx for idx in pauses[z["r"][j]] if event[idx] < z["tick"][j]]
        if earlier:
            use[k] = delta[max(earlier, key=lambda idx: event[idx])]
    return np.where(z["i"][ix] < 5, -use, use)


def main():
    z, _ = load()
    d = development()[0]
    t = targets(z)
    rows = []
    for s in SPLITS:
        i, q, w = read(z, s, "direct")
        g = panels(z, i)["opening"]
        ix = i[g]
        sign = shift(z, s, ix)
        _, p, y = parts(z, t, ix, q[g])
        pred = values(p)
        truth = labels(y)
        k = z["i"][ix]
        pred["killer"] = p[np.arange(len(ix)), k % 5].sum((1, 2, 3))
        pred["ally"] = pred["drop"] - pred["killer"]
        truth["killer"] = y["victim"] == k
        truth["ally"] = truth["drop"] & ~truth["killer"]
        pred["lose"] = np.where(k < 5, 1 - w[g], w[g])
        truth["lose"] = d.win.to_numpy()[z["r"][ix]] != (k < 5)
        stat = bootstrap(d, z["r"][ix])
        for key in ("drop", "down", "killer", "ally", "lose"):
            a = pred[key].astype(float)
            y0 = truth[key]
            before = (a - y0) ** 2
            for fraction in (0.25, 0.5):
                b = expit(logit(a.clip(1.0e-8, 1 - 1.0e-8)) + fraction * sign)
                after = (b - y0) ** 2
                rows.append(
                    dict(
                        split=s,
                        task=key,
                        n=len(g),
                        fraction=fraction,
                        rate=y0.mean(),
                        expected=b.mean(),
                        base=before.mean(),
                        score=after.mean(),
                        **stat(before - after),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "quartztransport.csv", index=False, float_format="%.10f")
    print(table.query("split=='strict' and fraction==.5").to_string(index=False))


if __name__ == "__main__":
    main()
