"""Quartz. Does a better lead forecast help predict the round winner?

Development sensitivity on first 5v4 clocks. Fit three mean winner
rates on each training fold's opening 5v4s for continuous lead, lost
and regained at deadline, and no lead at deadline. Use a symmetric
Beta(2,2) prior within each category. Every test probability difference
compares two forecasts formed at the same opening. The difference in
P(lost) times the restored minus uninterrupted rate, plus the difference
in P(behind or level) times the final loss minus restored rate, equals
the change in expected value under this three-rate model. Use the sum
as a linear correction to Orchid Chain. No observed test paths, no
Sumac correction, no inputs from future clocks. Peony trains two
binary models and does not guarantee joint coherence. All tests are
exploratory. Full applies Direct minus Peony. Mix halves the difference.
"""

import numpy as np
import pandas as pd
from orchidvalue16 import panel
from peonyhold16 import advantage, observed, paths, predictors, read, truth
from quartzscore16 import OUT, SPLITS, bootstrap, development, first, load, panels, parts, targets, values
from quartzscore16 import read as forecast


def main():
    z = read()
    raw, control = predictors(z)
    obs, loss, shot = observed(z)
    actual, margin = truth(z)
    lost, _, _ = paths(z, margin["bridge"])
    state, _ = load()
    t = targets(state)
    d = development()[0]
    rows = []
    active = np.flatnonzero(z["active"])
    opening = np.zeros(len(lost), bool)
    opening[active[first(z["r"][active], z["tick"][active], -active)]] = True
    opening &= (z["left"] == 5) & (z["right"] == 4)
    end = np.where(lost > 512, 0, np.where(margin["bridge"] >= 0, 1, 2))
    own = np.where(z["sign"] > 0, z["frame"].win, 1 - z["frame"].win)
    for s in SPLITS:
        ix, bank, _ = panel(z, obs, loss, shot, raw, control, s)
        i, q, _ = forecast(state, s, "direct")
        np.testing.assert_array_equal(ix, i)
        _, p, y = parts(state, t, i, q)
        a = values(p)
        g = panels(state, i)["opening"]
        u = ix[g]
        np.testing.assert_array_equal(np.sort(u), ix[opening[ix]])
        np.testing.assert_array_equal(y["lag"][g], lost[u])
        b = {}
        for key, fail in dict(drop=lost <= 512, down=margin["bridge"] < 0).items():
            model, _ = advantage(z, actual, control, s, i, loss, dict(bridge=-fail.astype(int)))
            b[key] = 1 - model["both"]
        rates = np.full((len(g), 3), np.nan)
        for tr, te in zip(z["train"][s], state["test"][s], strict=True):
            k = tr & opening
            v = te[u]
            if not v.any():
                continue
            assert not np.intersect1d(z["r"][u[v]], z["r"][k]).size
            counts = np.bincount(end[k], minlength=3)
            wins = np.bincount(end[k], weights=own[k], minlength=3)
            rates[v] = (wins + 2) / (counts + 4)
        assert np.isfinite(rates).all()
        h = z["sign"][u]
        shift = h * (a["drop"][g] - b["drop"][g]) * (rates[:, 1] - rates[:, 0])
        value = h * (a["down"][g] - b["down"][g]) * (rates[:, 2] - rates[:, 1])
        base = bank["chain"][g]
        target = z["frame"].win.to_numpy()[u]
        error = (base - target) ** 2
        stat = bootstrap(d, z["r"][u])
        for key, delta in dict(mix=0.5 * (shift + value), full=shift + value, loss=value, return_only=shift).items():
            q = (base + delta).clip(0.001, 0.999)
            r = (q - target) ** 2
            rows.append(
                dict(
                    split=s,
                    model=key,
                    n=len(u),
                    base=error.mean(),
                    score=r.mean(),
                    unbroken=rates[:, 0].mean(),
                    restored=rates[:, 1].mean(),
                    down=rates[:, 2].mean(),
                    crossing=(b["drop"][g] < b["down"][g]).sum(),
                    change=abs(q - base).mean(),
                    **stat(error - r),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "quartzprice.csv", index=False, float_format="%.10f")
    print(table.query("model=='mix'").to_string(index=False))


if __name__ == "__main__":
    main()
