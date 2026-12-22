"""Quartz. Stress the apparent advantage of selected history adjustments.

Freeze each demo round's first regular preplant difference between Sumac
Average and Rowan Credit. Use the same capped shift as quartzvalue16.
Compare this round with the immediately preceding round in the same
side block and all earlier rounds there. Require a current first pause
strictly before the kill, plus a prior consecutive round. No result goes
into any forecast. A prediction stored for one earlier clock cannot
identify what anyone here perceived. Same archived development panels,
so this can localize sensitivity but cannot remove selection bias.
"""

import numpy as np
import pandas as pd
from heatherscore16 import bootstrap, development
from orchidvalue16 import OUT, first, observed, panel, predictors, read
from scipy.special import expit, logit


def timing(z, d, s, ix):
    with np.load(OUT / "islegrid-local.npz") as f:
        k = f[s + "_test"].any(0)
        row = f["r"][k]
        fold = f[s + "_test"][:, k].argmax(0)
    with np.load(OUT / "estuarygrid-local.npz") as f:
        np.testing.assert_array_equal(f["row"][k], row)
        tick = f["tick"][k]
        rid = f["r"][k]
    with np.load(OUT / f"rowanblend-{s}-clock-local.npz") as f:
        np.testing.assert_array_equal(f["r"], row)
        base = f["credit"]
    with np.load(OUT / f"sumacblend-{s}-clock-local.npz") as f:
        np.testing.assert_array_equal(f["r"], row)
        avg = f["average"]

    def log(x):
        return logit(x.clip(0.001, 0.999))

    diff = (log(avg) - log(base)).clip(-0.75, 0.75)
    who, at = np.unique(rid, return_index=True)
    assert np.all(rid[1:] >= rid[:-1])
    assert (tick[1:][rid[1:] == rid[:-1]] > tick[:-1][rid[1:] == rid[:-1]]).all()
    frame = d.iloc[who].reset_index(drop=True)
    rnd = frame["round"].to_numpy()
    phase = np.where(rnd <= 24, (rnd - 1) // 12, 2 + (rnd - 25) // 3)
    group = frame.groupby(["series", "demo", phase]).ngroup().to_numpy()
    lag = np.full(len(who), -1)
    previous = np.zeros(len(who))
    for key in np.unique(group):
        block = np.flatnonzero(group == key)
        block = block[np.argsort(rnd[block])]
        assert np.unique(fold[at[block]]).size == 1
        assert np.all(np.diff(tick[at[block]]) > 0)
        for m in range(1, len(block)):
            a, b = block[m - 1 : m + 1]
            if rnd[b] != rnd[a] + 1:
                continue
            lag[b] = a
            previous[b] = diff[at[block[:m]]].mean()
    j = np.searchsorted(who, z["r"][ix])
    np.testing.assert_array_equal(who[j], z["r"][ix])
    eligible = (lag[j] >= 0) & (tick[at[j]] < z["tick"][ix])
    x = diff[at[j]]
    earlier = diff[at[np.maximum(0, lag[j])]]
    return eligible, dict(current=x, prior=earlier, mean=previous[j], innovation=x - previous[j])


def main():
    z = read()
    d = development()[0]
    raw, control = predictors(z)
    obs, loss, shot = observed(z)
    rows = []
    for s in ("strict", "teams", "maps", "extra"):
        ix, old, _ = panel(z, obs, loss, shot, raw, control, s)
        eligible, delta = timing(z, d, s, ix)
        p = old["chain"]
        bank = {k: expit(logit(p) + 0.5 * v) for k, v in delta.items()}
        bank["chain"] = p
        head = first(z["r"][ix], z["tick"][ix], -ix)
        opening = head[(z["left"][ix[head]] == 5) & (z["right"][ix[head]] == 4)]
        for key, group in [("all", np.arange(len(ix))), ("opening", opening)]:
            g = group[eligible[group]]
            ids = z["r"][ix[g]]
            y = d.win.to_numpy()[ids]
            stat = bootstrap(d, ids)
            for ref, name in [
                ("chain", "current"),
                ("chain", "prior"),
                ("chain", "mean"),
                ("chain", "innovation"),
                ("prior", "current"),
                ("mean", "current"),
            ]:
                a = (bank[ref][g] - y) ** 2
                b = (bank[name][g] - y) ** 2
                rows.append(
                    dict(
                        split=s,
                        scope=key,
                        n=len(g),
                        rounds=len(np.unique(ids)),
                        ref=ref,
                        model=name,
                        base=a.mean(),
                        score=b.mean(),
                        corr=np.corrcoef(delta["current"][g], delta["prior"][g])[0, 1],
                        **stat(a - b),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "quartzlag.csv", index=False, float_format="%.10f")
    print(table.query("split=='strict' and scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
