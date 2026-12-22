"""Dioptase. Integrate survivor HP and movement into round estimates.

Within each count pair take exact conditional survival probabilities.
Given individual survival, approximate HP and site presence by marginal
predictions and multiply to approximate local HP. Apply half the fitted
log odds change at expected features to each prior Bayberry price.
Primary joint versus the unchanged count model. Development only.
Current holds survivor HP fixed. Static holds site membership fixed.
Peer rotates expected wound fractions among living teammates. Uniform
spreads each side's losses equally. Health omits the arrival adjustment.
"""

import numpy as np
import pandas as pd
from dioptasefit16 import features
from dioptasefit16 import path as prices
from dioptasemass16 import path
from dioptasescore16 import OUT, SPLIT, boot, data, price, scopes
from monaziteear16 import indices
from scipy.special import expit, logit


def panel(z, s):
    t = z["t"]
    n = len(t["r"])
    live = t["live"]
    with np.load(prices(s)) as f:
        c = dict(f)
    with np.load(path(s)) as f:
        p = {k: f[k].astype(float) for k in ("joint", "count", "cost", "death")}
        np.testing.assert_array_equal(f["e"], t["e"])
    np.testing.assert_array_equal(c["e"], t["e"])
    cost, _, _ = price(z, s)
    count = p["count"]
    np.testing.assert_allclose(count.sum(1), 1, atol=2e-6)
    alive = live - p["death"]
    np.testing.assert_allclose(p["joint"].sum(1), alive, atol=2e-6)
    surv = p["joint"] / count[:, :, None].clip(min=1e-25)
    slots = np.arange(36)
    left = z["count"][:, None] - np.stack([slots % 6, slots // 6], 1)
    support = count > 1e-8
    np.testing.assert_allclose(surv.reshape(n, 36, 2, 5).sum(3)[support], left[support], atol=2e-6)
    uniform = np.repeat(left.clip(0) / z["count"][:, None].clip(1), 5, axis=2) * live[:, None]
    chip = (p["cost"] / alive.clip(1e-6)).clip(0, 1)
    peer = chip[np.arange(n)[:, None], indices(live)]
    signs = np.repeat([1.0, -1.0], 5)
    prob = {"base": (cost * count).sum(1)}
    truth = z["last"] * c["target"]
    score = {}
    for key, health, area, law in [
        ("joint", chip, c["access"], surv),
        ("current", 0, c["access"], surv),
        ("static", chip, c["current"], surv),
        ("peer", peer, c["access"], surv),
        ("reverse", chip, c["reverse"], surv),
        ("still", chip, c["still"], surv),
        ("uniform", chip, c["access"], uniform),
        ("health", chip, c["access"], surv),
    ]:
        kind = "hp" if key == "health" else "joint"
        hp = z["hp"] * (1 - health)
        g = features(hp, area, live, c["gear"])
        beta = c[kind + "_weight"]
        delta = (g[:, :, : beta.shape[1]] * beta[:, None, :]).sum(2) * signs
        shift = c[kind] + (law @ delta[:, :, None]).squeeze(-1)
        price_new = expit(logit(cost.clip(1e-8, 1 - 1e-8)) + 0.5 * shift)
        prob[key] = (price_new * count).sum(1)
        if key != "health":
            local = (count[:, None, :] @ law).squeeze(1) * hp * area
            score[key] = ((truth - local) ** 2).sum(1) / live.sum(1)
    score["base"] = ((truth - z["hp"] * c["current"] * alive) ** 2).sum(1) / live.sum(1)
    return prob, score


def main():
    z = data()
    masks = scopes(z)
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        prob, score = panel(z, s)
        for task, d in dict(win={k: (v - z["y"]) ** 2 for k, v in prob.items()}, local=score).items():
            for k, v in d.items():
                if k == "joint":
                    continue
                for tag, i in masks.items():
                    a, b = d["joint"][i], v[i]
                    rows.append(
                        dict(
                            split=s,
                            scope=tag,
                            task=task,
                            ref=k,
                            n=len(i),
                            score=a.mean(),
                            base=b.mean(),
                            shift=abs(prob[k][i] - prob["joint"][i]).mean(),
                            **stats[tag](b - a),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dioptaseprice.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and ref=='base'").to_string(index=False))


if __name__ == "__main__":
    main()
