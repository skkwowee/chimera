"""Esseneite. Score responses without prior knowledge of a casualty.

Fix Omphacite Focus injury and finisher probabilities and opponent
dependence. For every possible victim and opposing finisher
multiply by the corresponding conditional response distribution.
Aggregate on the same 36 and 81 team states and fixed prices as
Kosmochlor. Compare among estimators at identical marginal gun
death risk. No actual finisher or death enters these forecasts.
Series bootstrap with fixed development predictions.
"""

import numpy as np
import pandas as pd
from augitelink16 import FLAG, OLD, PRICE, context, extend, realized, selected
from esseneitescore16 import FILE, previous, rows
from kosmochlorscore16 import FOCUS, OUT, assess_one, collect, development, injury, label, labels, models, read


def estimates(z, m, s, idx):
    v = {k: u[:, :13].astype(float) for k, u in models(FILE, z, m, s).items()}
    v.update(previous(z, m, s, idx))
    v["mix"] = (v["chain"] + v["cover"]) / 2
    return v


def law(base, idx, p):
    death = base[:, :, 10:20].reshape(-1, 10, 5, 2).sum(3)
    grouped = p[:, 1:].reshape(-1, 2, 6)
    r = np.zeros((*death.shape, 6))
    later = np.zeros_like(death)
    r[idx] = death[idx][:, None] * grouped.sum(1)
    later[idx] = death[idx] * grouped[:, 1].sum(1)
    assert (later <= r.sum(3) + 1e-6).all()
    return r, later


def scores(r, late):
    loss = r.sum(3)
    return dict(
        reply=loss.sum(2), late=late.sum(2), early=(loss - late).sum(2), identity=r[..., :5], gun=r[..., :5].sum((2, 3))
    )


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    idx = rows(z, m)
    y, r, _, _ = labels(z)
    actual = collect(y[m])
    state = label(z, *injury(z)[:2])[0][m]
    target = scores(r[m], actual[:, :, 31:])
    target.update(win=z["win"][m], flags=FLAG[realized(actual, state)].astype(float))
    out = []
    for s in ("strict", "teams", "maps"):
        v = estimates(z, m, s, idx)
        base = models(FOCUS, z, m, s)["focus"].astype(float)
        cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
        info = context(base, cross)
        price = models(PRICE, z, m, s)
        pred = {}
        for k, p in v.items():
            r, late = law(base, idx, p)
            a = scores(r, late)
            if k in ("chain", "direct", "cover", "mix", "joint_direct", "clock", "wound"):
                full = extend(info, base, late)
                a.update(win=(full * price["late"]).sum(1), flags=full @ FLAG)
                if k in ("chain", "cover", "direct", "mix"):
                    anylaw = extend(info, base, r.sum(3))
                    pred[k + "_any"] = dict(win=(anylaw * price["any"]).sum(1))
                if k == "cover":
                    pred["baseline"] = dict(win=(full * price["base"]).sum(1))
            pred[k] = a
        for task, t in target.items():
            p = {k: u[task] for k, u in pred.items() if task in u}
            for test in ("chain", "mix", "cover"):
                assess_one(out, here, fr, s, np.ones(len(fr), bool), "all", task, t, p, test)
        print(
            s,
            {k: round(((v["win"] - target["win"]) ** 2).mean().item(), 8) for k, v in pred.items() if "win" in v},
            flush=True,
        )
    pd.DataFrame(out).to_csv(OUT / "esseneitelink.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
