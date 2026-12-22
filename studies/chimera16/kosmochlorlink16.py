"""Kosmochlor. Transfer just the response predictions into team odds.

Keep the entire Focus distribution of injuries and finishers. For
each victim and predicted finisher, replace the conditional survival
and reply timing by those of Cover or Direct. Use Augite's existing
81 branch prices. Compare pricing later falls only against ignoring
these flags, and pricing all falls. Count additionally changes the
alive advantage on later falls. Flags assume conditionally independent
replies across victims despite potentially shared finishers. This
assumption can count the same reply twice in the flag probability.
Verify conservation of the original injury probabilities. Development.
"""

import numpy as np
import pandas as pd
from augitelink16 import FLAG, OLD, PRICE, actor, context, extend, realized, selected
from kosmochlorscore16 import OUT, assess_one, collect, development, forecasts, injury, label, labels, models, read


def transfer(base, v):
    q = base.copy()
    a = base[:, :, 10:20].reshape(-1, 10, 5, 2).sum(3)
    b = v[:, :, 10:20].reshape(-1, 10, 5, 2).sum(3)
    scale = a / b.clip(1e-30)
    loss = v[:, :, 11:20:2] * scale
    q[:, :, 11:20:2] = loss
    q[:, :, 10:20:2] = a - loss
    # Preserve the total probability of a different first shooter
    # for each killer. Split that component by the new survival law.
    switch = base[:, :, 21:31].reshape(-1, 10, 5, 2).sum(3)
    q[:, :, 21:31] = (q[:, :, 10:20].reshape(-1, 10, 5, 2) * (switch / a.clip(1e-30))[..., None]).reshape(-1, 10, 10)
    np.testing.assert_allclose(q[:, :, 21:31].reshape(-1, 10, 5, 2).sum(3), switch, atol=1e-7)
    q[:, :, 31:] = v[:, :, 31:] * scale
    np.testing.assert_allclose(q[:, :, :21].sum(2), 1, atol=1e-6)
    return q


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    idx = label(z, *injury(z)[:2])[0][m]
    q = collect(labels(z)[0][m])
    y = actor(q, q[:, :, 31:])
    y["win"] = z["win"][m]
    y["flags"] = FLAG[realized(q, idx)].astype(float)
    rows = []
    for s in ("strict", "teams", "maps"):
        rates = models(PRICE, z, m, s)
        raw = {k: v.astype(float) for k, v in forecasts(z, m, s)[0].items()}
        cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
        pred = {}
        for k in ("cover", "direct", "focus", "augite", "replace", "separate"):
            v = raw[k] if k in raw else transfer(raw["focus"], raw["cover" if k == "replace" else "direct"])
            info = context(v, cross)
            late = v[:, :, 31:]
            u = extend(info, v, late)
            both = extend(info, v, v[:, :, 11:20:2])
            a = actor(v, late)
            a.update(win=(u * rates["late"]).sum(1), flags=u @ FLAG)
            pred[k] = a
            pred[k + "_count"] = dict(win=(u * rates["count"]).sum(1))
            pred[k + "_any"] = dict(win=(both * rates["any"]).sum(1))
            pred[k + "_base"] = dict(win=(u * rates["base"]).sum(1))
        np.testing.assert_allclose(pred["replace_base"]["win"], pred["focus_base"]["win"], atol=1e-7)
        for task in ("late", "early", "fallen", "safe", "flags", "win", "extended"):
            p = {k: v[task] for k, v in pred.items() if task in v}
            assess_one(rows, here, fr, s, np.ones(len(fr), bool), "all", task, y[task], p, "replace")
        print(
            s,
            {
                k: round(float(((v["win"] - y["win"]) ** 2).mean()), 8)
                for k, v in pred.items()
                if k.startswith("replace") or k == "focus_base"
            },
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT / "kosmochlorlink.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
