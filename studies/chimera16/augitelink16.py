"""Augite. Does a later reply change the round forecast?

Retain the matched injury tables and the single-death correction.
Conditional on each victim being killed, split the lethal mass
by the forecast that the finisher also dies after the deadline.
Assume these flags independent given the five paired outcomes.
This approximates shared finishers. Carry the two team flags
through the table product by inclusion and exclusion. Check that
the 81 probabilities collapse back to the same 36 injury states.
Compare against earlier pricing on exactly the same marginals.
Development only. Whole-series intervals hold predictions fixed.
"""

import numpy as np
import pandas as pd
from aegirineprice16 import OLD, assess_one, local, models, selected, terms
from akaganeitescore16 import TRANSITION
from augiteprice16 import BASE, FLAG, OUT, injury, label, realized
from augiteprice16 import FILE as PRICE
from augitereply16 import FILE, MAIN, TEST, collect, truth
from augitescale16 import FILE as TRAIL
from augitescale16 import development, read
from crocidolitefold16 import combine, reduce, table_for, transfer


def product(p):
    # Deleting late paths leaves a subprobability measure.
    out = np.zeros((len(p), 6, 6))
    out[:, 0, 0] = 1
    a = TRANSITION.reshape(24, 6)
    for i in range(5):
        u = np.einsum("nij,nab->niajb", out, p[:, i], order="C").reshape(-1, 24, 24)
        out = a.T @ (u @ a)
    return out.reshape(-1, 36)


def context(q, cross):
    a = reduce(q)
    table, seq, w = table_for(a, cross)
    tab = transfer(table, w)
    return tab, seq, combine(tab)


def extend(info, q, cost):
    tab, seq, base = info
    risk = q[:, :, 10:20].sum(2)
    frac = cost.sum(2) / risk.clip(1e-20)
    assert frac.max() <= 1 + 1e-6
    row = np.arange(len(seq))[:, None]
    left = 1 - frac[row, seq // 5]
    right = 1 - frac[row, 5 + seq % 5]
    a = tab.copy()
    a[:, :, 3, :] *= left[..., None]
    l = product(a)
    a[:, :, :, 3] *= right[..., None]
    none = product(a)
    a = tab.copy()
    a[:, :, :, 3] *= right[..., None]
    r = product(a)
    p = np.stack([none, r - none, l - none, base - l - r + none], 2)
    full = p[:, BASE, FLAG[:, 0].astype(int) + 2 * FLAG[:, 1]]
    assert full.min() > -1e-9
    full = full.clip(0, 1)
    np.testing.assert_allclose(full @ np.eye(36)[BASE], base, atol=1e-7)
    return full


def actor(q, late):
    fall = q[:, :, 11:20:2]
    v = terms(q[:, :, :31])
    return dict(
        full=v["full"],
        death=v["death"],
        fallen=v["fallen"],
        safe=v["safe_pair"],
        early=(fall - late).sum(2),
        late=late.sum(2),
        pair=late,
        extended=np.concatenate([q[:, :, :10], q[:, :, 10:20:2], fall - late, late, q[:, :, 20:21]], 2),
    )


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    keep = np.ones(m.sum(), bool)
    killer = local(z)[m] == z["killer"][m, None]
    idx = label(z, *injury(z)[:2])[0][m]
    q = collect(truth(z)[m])
    actual = actor(q, q[:, :, 31:])
    actual["branch"] = np.eye(81)[realized(q, idx)]
    actual["flags"] = actual["branch"] @ FLAG
    actual["win"] = z["win"][m]
    rows = []
    for s in ("strict", "teams", "maps"):
        rates = models(PRICE, z, m, s)
        raw = {k: v.astype(float) for k, v in models(FILE, z, m, s).items()}
        assert set(raw) == set(MAIN + (TEST if s == "strict" else ()))
        old = models(TRAIL, z, m, s)["n960"].astype(float)
        cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
        pred = {}
        for k, v in raw.items():
            p = actor(v, v[:, :, 31:])
            if k in MAIN:
                info = context(v, cross)
                b = extend(info, v, v[:, :, 31:])
                p.update(branch=b, flags=b @ FLAG, win=(b * rates["late"]).sum(1))
                pred[k + "_old"] = dict(win=(b * rates["base"]).sum(1))
                pred[k + "_count"] = dict(win=(b * rates["count"]).sum(1))
                if k == "split":
                    anylaw = extend(info, v, v[:, :, 11:20:2])
                    pred["any"] = dict(win=(anylaw * rates["any"]).sum(1))
                    pred["zero"] = dict(late=np.zeros_like(actual["late"]), pair=np.zeros_like(actual["pair"]))
                    fall = v[:, :, 11:20:2]
                    allocations = dict(
                        constant=fall * rates["fraction"][:, 1, None, None],
                        death_rate=(fall + v[:, :, 10:20:2]) * rates["fraction"][:, 0, None, None],
                    )
                    for name, cost in allocations.items():
                        c = extend(info, v, cost)
                        ref = dict(
                            branch=c, flags=c @ FLAG, win=(c * rates["late"]).sum(1), late=cost.sum(2), pair=cost
                        )
                        if name == "constant":
                            ref.update(early=(fall - cost).sum(2))
                        pred[name] = ref
            pred[k] = p
        a = terms(old)
        pred["plain"] = dict(
            full=a["full"],
            safe=a["safe_pair"],
            death=a["death"],
            fallen=a["fallen"],
            win=(context(old, cross)[2] * rates["base"][:, np.flatnonzero((~FLAG).all(1))]).sum(1),
        )
        for task, y in actual.items():
            choices = {k: v[task] for k, v in pred.items() if task in v}
            assess_one(rows, here, fr, s, keep, "all", task, y, choices, "split")
            if task in ("late", "early", "fallen", "death"):
                assess_one(
                    rows,
                    here,
                    fr,
                    s,
                    keep,
                    "trade",
                    task,
                    y[killer],
                    {k: v[killer] for k, v in choices.items()},
                    "split",
                )
        print(
            s,
            {k: round(float(((v["win"] - actual["win"]) ** 2).mean()), 8) for k, v in pred.items() if "win" in v},
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT / "augitelink.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
