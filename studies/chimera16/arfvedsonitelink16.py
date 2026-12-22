"""Arfvedsonite. Do the shooter's forecasts improve round prediction?

Turn each shooter's chance of killing their first gun damage target
into the corresponding recipient forecast. These are different
events. A shooter can kill a later target or several opponents.
Use a half blend with the recipient's own kill estimates, or just
shift mass between attackers at fixed death probability. Cap total
death at one per person, rescale remaining outcomes proportionally.
The recipient law indexes actual finishers on death and first
damage sources on survival. Keep the cross terms and branch prices
fixed. Development only.
"""

import numpy as np
import pandas as pd
from arfvedsonitechain16 import FILE, MAIN, development, read
from crocidolitefold16 import combine, reduce, table_for, team, transfer
from crocidolitescore16 import common
from riebeckiteprice16 import OLD, OUT, SAVE, assess_one, injury, label, selected
from riebeckiteready16 import FILE as PRIOR
from riebeckiteready16 import pack, targets


def reverse(q):
    p = q[:, :, :, :15].sum(2, dtype=float).reshape(-1, 10, 5, 3)[:, :, :, 1:].sum(3)
    return np.concatenate([p[:, 5:].transpose(0, 2, 1), p[:, :5].transpose(0, 2, 1)], 1)


def mix(base, v, amount=0.5, keep=False):
    a = base.copy().astype(float)
    a /= a.sum(2, keepdims=True)
    src = a[:, :, 2:15:3].copy()
    v = v / v.sum(2, keepdims=True).clip(1)
    old = src.sum(2, keepdims=True)
    if keep:
        mass = v.sum(2, keepdims=True)
        v = np.where(mass > 1e-15, v * old / mass.clip(1e-15), src)
    new = src * (1 - amount) + v * amount
    a[:, :, 2:15:3] = 0
    a *= (1 - new.sum(2, keepdims=True)).clip(0) / a.sum(2, keepdims=True).clip(1e-16)
    a[:, :, 2:15:3] = new
    np.testing.assert_allclose(a.sum(2), 1, atol=1e-6)
    if keep:
        np.testing.assert_allclose(new.sum(2, keepdims=True), old, atol=1e-6)
    return a


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    truth = team(np.eye(36)[idx[m]])
    actual = common(reduce(pack(targets(z)[0][m])))
    rows = []
    for s in ("strict", "teams", "maps"):
        raw = selected(PRIOR, z, s, m, ["kit"])["kit"]
        q = reduce(raw)
        cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
        with np.load(SAVE) as f, np.load(FILE) as g:
            for k in ("r", "tick", "killer", "dt"):
                for h in (f, g):
                    np.testing.assert_array_equal(h[k], z[k][m])
            rates = f[s + "_base_rates"]
            state = f[s + "_base_state"]
            actor = {k: reverse(g[s + "_" + k]) for k in MAIN}
            if s == "strict":
                for k in ("stale", "blank", "peer"):
                    actor[k] = reverse(g[s + "_" + k])
        blend = {k: mix(q, v) for k, v in actor.items()}
        blend.update(prior=q, identity=mix(q, actor["chain"], keep=True), shooter=mix(q, actor["chain"], 1))
        pred = {}
        for k, v in blend.items():
            tab, _, w = table_for(v, cross)
            p = combine(transfer(tab, w))
            a = team(p)
            pred[k] = dict(common(v), balance=a["balance"], joint=a["joint"], win=(rates * p).sum(1))
        for k in ("finish", "death", "injury", "balance", "joint", "win"):
            value = z["win"][m] if k == "win" else (truth if k in ("balance", "joint") else actual)[k]
            models = {key: a[k] for key, a in pred.items()}
            if k == "win":
                models.update(state=state)
            assess_one(rows, here, fr, s, np.ones(m.sum(), bool), "all", k, value, models, "chain")
        print(s, {k: round(float(((v["win"] - z["win"][m]) ** 2).mean()), 8) for k, v in pred.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "arfvedsonitelink.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
