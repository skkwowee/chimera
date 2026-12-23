"""Whose recent injury carries the post-kill signal?
Freeze training and evaluation exclusions at observed pose refreshes.
Compare the shooter, other allies and opposing survivors. Model fresh
injury with the same decay as Crocoite fire. Conditional features are
recomputed for the four possible casualty states. Reuse the original
survival model. Round weights average losses across eligible misses.
"""

import numpy as np
import pandas as pd
from crocoiteorderhp16 import ad, co, designs, development, g, m, mi, p, wu


def augment(z, live, core):
    side = core[:, 0, None]
    slots = np.arange(10)[None, :]
    sign = side * (2 * (slots < 5) - 1)
    actor = slots == z["actor"][:, None]
    mate = (sign > 0) & ~actor
    enemy = sign < 0
    pulse = np.exp(-z["take1"] / 12)
    exposed = co.exposure(z, live)

    def add(*vals):
        return np.column_stack([core] + [(sign * live * v).sum(1) for v in vals])

    return dict(
        whole=add(pulse),
        actor=add(actor * pulse),
        mates=add(mate * pulse),
        foes=add(enemy * pulse),
        others=add(~actor * pulse),
        sidewise=add(pulse * actor, pulse * mate, pulse * enemy),
        sight=add(pulse * exposed),
        hidden=add(pulse * ~exposed.astype(bool)),
        visible_split=add(pulse * exposed, pulse * ~exposed.astype(bool)),
        fast=add(pulse * (z["take1"] < 8)),
        slow=add(pulse * (z["take1"] >= 8)),
        anyhit=add(z["take1"] < 32),
        delayed=add(np.exp(-z["take32"] / 12)),
    )


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, banks, sub, geo = designs(base, b)
    extended = augment(geo, geo["active"], models["fresh"])
    temp = {}
    for j, removed in enumerate(((), ("actor",), ("priority",), ("actor", "priority"))):
        live = sub["active"].copy()
        for role in removed:
            live[np.arange(len(live)), b[role]] = False
        for key, v in augment(sub, live, banks["fresh"][:, j]).items():
            temp.setdefault(key, []).append(v)
    y = b["outcome"][:, 2]
    idx = b["ix"]
    for key, v in temp.items():
        banks[key] = np.stack(v, 1)
        np.testing.assert_allclose(extended[key][idx], banks[key][:, 0])
    models.update(extended)
    keep = ~geo["changed"].any(1)
    used = keep[idx]
    r, inv = np.unique(base["r"][idx][used], return_inverse=True)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        basic = {k: models[k] for k in ("base", "full")}
        _, state, _ = co.fit(base, b, arms, w, extra, branch["full"], basic, {k: banks[k] for k in basic}, {}, cv)
        loss = {}
        for key in ["fresh", "full", *extended]:
            out = np.full(len(idx), np.nan)
            for train, test in zip(*cv, strict=True):
                te = test[idx] & used
                if not te.any():
                    continue
                estimate = wu.price(models[key], train & keep, base["y"][:, 4], 20)
                out[te] = (estimate(banks[key][te]) * state[te]).sum(1)
            err = (out[used] - y[used]) ** 2
            assert np.isfinite(err).all()
            loss[key] = (err[:, None], (np.bincount(inv, err) / np.bincount(inv))[:, None])
        print(split, {k: round(v[1].mean(), 6) for k, v in loss.items()}, flush=True)
        for j, (label, ids) in enumerate([("rows", base["r"][idx][used]), ("balanced", r)]):
            for ref in ("fresh", "whole"):
                for key in loss:
                    if key != ref:
                        g.summarize(
                            rows,
                            d.iloc[ids].reset_index(drop=True),
                            "round",
                            split,
                            label,
                            ref + "_vs_" + key,
                            ["win"],
                            loss[ref][j],
                            loss[key][j],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteorderrole.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
