"""Crocoite path. Development-only post-kill health trajectories.

Score clean rounds exactly as in Crocoite order role. Select strictly
prior opposing positive firearm hits from the event log. Keep attacker
identity separate from number of hurt reports. Distinct sources do not
imply coordination. Compute losses over predicted casualty states and
average over eligible clocks within each round. Frozen limits attacker
survival to the trigger tick, live recomputes it for each casualty state.
Series intervals condition on fitted predictions and omit search correction.
"""

import numpy as np
import pandas as pd
from crocoiteorderhp16 import ad, co, designs, development, g, m, mi, p, wu


def history(base, z):
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T
    pick = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1) & (kind == 0) & (hp > 0)
    k = (100 * r[pick].astype(np.int64) + 10 * dst[pick] + src[pick]) * 10**7 + t[pick]
    o = np.argsort(k)
    k = k[o]
    cumulative = np.r_[0, np.cumsum(hp[pick][o], dtype=np.int64)]
    at = (100 * base["r"][:, None, None].astype(np.int64) + np.arange(100).reshape(1, 10, 10)) * 10**7 + base["t"][
        :, None, None
    ]

    def start(lag):
        return np.searchsorted(k, at - lag)

    stop = start(0)
    lo = start(32)
    prior = start(64)
    age = np.where(stop > 0, at - k[(stop - 1).clip(0)], 1000).clip(1, 1000)
    np.testing.assert_array_equal(age.min(2) - 1, z["take1"])
    dmg = cumulative[stop] - cumulative[lo]
    total = dmg.sum(2)
    return dict(
        edges=dmg > 0,
        total=total / 100,
        previous=(cumulative[lo] - cumulative[prior]).sum(2) / 100,
        early=(cumulative[stop] - cumulative[start(8)]).sum(2) / 100,
        nhit=(stop - lo).sum(2),
        oldhits=(lo - prior).sum(2),
        weighted=(np.exp(-(age - 1) / 12) * dmg / 100).sum(2),
    )


def augment(z, live, core):
    side = core[:, 0, None]
    sign = side * (2 * (np.arange(10)[None, :] < 5) - 1)
    pulse = np.exp(-z["take1"] / 12)
    total = z["total"]
    edges = z["edges"]
    counts = edges.sum(2)
    repeated = z["nhit"] >= 2
    multi = counts >= 2
    np.testing.assert_array_equal(counts > 0, z["take1"] < 32)
    surviving = (edges & live[:, None, :]).any(2)
    frozen = (edges & z["active"][:, None, :]).any(2)

    def add(*vals):
        return np.column_stack([core] + [(sign * live * v).sum(1) for v in vals])

    return dict(
        whole=add(pulse),
        loss=add(total),
        weighted=add(z["weighted"]),
        magnitude=add(pulse, total),
        past=add(pulse, z["previous"]),
        history=add(pulse, total, z["previous"]),
        speed=add(pulse, z["early"], total - z["early"]),
        reports=add(pulse, z["nhit"]),
        count_only=add(z["nhit"]),
        delayed=add(pulse, z["oldhits"]),
        adjusted=add(pulse, z["nhit"], total),
        attackers=add(pulse, counts),
        multi=add(pulse, multi),
        repeat=add(pulse, repeated),
        both=add(pulse, repeated, multi),
        combo=add(pulse, total, repeated, multi),
        live=add(pulse, pulse * surviving),
        frozen=add(pulse, pulse * frozen),
    )


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, banks, sub, geo = designs(base, b)
    hist = history(base, geo)
    geo.update(hist)
    sub.update({k: v[b["ix"]] for k, v in hist.items()})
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
    marks = []
    for name, cond in dict(
        any=sub["nhit"] > 0, repeat=sub["nhit"] >= 2, multi=sub["edges"].sum(2) >= 2, heavy=sub["total"] >= 0.5
    ).items():
        mask = cond & sub["active"] & used[:, None]
        marks.append(
            dict(
                panel="frequency",
                scope=name,
                n=mask.sum(),
                clocks=mask.any(1).sum(),
                rounds=len(np.unique(base["r"][idx][mask.any(1)])),
            )
        )
    print(marks, flush=True)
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
            for ref in ("fresh", "whole", "repeat", "magnitude", "reports"):
                for key in loss:
                    if key != ref and (
                        ref == "whole"
                        or (ref == "fresh" and key in ("whole", "loss", "weighted", "reports", "count_only"))
                        or (ref == "repeat" and key == "both")
                        or (ref == "reports" and key in ("count_only", "adjusted", "delayed"))
                        or (ref == "magnitude" and key in ("history", "combo", "speed"))
                    ):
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
    pd.DataFrame(rows + marks).to_csv(m.OUT / "crocoitepathhp.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
