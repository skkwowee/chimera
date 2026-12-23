"""Test responses to recent injury, controlling for opportunity and volume.
The clocks end strictly before the miss. A later shot or outgoing hit can
be directed anywhere. No inference about intent. The rotation control
keeps injury counts in place, exchanging response times within teams.
For clean pricing require no intervening HP update. Average losses within
rounds. Frozen retains injured player signals across casualty states.
"""

import numpy as np
import pandas as pd
from crocoiteorderhp16 import ad, co, designs, development, e, g, m, mi, p, wu
from crocoitepathhp16 import history


def augment(z, live, core):
    sign = core[:, 0, None] * (2 * (np.arange(10)[None, :] < 5) - 1)
    count = z["nhit"]
    pulse = np.exp(-z["take1"] / 12)
    shot = z["shot1"] < z["take1"]
    hit = z["give1"] < z["take1"]
    shift = mi.l.rotate(z["active"] & (np.arange(10) < 5))
    shift = np.where(np.arange(10) < 5, shift, mi.l.rotate(z["active"] & (np.arange(10) >= 5)))
    peer = np.take_along_axis(z["shot1"], shift, axis=1) < z["take1"]
    old = z["shot32"] < z["take1"]
    visible = co.exposure(z, live)

    def add(*vals, mask=live):
        return np.column_stack([core] + [(sign * mask * v).sum(1) for v in vals])

    return dict(
        count=add(count),
        whole=add(pulse),
        ready=add(count, pulse),
        fired=add(count, pulse, count * shot),
        landed=add(count, pulse, count * hit),
        wrong=add(count, pulse, count * peer),
        early=add(count, pulse, count * old),
        shotonly=add(count, np.exp(-z["shot1"] / 12)),
        current=add(count, pulse, count * visible),
        contact=add(count, pulse, count * shot * visible),
        frozen=add(count, mask=z["active"]),
        lead=add(count, z["oldhits"]),
        delayed=add(z["oldhits"]),
        single=add(count > 0),
        cap=add(count.clip(0, 2)),
        equal=add(np.take_along_axis(count, shift, axis=1)),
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
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        basic = {k: models[k] for k in ("base", "full")}
        _, state, _ = co.fit(base, b, arms, w, extra, branch["full"], basic, {k: banks[k] for k in basic}, {}, cv)
        loss = {}
        forecasts = {}
        for key in ["fresh", "full", *extended]:
            out = np.full(len(idx), np.nan)
            for train, test in zip(*cv, strict=True):
                te = test[idx] & used
                if not te.any():
                    continue
                estimate = wu.price(models[key], train & keep, base["y"][:, 4], 20)
                out[te] = (estimate(banks[key][te]) * state[te]).sum(1)
            forecasts[key] = out
            err = (out[used] - y[used]) ** 2
            assert np.isfinite(err).all()
            loss[key] = (err[:, None], (np.bincount(inv, err) / np.bincount(inv))[:, None])
        for name in ("fresh", "count", "fired"):
            i = e.first_crossing(b, np.where(used, forecasts[name], -1), 0.8)
            good = i[y[i] > 0]
            rows.append(
                dict(
                    panel="alert",
                    split=split,
                    scope="first",
                    design=name,
                    n=len(i),
                    hits=len(good),
                    rounds=len(r),
                    forecast=forecasts[name][i].mean(),
                    observed=y[i].mean(),
                    median_s=np.median(wu.remaining(b)[good]),
                )
            )
        if split == "strict":
            delta = forecasts["count"] - forecasts["fresh"]
            for ok in (True, False):
                choices = np.flatnonzero(used & ((delta * (2 * y - 1) > 0) == ok))
                j = choices[np.argmax(abs(delta[choices]))]
                f = b["frame"].iloc[j]
                print(
                    f.demo,
                    f["round"],
                    b["t"][j],
                    g.slot(b["actor"][j]),
                    forecasts["fresh"][j],
                    forecasts["count"][j],
                    y[j],
                    [(g.slot(u), sub["nhit"][j, u]) for u in np.flatnonzero(sub["active"][j] & (sub["nhit"][j] > 0))],
                )
        print(split, {k: round(v[1].mean(), 6) for k, v in loss.items()}, flush=True)
        for j, (label, ids) in enumerate([("rows", base["r"][idx][used]), ("balanced", r)]):
            for ref in ("fresh", "count", "ready", "fired"):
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
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepathreply.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
