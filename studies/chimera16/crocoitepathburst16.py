"""Recent hit volume versus separated volleys and return fire.
For each directed pair count starts in the previous 32 ticks. A new
volley needs a gap over 12 ticks since the last hit in that window.
This groups hurt records, not a burst inferred from ammunition.
Freeze hit history across future casualty states. Exclude pose HP
changes in price fitting and evaluation. No inference about perception.
"""

import numpy as np
import pandas as pd
from crocoiteorderhp16 import ad, co, designs, development, e, g, m, mi, p, wu
from crocoitepathhp16 import history


def sequences(base, z):
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T
    use = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1) & (kind == 0) & (hp > 0)
    keys = np.sort((100 * r[use].astype(np.int64) + 10 * dst[use] + src[use]) * 10**7 + t[use])
    at = (100 * base["r"][:, None, None].astype(np.int64) + np.arange(100).reshape(1, 10, 10)) * 10**7 + base["t"][
        :, None, None
    ]
    a, b = np.searchsorted(keys, at - 32), np.searchsorted(keys, at)
    count = b - a
    out = history(base, z)
    np.testing.assert_array_equal(count.sum(2), out["nhit"])
    gap = np.r_[999, np.diff(keys)]
    for size in (6, 12, 20):
        n = np.r_[0, np.cumsum(gap > size)]
        out["vol" + str(size)] = ((count > 0).astype(int) + n[b] - n[np.minimum(b, a + 1)]).sum(2)
    out["n16"] = (b - np.searchsorted(keys, at - 16)).sum(2)
    out["n48"] = (b - np.searchsorted(keys, at - 48)).sum(2)
    out["opposed"] = (count * (count.transpose(0, 2, 1) > 0)).sum(2)
    out["unanswered"] = out["nhit"] - out["opposed"]
    out["sent"] = count.sum(1)
    out["killed"] = (count * ~z["active"][:, None, :]).sum(2)
    return out


def augment(z, live, core):
    sign = core[:, 0, None] * (2 * (np.arange(10)[None, :] < 5) - 1)

    def add(*vals):
        return np.column_stack([core] + [(sign * z["active"] * v).sum(1) for v in vals])

    count = z["nhit"]
    return dict(
        count=add(count),
        short=add(z["n16"]),
        long=add(z["n48"]),
        delayed=add(z["oldhits"]),
        single=add(count > 0),
        cap=add(count.clip(0, 2)),
        volley=add(z["vol12"]),
        fast=add(z["vol6"]),
        slow=add(z["vol20"]),
        fired=add(count, z["sent"]),
        exchange=add(count, z["opposed"]),
        one_way=add(z["unanswered"]),
        killed=add(count, z["killed"]),
        surviving=add(count - z["killed"]),
        combined=add(count, z["vol12"]),
    )


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, banks, sub, geo = designs(base, b)
    hist = sequences(base, geo)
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
            for ref in ("fresh", "count", "volley"):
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
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepathburst.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
