"""Crocoite arc. Can physical alignment price post-kill rounds?

Use the clean pricing restriction and fixed survivor hit counts from
Crocoite path. For each living slot sum the best incoming alignment,
contrasting shooter-side targets and opposing targets. Eye and two
trunk points follow Crocoite path. Hold gates on current Roselite
smoke-adjusted lines and pose flash. Recompute lines among modeled
survivors in each state. Earlier and Wrong change alignment only,
using previous poses or current teammate gaze. Earlier falls back to
current aim where no preceding pose exists. Frozen keeps all alignment
features through predicted casualties. This is an observer estimate
and cannot prove perception. No held outcomes enter pricing features.
"""

import numpy as np
import pandas as pd
from adamitenet16 import k
from crocoiteorderhp16 import ad, co, designs, development, e, g, m, mi, p, wu
from crocoitepathhp16 import history
from scoroditevalue16 import eye


def prepare(base, z):
    hist = history(base, z)
    x = z["x"]
    active = z["active"]
    shift = np.where(
        np.arange(10) < 5, mi.l.rotate(active & (np.arange(10) < 5)), mi.l.rotate(active & (np.arange(10) >= 5))
    )

    def separation(pose, swap=False):
        pos = eye(pose)
        ray = k.position(pose[:, None], 0)[1]
        if swap:
            ray = ray[np.arange(len(pose))[:, None], shift]
        delta = pos[:, None] - pos[:, :, None]
        ok = (delta * ray[:, :, None]).sum(3) > 0

        def distance(drop):
            d = delta.copy()
            d[:, :, :, 2] -= drop
            return np.linalg.norm(np.cross(d, ray[:, :, None]), axis=3)

        h = distance(0)
        v = np.minimum(distance(17 - 4 * pose[:, None, :, 11]), distance(31 - 8 * pose[:, None, :, 11]))
        return np.exp(-h / 9) * ok, np.exp(-v / 14) * ok

    head, body = separation(x)
    h0, b0 = separation(z["past"])
    h1, b1 = separation(x, True)
    old = (base["pose_lag"] > 0)[:, None, None]
    hist.update(
        head=head,
        body=body,
        alignment=np.maximum(head, body),
        before=np.where(old, np.maximum(h0, b0), np.maximum(head, body)),
        swap=np.maximum(h1, b1),
    )
    return hist


def augment(z, live, core):
    sign = core[:, 0, None] * (2 * (np.arange(10)[None, :] < 5) - 1)
    hits = (sign * z["active"] * z["nhit"]).sum(1)

    def add(*vals):
        return np.column_stack([core, hits] + [(sign * v).sum(1) for v in vals])

    def gate(mask):
        return mask[:, :, None] * mask[:, None, :] * z["line"][..., 0] * (z["x"][:, :, 14, None] <= 0)

    clear = gate(live)

    def incoming(v):
        return (clear * v).max(1)

    aim = z["alignment"]
    risk = incoming(aim)
    fire = np.exp(-z["shot1"] / 12)
    flags = z["nhit"] > 0
    actor = np.arange(10) == z["actor"][:, None]
    return dict(
        count=add(),
        physical=add(risk),
        earlier=add(incoming(z["before"])),
        wrong=add(incoming(z["swap"])),
        frozen=add((aim * gate(z["active"])).max(1)),
        angle=add((z["line"][..., 1] * clear).max(1)),
        outgoing=add((aim * clear).max(2)),
        total=add((aim * clear).sum(1)),
        head=add(incoming(z["head"])),
        body=add(incoming(z["body"])),
        dual=add(incoming(z["head"]), incoming(z["body"])),
        recovered=add(risk, risk * flags),
        actor=add(risk * actor),
        others=add(risk * ~actor),
        fire=add(incoming(aim * fire[:, :, None])),
        cross=add(risk, (aim * clear).sum(1) - risk),
    )


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, banks, sub, geo = designs(base, b)
    hist = prepare(base, geo)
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
        for name in ("fresh", "count", "physical"):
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
            delta = forecasts["physical"] - forecasts["count"]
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
                    forecasts["physical"][j],
                    y[j],
                    [(g.slot(u), sub["nhit"][j, u]) for u in np.flatnonzero(sub["active"][j] & (sub["nhit"][j] > 0))],
                )
        print(split, {k: round(v[1].mean(), 6) for k, v in loss.items()}, flush=True)
        for j, (label, ids) in enumerate([("rows", base["r"][idx][used]), ("balanced", r)]):
            for ref in ("fresh", "count", "physical"):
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
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitearcvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
