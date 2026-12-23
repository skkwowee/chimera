"""Carminite. Does site access matter more late in a crowded fight?

Development spectator analysis at Stolzite's 1,584 post-kill gun
misses. Require a living teammate and a projected opening from a
priority rival. Forecast shooter-side round victory. Fit price logits
on 6,936 broader post-kill misses before fold exclusions. Use Mimetite
Light to forecast four combinations of shooter and rival death within
64 ticks or round end. For each case remove those players, recalculate
the inputs, keep everyone else and the clock fixed, then average
predictions. No future test outcomes enter the forecasts. Neither
player perception nor causal effects can be inferred.

Base is Stolzite Full. Counts adds four differences between sides.
For every surviving player sum exp(-3D distance/1400) over living
friends including self and enemies separately, giving F and E.
Use sums of F, E times closest opponent proximity at Stolzite's
500-unit scale, and R=(F-E)/(F+E), plus the maximum of 1-R. Empty
sides give zero. Timed adds three quantities to Base. Select the
site maximizing summed T proximity using Pyromorphite navigation
distance and exp(-distance/700). Multiply elapsed seconds by each of
the proximity margin, the armor-weighted proximity margin, and the
proximity margin divided by total site proximity plus 0.1. Orient
all differences to the shooter's side. Full joins both groups. No
bomb location or future plant is used. Other controls retain Base.

Static joins Counts and the three margins without timing. Expanded
includes both timed and static terms. Reverse replaces the clock by
105 minus elapsed, clipped at zero. Shift cycles elapsed by 50
seconds modulo 105. Phase uses a step at 60 seconds. Other_site uses
the less pressured site. Flip reassigns CTs to the opposite site.
Air uses straight site distance. Old uses the preceding pose for the
new distance and site readings where available, holding the current
live mask fixed. Rotate permutes nearest-enemy proximity in the E
product and armor in the pressure product among living teammates.
Stolzite's baseline inputs remain fixed throughout.

Short/Long vary the count scale to 700/2500. Narrow/Wide vary the site
scale to 350/1400. Power replaces simple counts with a sum weighted
by 0.4 + armor/400 + HP/400 + 0.4 times equipment/4500 capped at 2.
With G and H weighted friend and foe sums and share=G/(G+H), use sums
of H, share, share times nearest foe proximity and log((G+0.05)/
(H+0.05)), plus maximum 1-share. Drop models omit individual fields.
All are refits. Controls on the survival integration reuse Stolzite.
Wrong removes alternative same-side players if available. Wrong_counts
and Wrong_timed change just the respective added fields. Frozen keeps
all seven new terms fixed on losses. Swap exchanges the predicted
casualty roles. Delay uses older survival cues. Chain skips exchange
forecasting. Direct scores current inputs without death adjustment.
Local prices use only the narrower sample. Outside uses the remainder.
First_train uses the first broad miss per round. Default ridge 20,
suffixes 5 or 80 change it.

Strict excludes both teams, tournament and map. Teams allows same map.
Maps excludes map only. First selects earliest eligible miss per round.
High requires both sides averaging at least 3000 of gear per survivor,
Low at least one below 2000. Late is elapsed time >=60 seconds.
Positive Brier gains favor the second design. Fixed predictions with
10,000 paired series bootstrap draws, unadjusted. Pilot screens informed
these choices. Alerts take the first crossing per round and highest
probability then. Median seconds to round end on correct alerts.
Examples selected after scoring.
"""

import numpy as np
import pandas as pd
import stolzitevalue16 as st
from stolzitevalue16 import ad, development, e, g, m, mi, p, py, va, wu


def forms(geo, live, wide=True):
    base = st.forms(geo, live, False)["full"]
    n = len(base)
    x = geo["x"]
    side = base[:, 0]
    first = np.arange(10)[None, :] < 5
    sign = side[:, None] * np.where(first, 1.0, -1.0)
    same = first == first.T
    t = geo["elapsed"][:, None]
    armor = x[:, :, 6] / 100

    def diff(z):
        return (sign * z * live).sum(1)

    def peak(z):
        q = (z * live).reshape(n, 2, 5).max(2)
        return (q[:, 0] - q[:, 1]) * side

    def counts(radius=1400, source="straight", rotate=False, power=False):
        dist = geo[source]
        near = st.proximity(dist, live)[1]
        w = np.exp(-dist / radius) * live[:, None, :]
        if rotate:
            near = np.take_along_axis(near, shuffle, axis=1)
        if power:
            strength = (0.4 + 0.25 * armor + 0.25 * x[:, :, 5] / 100 + 0.4 * x[:, :, 7] / 4500).clip(0, 2)
            w = w * strength[:, None, :]
        f = (w * same).sum(2)
        h = (w * ~same).sum(2)
        if power:
            q = f / (f + h).clip(0.1)
            return np.c_[diff(h), diff(q), diff(q * near), peak(1 - q), diff(np.log((f + 0.05) / (h + 0.05)))]
        q = (f - h) / (f + h).clip(0.1)
        return np.c_[diff(f), diff(h * near), diff(q), peak(1 - q)]

    def pressure(radius=700, source="route", other=False, flip=False, rotate=False):
        w = np.exp(-geo[source] / radius) * live[:, :, None]
        lead = w[:, :5].sum(1).argmax(1)
        if other:
            lead = 1 - lead
        if flip:
            w[:, 5:] = w[:, 5:, ::-1]
        u = w.transpose(0, 2, 1)[np.arange(n), lead]
        a = np.take_along_axis(armor, shuffle, axis=1) if rotate else armor
        ta = u[:, :5].sum(1)
        ct = u[:, 5:].sum(1)
        return np.c_[diff(u), diff(a * u), side * (ta - ct) / (ta + ct + 0.1)]

    score = counts()
    access = pressure()
    timed = access * t
    full = np.c_[base, score, timed]
    if not wide:
        return dict(full=full)
    shuffle = np.where(first, mi.l.rotate(live & first), mi.l.rotate(live & ~first))
    temp = dict(
        static=access,
        expanded=np.c_[access, timed],
        reverse=access * (105 - t).clip(0),
        shift=access * ((t + 50) % 105),
        phase=access * (t >= 60),
        other_site=pressure(other=True) * t,
        flip=pressure(flip=True) * t,
        air=pressure(source="air") * t,
        narrow=pressure(350) * t,
        wide=pressure(1400) * t,
    )
    spatial = dict(short=counts(700), long=counts(2500), power=counts(power=True))
    variants = dict(
        base=base,
        counts=np.c_[base, score],
        timed=np.c_[base, timed],
        full=full,
        old=np.c_[base, counts(source="prior"), pressure(source="old") * t],
        rotate=np.c_[base, counts(rotate=True), pressure(rotate=True) * t],
    )
    variants.update({k: np.c_[base, score, v] for k, v in temp.items()})
    variants.update({k: np.c_[base, v, timed] for k, v in spatial.items()})
    names = ("friends", "foe_near", "relative", "peak", "lead", "armor", "share")
    for j, name in enumerate(names):
        variants["drop_" + name] = np.delete(full, base.shape[1] + j, axis=1)
    return variants


def profiles(sub, a, v, wide=True):
    bank = {}
    for toggle in ((), (a,), (v,), (a, v)):
        live = sub["active"].copy()
        for player in toggle:
            live[np.arange(len(live)), player] = False
        for k, data in forms(sub, live, wide).items():
            bank.setdefault(k, []).append(data)
    return {k: np.stack(v, axis=1) for k, v in bank.items()}


def designs(base, b):
    geo = py.geography(base)
    geo["past"] = py.r.poses(base)[1]
    for key, name in (("straight", "x"), ("prior", "past")):
        x = geo[name][:, :, :3]
        geo[key] = np.linalg.norm(x[:, None] - x[:, :, None], axis=3)
    models = forms(geo, geo["active"])
    i = b["ix"]
    sub = {k: v[i] for k, v in geo.items()}
    banks = profiles(sub, b["actor"], b["priority"])
    for k, v in banks.items():
        np.testing.assert_allclose(models[k][i], v[:, 0])
    alt = va.alternatives(sub, b)["wrong"]
    full = banks["full"]
    wrong = profiles(sub, *alt, False)["full"]
    probes = {"wrong": wrong}
    for k, src, cols in (
        ("frozen", full[:, :1], slice(-7, None)),
        ("wrong_counts", wrong, slice(-7, -3)),
        ("wrong_timed", wrong, slice(-3, None)),
    ):
        z = full.copy()
        z[:, :, cols] = src[:, :, cols]
        probes[k] = z
    for z in probes.values():
        np.testing.assert_array_equal(full[:, 0], z[:, 0])
    sizes = np.c_[b["valid"].sum(1), (sub["active"] & ~b["valid"]).sum(1)]
    sub["level"] = (wu.sums(sub, sub["active"]) / sizes).min(1)
    return models, banks, probes, sub


def fit(base, b, arms, w, extra, terms, models, banks, probes, cv):
    # Reuse the identical folds, price refits and survival controls.
    # Map Stolzite's three comparison slots to our current ablations.
    names = {"base": "gear", "counts": "armor", "timed": "spacing"}

    def align(bank):
        return {names.get(k, k): v for k, v in bank.items()}

    pred, state, price = st.fit(base, b, arms, w, extra, terms, align(models), align(banks), probes, cv)
    mapping = {v: k for k, v in names.items()}

    def restore(name):
        for src, dst in mapping.items():
            if name.startswith(src):
                return dst + name[len(src) :]
        return name.removesuffix("_gear") + "_base" if name.endswith("_gear") else name

    scored = {restore(k): v for k, v in pred.items()}
    assert len(scored) == len(pred)
    return scored, state, price


def replay(b, sub, pred, state, price, lead, j, tag):
    row = b["frame"].iloc[j]
    active = sub["active"][j]
    weights = np.exp(-sub["route"][j] / 700) * active[:, None]
    pressure = weights.reshape(2, 5, 2).sum(1)
    pair = np.exp(-sub["straight"][j] / 1400) * active[None, :]
    indices = [b["actor"][j], b["priority"][j]]
    print(
        "replay",
        tag,
        row.series,
        row.demo,
        row["round"],
        b["t"][j],
        "elapsed",
        round(float(sub["elapsed"][j]), 2),
        "remaining",
        round(float(lead[j]), 2),
        "slots",
        *[g.slot(q) for q in indices],
        "T CT counts",
        np.round(pair[indices].reshape(2, 2, 5).sum(2), 3),
        "T CT sites",
        np.round(pressure, 3),
        "outcome",
        b["outcome"][j],
        "state",
        np.round(state[j], 4),
        "prices",
        np.round(price[j], 4),
        "base counts timed static direct full",
        np.round([pred[k][j] for k in ("base", "counts", "timed", "static", "full_direct", "full")], 4),
        flush=True,
    )


def report(rows, b, sub, split, pred, state, price):
    win = b["outcome"][:, 2]
    loss = {k: ((v - win) ** 2)[:, None] for k, v in pred.items()}
    ids = np.arange(len(win))
    first = e.first(b, ids)
    level = sub["level"]
    late = sub["elapsed"] >= 60
    scopes = dict(
        all=ids, first=first, high=ids[level >= 3000], low=ids[level < 2000], early=ids[~late], late=ids[late]
    )
    if split == "strict":
        assert abs(loss["base"].mean() - 0.147280) < 1.0e-6
        assert abs(loss["counts"].mean() - 0.146768) < 1.0e-6
        assert abs(loss["full"].mean() - 0.146294) < 1.0e-6
        scopes.update(
            t=ids[b["actor"] < 5],
            ct=ids[b["actor"] >= 5],
            repeat=np.setdiff1d(ids, first),
            first_high=first[level[first] >= 3000],
            first_late=first[late[first]],
        )
    for scope, idx in scopes.items():
        controls = (
            "base",
            "counts",
            "timed",
            "static",
            "shift",
            "other_site",
            "rotate",
            "full_direct",
            "chain",
            "wrong",
        )
        if scope in ("all", "first"):
            controls = [k for k in pred if k != "full"]
        pairs = [(k, "full") for k in controls] + [("base", "counts"), ("base", "timed"), ("static", "expanded")]
        if scope in ("all", "first"):
            pairs += [
                ("base_direct", "full_direct"),
                ("base5", "full5"),
                ("base80", "full80"),
                ("counts", "static"),
                ("counts", "expanded"),
                ("full", "expanded"),
                ("base_direct", "base"),
                ("timed_direct", "timed"),
                ("counts_direct", "counts"),
            ]
            pairs += [(k + "_base", k) for k in ("local", "outside", "first_train")]
        p.score(rows, b, split, scope, idx, pairs, loss, ["win"], "round")
    print(split, {k: round(float(v.mean()), 6) for k, v in loss.items()}, flush=True)
    if split != "strict":
        return
    lead = wu.remaining(b)
    for key in ("base", "counts", "timed", "full_direct", "full"):
        v = pred[key]
        g.summarize(rows, b["frame"], "calibration", split, "all", key, ["win"], v[:, None], win[:, None])
        for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.00001)):
            selected = (v >= lo) & (v < hi)
            if selected.any():
                rows.append(
                    dict(
                        panel="bin",
                        split=split,
                        scope="all",
                        design=key,
                        endpoint="win",
                        threshold=lo,
                        n=selected.sum(),
                        one=v[selected].mean(),
                        two=win[selected].mean(),
                    )
                )
        for tag, val, target in (("win", v, win), ("loss", 1 - v, 1 - win)):
            idx = e.first_crossing(b, val, 0.8)
            ok = target[idx] > 0
            if not len(idx):
                continue
            rows.append(
                dict(
                    panel="alert",
                    split=split,
                    scope="round",
                    design=key,
                    endpoint=tag,
                    threshold=0.8,
                    n=len(idx),
                    one=val[idx].mean(),
                    two=ok.mean(),
                    count=ok.sum(),
                    rounds=len(first),
                    median_s=np.median(lead[idx[ok]]) if ok.any() else np.nan,
                )
            )
            if key == "full":
                for label, mask in (("hit", ok), ("miss", ~ok)):
                    q = idx[mask]
                    if len(q):
                        delta = v - pred["base"]
                        j = q[np.argmax(delta[q] if tag == "win" else -delta[q])]
                        replay(b, sub, pred, state, price, lead, j, tag + " " + label)
    for key in ("base", "counts", "timed", "static", "shift", "other_site", "rotate", "wrong", "full_direct"):
        diff = np.abs(pred[key] - pred["full"])
        rows.append(
            dict(
                panel="change",
                split=split,
                scope="all",
                design=key,
                endpoint="win",
                n=len(ids),
                one=diff.mean(),
                two=diff.max(),
                count=(diff >= 0.05).sum(),
            )
        )
    for key in ("base", "counts", "timed"):
        j = np.argmax(np.abs(pred["full"] - pred[key]))
        replay(b, sub, pred, state, price, lead, j, key + " largest change")


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, banks, probes, sub = designs(base, b)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        results = fit(base, b, arms, w, extra, branch["full"], models, banks, probes, cv)
        report(rows, b, sub, split, *results)
    pd.DataFrame(rows).to_csv(m.OUT / "carminitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
