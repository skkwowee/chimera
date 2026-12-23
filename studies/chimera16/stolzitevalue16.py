"""Stolzite. Who has help nearby after a kill?

Development spectator study on Wulfenite's 1,584 eligible misses with
a living teammate and an opening from a priority rival. Target the side
of the shooter winning the round. Fit round prices on 6,936 broader
post-kill misses before fold exclusions. Fit Mimetite Light separately
on the narrower training clocks. For the next 64 ticks or round end,
forecast the four combinations of shooter and rival death. Remove the
corresponding players, hold the rest frozen and average round prices
by forecast mass. This is a predictive approximation. Nearby players
may be separated by walls. Demo fields establish neither awareness nor
help given nor the causal effect of any action.

Gear reproduces Wulfenite at ridge 20. Add the difference in surviving
armor totals divided by 100 for Armor. For each surviving slot define
a and b by exp(-d/500) for the closest surviving teammate and opponent,
zero if absent. Use Euclidean 3D distances between pose origins at most
8 ticks old, updating deaths through the clock. Full appends five
shooter-side minus enemy differences to Armor. Use sums of a, b, a*b
and a times equipment value divided by 4500, plus the maximum of b-a
on each side. The pilot included dead slots as zero in the maximum.
Live excludes dead slots from that maximum, still zero for empty sides.

Spacing omits armor from Full. Friend, Enemy, Both and Interaction
add just a, b, both sums or just the product to Armor. Support includes
the b and a*b sums. Drop terms individually too. Protected uses counts
of armored players instead of armor points. Prior_armor, Prior_spacing
and Prior_all use the preceding pose for the corresponding new inputs
with current roster, falling back to current poses without usable
history. Rotate reassigns teammate proximity among survivors on each
side, preserving the marginal sums. Rotate_value moves just the gear
weight, Rotate_pair breaks only the a*b pairing. Second uses second
nearest for each distance with zero if absent. Plane omits height.
Route uses directed shortest travel between nearest navigation nodes,
at least straight distance. Use straight distance for disconnected
nodes or mesh gap >=180 units. Short and Long use scales 250 and 1000.
All are refits. Direct fits win from the same current state alone.

Wrong removes other players in the same role where available. Match
prefers similar HP and equipment. Frozen holds all six new fields at
their current values after forecast deaths. Wrong_spacing and
Wrong_armor change only those new inputs at evaluation. Delay uses
Mimetite's delayed activity readings in the survival stage. Chain omits
first damage branches there. Swap reverses the two death probabilities.
Price training in Local uses the narrower set only, in Outside just
the remaining examples and in First_train the first broad miss per
round. The default penalty is 20. Suffix 5 or 80 changes that penalty.

Strict excludes both teams, tournament and map. Teams permits same
map. Maps excludes map alone. First uses earliest eligible forecast
per round. High requires both sides averaging at least 3000 of gear
per survivor, Low at least one below 2000. Peer requires another
living rival. Positive Brier differences favor the second method.
Whole-series intervals use 10,000 fixed-forecast bootstrap resamples
without multiplicity adjustment. Pilot tests informed feature choice.
Calibration and alerts give forecast and observed rates. Alerts take
first crossing per round then highest probability. Median seconds to
round end on correct calls. Examples selected after scoring.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import wulfenitecue16 as wu
from wulfenitecue16 import ad, development, e, g, m, mi, p, py, va


def distances(geo, base):
    def direct(x):
        return np.linalg.norm(x[:, :, None] - x[:, None, :], axis=3)

    pos = geo["x"][:, :, :3]
    straight = direct(pos)
    route = straight.copy()
    ok = np.zeros_like(straight, bool)
    for name, idx in base["frame"].groupby("map").indices.items():
        tree, adj = py.graph(Path.home() / ".awpy" / "navs" / f"de_{name}.json")
        error, node = tree.query(pos[idx])
        path = py.dijkstra(adj, directed=True)
        length = path[node[:, :, None], node[:, None, :]]
        trusted = (error[:, :, None] < 180) & (error[:, None, :] < 180) & np.isfinite(length)
        route[idx] = np.where(trusted, np.maximum(straight[idx], length), straight[idx])
        ok[idx] = trusted
        del path
    assert np.isfinite(route).all() and (route >= straight).all()
    geo.update(
        straight=straight, plane=direct(pos[:, :, :2]), walk=route, trusted_pair=ok, prior=direct(geo["past"][:, :, :3])
    )


def proximity(distance, live, scale=500, rank=1):
    same = np.arange(10)[:, None] // 5 == np.arange(10)[None, :] // 5
    w = np.exp(-distance / scale) * live[:, None, :]

    def take(c):
        z = w * c
        if rank == 1:
            return z.max(2)
        return np.partition(z, -rank, axis=2)[:, :, -rank]

    return take(same & ~np.eye(10, dtype=bool)), take(~same)


def forms(geo, live, wide=True):
    raw = wu.inputs(geo, live)["gear"]
    side = raw[:, 0]
    orient = side[:, None] * np.where(np.arange(10)[None, :] < 5, 1.0, -1.0)
    value = geo["x"][:, :, 7] / 4500
    armor = geo["x"][:, :, 6] / 100

    def diff(u):
        return (orient * u * live).sum(1)

    def peak(z, masked=False):
        q = np.where(live, z, -np.inf if masked else 0).reshape(len(z), 2, 5).max(2)
        q = np.where(np.isfinite(q), q, 0)
        return (q[:, 0] - q[:, 1]) * side

    def summary(a, b):
        return np.c_[diff(a), diff(b), peak(b - a), diff(a * b), diff(value * a)]

    a, b = proximity(geo["straight"], live)
    help0 = summary(a, b)
    core = np.c_[raw, diff(armor)]
    full = np.c_[core, help0]
    if not wide:
        return {"full": full}
    old_armor = diff(geo["past"][:, :, 6] / 100)
    previous = summary(*proximity(geo["prior"], live))
    variants = dict(
        gear=raw,
        armor=core,
        full=full,
        spacing=np.c_[raw, help0],
        protected=np.c_[raw, diff(armor > 0), help0],
        prior_armor=np.c_[raw, old_armor, help0],
        prior_spacing=np.c_[core, previous],
        prior_all=np.c_[raw, old_armor, previous],
    )
    alts = dict(friend=[0], enemy=[1], both=[0, 1], interaction=[3], support=[1, 3])
    names = ("friend", "enemy", "peak", "product", "value")
    for j, name in enumerate(names):
        alts["drop_" + name] = [i for i in range(5) if i != j]
    for k, cols in alts.items():
        variants[k] = np.c_[core, help0[:, cols]]
    first = np.arange(10)[None, :] < 5
    rotation = np.where(first, mi.l.rotate(live & first), mi.l.rotate(live & ~first))
    ar = np.take_along_axis(a, rotation, axis=1)
    vr = np.take_along_axis(value, rotation, axis=1)
    np.testing.assert_allclose(diff(ar), diff(a), atol=1.0e-6)
    extra = dict(live=help0.copy(), rotate=summary(ar, b), rotate_pair=help0.copy(), rotate_value=help0.copy())
    extra["live"][:, 2] = peak(b - a, True)
    extra["rotate_pair"][:, 3] = diff(ar * b)
    extra["rotate_value"][:, 4] = diff(a * vr)
    for k, v in extra.items():
        variants[k] = np.c_[core, v]
    for k, distance, scale, rank in (
        ("short", "straight", 250, 1),
        ("long", "straight", 1000, 1),
        ("plane", "plane", 500, 1),
        ("route", "walk", 500, 1),
        ("second", "straight", 500, 2),
    ):
        variants[k] = np.c_[core, summary(*proximity(geo[distance], live, scale, rank))]
    return variants


def profiles(sub, u, v, wide=True):
    bank = {}
    for toggle in ((), (u,), (v,), (u, v)):
        mask = sub["active"].copy()
        for actor in toggle:
            mask[np.arange(len(mask)), actor] = False
        for key, x in forms(sub, mask, wide).items():
            bank.setdefault(key, []).append(x)
    return {k: np.stack(v, 1) for k, v in bank.items()}


def designs(base, b):
    geo = py.geography(base)
    geo["past"] = py.r.poses(base)[1]
    distances(geo, base)
    models = forms(geo, geo["active"])
    i = b["ix"]
    sub = {k: v[i] for k, v in geo.items()}
    banks = profiles(sub, b["actor"], b["priority"])
    for k, v in banks.items():
        np.testing.assert_allclose(models[k][i], v[:, 0])
    alternates = va.alternatives(sub, b)
    full = banks["full"]
    wrong = profiles(sub, *alternates["wrong"], False)["full"]
    match = profiles(sub, *alternates["match"], False)["full"]
    probes = dict(wrong=wrong, match=match)
    for k, src, cols in (
        ("frozen", full[:, :1], slice(-6, None)),
        ("wrong_spacing", wrong, slice(-5, None)),
        ("wrong_armor", wrong, slice(-6, -5)),
    ):
        v = full.copy()
        v[:, :, cols] = src[:, :, cols]
        probes[k] = v
    for profile in probes.values():
        np.testing.assert_allclose(profile[:, 0], full[:, 0])
    count = np.c_[b["valid"].sum(1), (sub["active"] & ~b["valid"]).sum(1)]
    sub["mean"] = wu.sums(sub, sub["active"]) / count
    return models, banks, probes, sub


def fit(base, b, arms, w, extra, terms, models, banks, probes, cv):
    i = b["ix"]
    y = base["y"][:, 4]
    np.testing.assert_array_equal(y[i], b["outcome"][:, 2])
    local = np.zeros(len(y), bool)
    local[i] = True
    first = np.zeros(len(y), bool)
    first[e.first(base, np.arange(len(y)))] = True
    scores = {}
    forecast = np.full((len(i), 4), np.nan)
    branches = np.full_like(forecast, np.nan)
    for train, test in zip(*cv, strict=True):
        tr, te = train[i], test[i]
        if not te.any():
            continue
        assert not (train & test).any() and not np.isin(base["r"][train], b["r"][te]).any()
        law, _, _, _, observed, prob = py.forecast(b, w, arms, extra["light"], terms, tr, te)
        states = law["light"]
        forecast[te] = states

        def store(name, value, te=te):
            scores.setdefault(name, np.full(len(i), np.nan))[te] = value

        def relay(name, val, dist=states, store=store):
            store(name, (val * dist).sum(1))

        for key, z in models.items():
            estimator = wu.price(z, train, y, 20)
            val = estimator(banks[key][te])
            relay(key, val)
            if key in ("gear", "armor", "full", "spacing"):
                store(key + "_direct", val[:, 0])
            if key in ("gear", "full"):
                for strength in (5, 80):
                    alt = wu.price(z, train, y, strength)
                    relay(key + str(strength), alt(banks[key][te]))
            if key == "full":
                branches[te] = val
                for label, profile in probes.items():
                    relay(label, estimator(profile[te]))
                relay("chain", val, law["chain"])
                relay("swap", val, states[:, [0, 2, 1, 3]])
                lag = va.survival_control(b, extra["delayed"], terms, tr, te, prob, observed)
                relay("delay", val, lag)
        for name, mask in (("local", local), ("outside", ~local), ("first_train", first)):
            for tag, src in ((name, "full"), (name + "_gear", "gear")):
                estimator = wu.price(models[src], train & mask, y, 20)
                relay(tag, estimator(banks[src][te]))
    for v in [*scores.values(), forecast, branches]:
        assert ((v >= 0) & (v <= 1)).all()
    np.testing.assert_allclose(forecast.sum(1), 1)
    np.testing.assert_allclose(scores["full"], (forecast * branches).sum(1))
    return scores, forecast, branches


def replay(b, sub, pred, state, price, lead, j, tag):
    row = b["frame"].iloc[j]
    u, v = b["actor"][j], b["priority"][j]
    index = np.array([u, v])
    dist = sub["straight"][j, index]
    ally = np.arange(10)[None, :] // 5 == index[:, None] // 5
    valid = (np.arange(10)[None, :] != index[:, None]) & sub["active"][j]
    gaps = [np.where(valid & mask, dist, np.inf).min(1) for mask in (ally, ~ally)]
    print(
        "replay",
        tag,
        row.series,
        row.demo,
        row["round"],
        b["t"][j],
        "seconds left",
        round(float(lead[j]), 2),
        "slots",
        g.slot(u),
        g.slot(v),
        "armor",
        sub["x"][j, index, 6],
        "own other total armor",
        wu.sums(sub, sub["active"], 6)[j],
        "teammate opponent distances",
        np.rint(gaps),
        "outcome",
        b["outcome"][j],
        "state",
        np.round(state[j], 4),
        "prices",
        np.round(price[j], 4),
        "gear armor spacing direct full",
        np.round([pred[k][j] for k in ("gear", "armor", "spacing", "full_direct", "full")], 4),
        flush=True,
    )


def report(rows, b, sub, split, pred, state, price):
    win = b["outcome"][:, 2]
    loss = {name: ((v - win) ** 2)[:, None] for name, v in pred.items()}
    ids = np.arange(len(win))
    first = e.first(b, ids)
    level = sub["mean"].min(1)
    scopes = dict(all=ids, first=first, low=ids[level < 2000], high=ids[level >= 3000])
    if split == "strict":
        assert abs(loss["gear"].mean() - 0.149876) < 1.0e-6
        assert abs(loss["armor"].mean() - 0.148237) < 1.0e-6
        assert abs(loss["full"].mean() - 0.147280) < 1.0e-6
        scopes.update(
            peer=ids[b["other_available"]],
            t=ids[b["actor"] < 5],
            ct=ids[b["actor"] >= 5],
            repeat=np.setdiff1d(ids, first),
            first_high=first[level[first] >= 3000],
        )
        active = sub["active"]
        pair = active[:, :, None] & active[:, None, :] & ~np.eye(10, dtype=bool)
        rows.append(
            dict(
                panel="navigation",
                split=split,
                scope="all",
                design="route",
                endpoint="fallback",
                n=pair.sum(),
                count=(pair & ~sub["trusted_pair"]).sum(),
            )
        )
    for scope, idx in scopes.items():
        keys = ("gear", "armor", "spacing", "full_direct", "wrong", "frozen", "rotate", "route", "chain")
        if scope in ("all", "first"):
            keys = [k for k in pred if k != "full"]
        pairs = [(k, "full") for k in keys]
        pairs += [("gear", "armor"), ("gear", "spacing"), ("gear_direct", "full_direct"), ("gear_direct", "gear")]
        if scope in ("all", "first"):
            pairs += [(k + "_gear", k) for k in ("outside", "local", "first_train")]
            pairs += [
                ("gear5", "full5"),
                ("gear80", "full80"),
                ("armor_direct", "armor"),
                ("armor", "friend"),
                ("armor", "enemy"),
                ("armor", "interaction"),
                ("armor", "support"),
            ]
        p.score(rows, b, split, scope, idx, pairs, loss, ["win"], "round")
    print(split, {k: round(float(v.mean()), 6) for k, v in loss.items()}, flush=True)
    if split != "strict":
        return
    lead = wu.remaining(b)
    for key in ("gear", "armor", "spacing", "full_direct", "full"):
        v = pred[key]
        g.summarize(rows, b["frame"], "calibration", split, "all", key, ["win"], v[:, None], win[:, None])
        for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.00001)):
            mask = (v >= lo) & (v < hi)
            if mask.any():
                rows.append(
                    dict(
                        panel="bin",
                        split=split,
                        scope="all",
                        design=key,
                        endpoint="win",
                        threshold=lo,
                        n=mask.sum(),
                        one=v[mask].mean(),
                        two=win[mask].mean(),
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
                        effect = v - pred["armor"]
                        j = q[np.argmax(effect[q] if tag == "win" else -effect[q])]
                        replay(b, sub, pred, state, price, lead, j, tag + " " + label)
    for key in ("gear", "armor", "wrong", "full_direct", "rotate", "route", "chain"):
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
    for name in ("armor", "gear"):
        delta = pred["full"] - pred[name]
        replay(b, sub, pred, state, price, lead, np.argmax(np.abs(delta)), name + " largest change")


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
    pd.DataFrame(rows).to_csv(m.OUT / "stolzitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
