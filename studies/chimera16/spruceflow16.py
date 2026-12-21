"""Spruce. Development-only formation diagnostics.

At each preplant clock, compute the mean squared distance from each living
defender to all living defenders, including self. Use 3D distances in units
of 1,200 game units. Q is the smallest of these costs across defenders.
Spread adds .05 times Q minus .05, Positive floors this shift at zero.
Scale shifts by 4p(1-p) with Mapleblend Both T-win p. Clip within earlier
Yarnflow resolution bounds. Lag, Earlier and Stale use poses from 2, 4
and 6 seconds ago among current survivors. Peer uses a different living
teammate of the minimizing defender when possible. Flat uses 2D.

Contest multiplies Positive by .5 plus a third of an access-weighted mean
defender cost. Use exp(-distance/850) to Oak's focused site for each CT's
weight, with .1 added to the denominator. Oak prefers proximity to the
current carrier or stronger attacker access when the bomb is loose. Use
filtered Wakeroute distances. Wrong_ct rotates costs among living CTs.
Previous shifts only access to -2s, Delayed shifts both access and costs.
Opposite uses the other site. Equal_ct replaces access with living flags.

After observing map sensitivities, test Normalized with Q multiplied by
the square of clip(3750/L,.5,1.5), and Positive shift capped at .1 before
probability scaling. L is minimum summed distance to both sites through
a living player, a proxy for separation. Geometry replaces position with
a constant .05 shift if L <= 3750. Breakdown separates 2*residual*shift
into the group-mean term and the within-group remainder. Subtract the
mean squared shift (rms_cost) to recover total gain. This reporting
diagnostic does not use retrospective group statistics as predictors.

Secondary endpoints use frozen Shoal Team timing and Yarnflow forecasts.
First is a unique T gun opener within five seconds. A trade requires a
unique next gun kill of that attacker within two seconds and the same
five-second horizon. Escape merely means no such trade. Given_T_first
conditions only its score on the observed opener. Plant is any plant by
15 seconds. Compact, center, high and severe describe Q below .5, .5 to
1.5, above 1.5 and above 2. Maple personal three-second damage probabilities
supply the expected victim and joint support proxies. Direct sums CT
personal injury probabilities. Unsupported weights each by one minus
the strongest teammate proximity exp(-distance/600). The products are
features, not joint probabilities or evidence of player perception.
All forecasts are spectator estimates through the clock.

Positive gain reduces Brier. Clock weights pauses equally. Review balances
series, then rounds, then clocks within each scope. Development panels
overlap. Over 8,000 proxy and mask combinations were screened on these
panels. Pointwise series intervals hold forecasts fixed and ignore search
and refitting uncertainty."""

import numpy as np
import pandas as pd
from birchflow16 import load
from history16 import OUT, development
from islegrid16 import SPLITS
from larchearly16 import LINK
from lindenflow16 import prepare
from order16 import weights
from tarnearly16 import compare
from zephyrflow16 import calibrate


def data():
    z = prepare()
    r = z["r"]
    n = len(r)
    _, h = development()[:2]
    z["poses"] = h[r, -13:, :, :5]
    z["n"] = n
    with np.load(OUT / "maplegrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        z["sight"] = f["grid"][:, :, -1, 8].astype(bool)

    z["sites"] = load("wakeroute", r, "dist")[0]
    z["focus"] = load("oakgrid", r, "focus")[0]
    z["center"] = z["sites"][np.arange(n), z["focus"]]
    return z


def geometry(z, offset=-1, kind="xyz"):
    n = z["n"]
    live = z["live"]
    xyz = z["poses"][:, offset, :, :3]
    if kind == "xy":
        xyz = xyz[:, :, :2]
    d = np.sum((xyz[:, :, None, :] - xyz[:, None, :, :]) ** 2, axis=-1) / 1200**2
    ally = np.arange(10) // 5
    same = (ally[:, None] == ally) & live[:, :, None] & live[:, None, :]
    count = z["count"][:, ally]
    sq = (d * same).sum(2) / count
    row = np.arange(n)[:, None]
    team_sq = np.where(live, sq, 1e5).reshape(n, 2, 5)
    hub = team_sq.argmin(2) + np.array([0, 5])
    value = sq[row, hub]
    mean = sq.reshape(n, 2, 5).sum(2) / z["count"]
    peer = z["peer"][row, hub]
    away = sq[row, peer]

    def low(a):
        return np.where(live, a, 1e5).reshape(n, 2, 5).min(2)

    width = low((np.sqrt(d) * same).sum(2) / count)
    rad = low((d * same).max(2))
    return dict(pack=value, peer=away, team=mean, width=width, radius=rad, hub=hub, sq=sq, d=d)


def shifts(z):
    g = geometry(z)
    z["form"] = g
    t, ct = g["pack"].T
    spread = 0.05 * (ct - 1)
    z["back"] = geometry(z, -5)
    old = geometry(z, -9)["pack"][:, 1]
    prior = z["back"]["pack"][:, 1]
    stale = geometry(z, -13)["pack"][:, 1]
    xy = geometry(z, -1, "xy")["pack"][:, 1]
    full = z["count"].min(1) == 5
    even = z["count"][:, 0] == z["count"][:, 1]
    active = z["time"] <= 40
    contact = z["sight"].any(1)
    enough = z["count"][:, 1] >= 2
    out = dict(
        spread=spread,
        stale=0.05 * (stale - 1),
        earlier=0.05 * (old - 1),
        lag=0.05 * (prior - 1),
        change=0.05 * (ct - old),
        flat=0.05 * (xy - 1),
        weak=spread * 0.5,
        strong=spread * 1.5,
        limited=spread.clip(-0.05, 0.05),
        positive=spread.clip(0),
        negative=spread.clip(max=0),
        prior_only=0.05 * (ct > 1),
        anchor=0.05 * (ct - 1.2),
        peer=0.03 * (g["peer"][:, 1] - 1.5),
        mean=0.03 * (g["team"][:, 1] - 1.5),
        uncentered=0.05 * ct,
        width=0.08 * (g["width"][:, 1] - 0.8),
        radius=0.02 * (g["radius"][:, 1] - 2.5),
        wrong_side=0.05 * (t - 0.5),
        relative=0.04 * (ct - t - 0.5),
        allied=0.04 * (ct - t - 0.5) * even,
        active=spread * active,
        late=spread * ~active,
        all_live=spread * full,
        ready=spread * enough,
        short=spread * ~full,
        even=spread * even,
        quiet=spread * ~contact,
        opening=spread * (z["time"] == 10),
    )
    masks = dict(
        early=z["time"] <= 25,
        late=z["time"] >= 40,
        opening=z["time"] == 10,
        five=full,
        even=even,
        uneven=~even,
        isolated=ct > 1.5,
        compact=ct < 0.5,
        mid=(ct >= 0.5) & (ct <= 1.5),
        has_contact=contact,
        no_contact=~contact,
        nuke=z["h"]["map"].eq("nuke").to_numpy(),
        omit2=~z["h"]["map"].isin(["dust2", "inferno"]).to_numpy(),
        high_spread=ct > 2,
        atleast2=enough,
    )
    for name in z["h"]["map"].unique():
        select = z["h"]["map"].eq(name).to_numpy()
        masks["on_" + name] = select
        masks["omit_" + name] = ~select
    # Normalization chosen after discovering a large between-map split.
    # The sum of two routes through a player is a proxy for site separation.
    valid = z["live"]
    route = z["sites"][:, :, -1]
    path = np.where(valid, route.sum(1), 1e6).min(1)
    assert np.isfinite(path).all() and path.min() > 0
    scales = (3750 / path).clip(0.5, 1.5)
    area = z["access"][:, :5].sum(1)
    move = z["center"][:, -1, :5]
    nearest = np.where(valid[:, :5], move, 1e6).min(1)
    short = path <= 3750
    back = spread.clip(0)
    distance = np.clip(ct * scales**2 - 1, 0, 2)
    out.update(
        normalized=0.05 * distance,
        linear=0.05 * (ct * scales - 1).clip(0),
        traverse=0.05 * (scales**2 - 1),
        can_rotate=back * short,
        far_sites=back * ~short,
        transition=back * np.clip(1 + (3750 - path) / 1000, 0, 1.5),
        map_scale=0.05 * (ct - 1) * scales**2,
        pressure_map=0.05 * (ct - 1) * short,
        geometry=0.05 * short,
        early_split=back * (nearest > 850),
        arrived=back * (nearest <= 850),
        distant=back * np.exp(-area),
        entering=back * (area >= 0.5),
        uniform=0.025 * (~short),
        recentered=back * (nearest > 850) * scales**2,
    )
    masks.update(short_map=short, long_map=~short, distant=nearest > 850, entered=nearest <= 850)
    return out, masks


def support(z, s, ix, rows):
    r = z["r"][ix]
    h = z["h"].iloc[ix].reset_index(drop=True)
    n = len(ix)
    a = np.arange(n)
    v = z["live"][ix, 5:]
    q = z["form"]["sq"][ix, 5:]
    d = z["form"]["d"][ix, 5:, 5:]
    hub = z["form"]["hub"][ix, 1] - 5
    bad = z["form"]["pack"][ix, 1] - 1
    spread = bad.clip(0)
    slot = z["peer"][ix, 5:] - 5
    wrong = q[a[:, None], slot]
    links = load(f"maplelinks-{s}", r, "links")[0][..., :10].reshape(n, 10, 2, 2, 5)
    deal = links[:, 5:, 0].sum(2)
    take = links[:, 5:, 1].sum(2)
    actor = take.sum(2)
    conflict = (take * deal).sum(2)
    partner = (take * (deal.sum(1, keepdims=True) - deal)).sum(2)
    help_chance = partner.sum(1)
    near = (np.exp(-np.sqrt(d) * 2) * v[:, None, :] * (1 - np.eye(5))).max(2)
    unsupported = (actor * (1 - near)).sum(1)
    prey = (actor * q).sum(1)
    shift = (actor * wrong).sum(1)
    shift2 = (actor * near).sum(1)
    count = v.sum(1)
    incidence = actor.sum(1)
    risk = prey / (incidence + 0.1)
    ratio = prey / (incidence + 0.1) - shift / (incidence + 0.1)
    local = z["access"][ix, 5:]
    near_bomb = (q * local).sum(1) / (0.1 + local.sum(1))

    def weighted(slot_metric, access):
        return (slot_metric * access).sum(1) / (0.1 + access.sum(1))

    wrong_site = z["sites"][ix, 1 - z["focus"][ix], -1, 5:]
    reverse = weighted(q, np.exp(-wrong_site / 850) * v)
    rotate = weighted(wrong, local)
    equal = weighted(q, v)
    previous = weighted(q, np.exp(-z["center"][ix, -5, 5:] / 850) * v)
    owner = local.argmax(1)
    area = local.max(1)
    zq = weighted(q, local**2)
    radius = weighted(q, np.sqrt(local))
    lag_ct = z["back"]["pack"][ix, 1] - 1
    lag_q = z["back"]["sq"][ix, 5:]
    stale = weighted(lag_q, np.exp(-z["center"][ix, -5, 5:] / 850) * v)
    direct = 0.05 * spread * (0.5 + near_bomb / 3)
    cheap = z["count"][ix].min(1) < 5
    side = z["count"][ix, 1]
    activated = (bad > 0) & (side >= 2)
    flat = np.clip(direct, 0, 0.08)
    advantage = z["access"][ix, :5].sum(1) - local.sum(1)
    made = load(f"shoalscore-{s}", r, "mix_time_team")[0]
    code = made[:, 1:].reshape(n, 2, 2, 7)
    first = code[:, :, 0].sum((1, 2))
    traded = code[:, :, 0, 4].sum(1)
    labels, reply = load("islegrid", z["r"], "pos", "reply")
    one = labels[ix, 0] < 25
    trade = (reply[ix] == 2) & one
    y15 = load("passagegrid", z["r"], "y15")[0][ix]
    plant = (y15 == 1) | (y15 == 2)
    # Separate raw observed endpoints from forecast overlays.
    for policy in ("review", "clock"):
        flow = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK

        def losses(v, p=flow[:, 1]):
            def tweak(initial, t):
                return (initial + 4 * initial * (1 - initial) * t).clip(0, 1)

            return dict(
                plant=(tweak(p, 0.05 * v) - plant) ** 2,
                first=(tweak(first, 0.05 * v) - one) ** 2,
                escape=(tweak(first - traded, 0.05 * v) - (one & ~trade)) ** 2,
                trade=(tweak(traded, -0.05 * v) - trade) ** 2,
            )

        pool = dict(
            base=losses(0),
            dispersion=losses(bad),
            wide=losses(spread),
            contest=losses(direct / 0.05),
            fragile=losses(prey),
            unsupported=losses(unsupported),
            direct=losses(actor.sum(1)),
            against=losses(-spread),
        )
        compare(rows, s, policy, "before", h, pool, [("base", k) for k in pool if k != "base"], r >= 0)
        if policy == "review":
            rate = np.divide(traded, first, out=np.zeros_like(first), where=first > 1e-10)
            cond = {"base": dict(reply=(rate - trade) ** 2)}
            for name, x in dict(
                contest=direct / 0.05,
                area=bad,
                wide=spread,
                wrong=-spread,
                close=shift2,
                help=help_chance,
                lone=unsupported,
                attack=incidence,
            ).items():
                score = (rate - 4 * rate * (1 - rate) * 0.05 * x).clip(0, 1)
                cond[name] = dict(reply=(score - trade) ** 2)
            compare(rows, s, policy, "given_T_first", h, cond, [("base", k) for k in cond if k != "base"], one)
            if s == "strict":
                for name, sel in dict(
                    compact=bad < -0.5, center=(bad >= -0.5) & (bad <= 0.5), high=bad > 0.5, severe=bad > 1
                ).items():
                    for key, target, score, mask in [
                        ("plant", plant, flow[:, 1], sel),
                        ("first", one, first, sel),
                        ("trade", trade, rate, one & sel),
                        ("escape", one & ~trade, first - traded, sel),
                    ]:
                        w = weights(h.loc[mask])
                        rows.append(
                            dict(
                                split=s,
                                policy=policy,
                                task=key,
                                scope="observed_" + name,
                                n=mask.sum(),
                                rate=w @ target[mask],
                                mean=w @ score[mask],
                                model="raw",
                                ref="base",
                            )
                        )
    return dict(
        restrict=flat,
        full_roster=direct * (~cheap),
        loose=direct * cheap,
        equal_ct=0.05 * spread * (0.5 + equal / 3),
        wrong_ct=0.05 * spread * (0.5 + rotate / 3),
        opposite=0.05 * spread * (0.5 + reverse / 3),
        previous=0.05 * spread * (0.5 + previous / 3),
        delayed=0.05 * lag_ct.clip(0) * (0.5 + stale / 3),
        on_site=0.05 * spread * (0.5 + q[a, owner] / 3),
        localized=0.05 * spread * (0.5 + zq / 3),
        regional=0.05 * spread * (0.5 + radius / 3),
        site_only=0.05 * spread * near_bomb / 2,
        located=0.025 * (near_bomb - 1.5).clip(0),
        blend=0.03 * (near_bomb - 1.5).clip(0) * activated,
        isolated_hub=0.05 * spread * (0.5 + area),
        alternative=0.05 * spread * (0.5 + (near_bomb - reverse) / 3),
        site_spread=0.05 * (near_bomb - 1.5).clip(0),
        lifted=0.05 * spread * (0.5 + np.maximum(near_bomb, reverse) / 3),
        tuned=0.05 * spread * (0.5 + np.minimum(near_bomb, reverse) / 3),
        reweight=direct * 0.75,
        scale=direct * 1.25,
        part=0.05 * spread * near_bomb / 3,
        opportunity=0.05 * spread * (0.5 + actor.sum(1)),
        isolated=0.05 * spread * (0.5 + unsupported),
        danger=0.025 * prey,
        wrong=0.025 * shift,
        pressure=0.05 * spread * (0.5 + risk / 3),
        separated=0.025 * ratio,
        close=0.025 * shift2,
        fight=0.05 * spread * (0.5 + first),
        objective=0.05 * spread * (1 + 0.5 * np.tanh(advantage)),
        contest=0.05 * spread * (0.5 + near_bomb / 3),
        flank=0.05 * spread * (0.5 + np.tanh(actor.sum(1) - 2 * help_chance)),
        shared=0.05 * spread * (0.5 + help_chance),
        support=0.05 * spread * (1 - help_chance.clip(0, 1)),
        hub=0.05 * spread * (0.5 + 2 * actor[a, hub]),
        duel=0.05 * spread * (0.5 + conflict.sum(1)),
        crowd=0.05 * spread * (count == 5),
        trade=0.05 * spread * (1 - traded),
    )


def win(z, s, ix, adjust, masks, rows, price):
    r = z["r"][ix]
    h = z["h"].iloc[ix].reset_index(drop=True)
    y = h.win.to_numpy()
    for policy in ("clock", "review"):
        (p,) = load(f"mapleblend-{s}-{policy}", r, "both")
        mass = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK
        deltas = {k: q[ix] for k, q in adjust.items()}
        deltas.update(price)
        preds = {k: (p + 4 * p * (1 - p) * v).clip(mass[:, 3], 1 - mass[:, 2]) for k, v in deltas.items()}
        tests = [("both", k) for k in preds]
        tests.extend([(k, "spread") for k in ("stale", "lag", "peer", "mean", "earlier", "wrong_side", "flat")])
        tests.extend(
            [(k, "contest") for k in ("positive", "spread", "equal_ct", "wrong_ct", "opposite", "delayed", "previous")]
        )
        preds["both"] = p
        np.savez(OUT / f"spruceflow-{s}-{policy}-local.npz", r=r, **preds)
        bank = {k: dict(win=(v - y) ** 2) for k, v in preds.items()}
        w = weights(h) if policy == "review" else np.full(len(y), 1 / len(y))
        stats = {k: calibrate(y, v, w) for k, v in preds.items()}
        first = len(rows)
        compare(rows, s, policy, "all", h, bank, tests, r >= 0)
        for row in rows[first:]:
            row.update(stats[row["model"]])
            row.update({"ref_" + k: v for k, v in stats[row["ref"]].items()})
        # Identity on held errors for diagnostics only. None of these
        # retrospective group means is used to form any forecast.
        for keys in [["map"], ["map", "seconds"], ["map", "seconds", "t", "ct"]]:
            labels = h.assign(t=z["count"][ix, 0], ct=z["count"][ix, 1]).groupby(keys).ngroup().to_numpy()
            for k in ("positive", "contest", "normalized"):
                delta = preds[k] - p
                center = np.bincount(labels, w * delta) / np.bincount(labels, w)
                cross_map = 2 * w @ ((y - p) * center[labels])
                cross_res = 2 * w @ ((y - p) * (delta - center[labels]))
                penalty = w @ (delta**2)
                total = w @ ((y - p) ** 2 - (y - preds[k]) ** 2)
                np.testing.assert_allclose(total, cross_map + cross_res - penalty, atol=1e-9)
                rows.append(
                    dict(
                        split=s,
                        policy=policy,
                        scope="within_" + "_".join(keys),
                        task="breakdown",
                        n=len(h),
                        model=k,
                        ref="both",
                        gain=total,
                        cross_group=cross_map,
                        cross_inside=cross_res,
                        rms_cost=penalty,
                    )
                )
        if s == "strict":
            for name, sel in masks.items():
                sub = sel[ix]
                if h.series[sub].nunique() < 2:
                    continue
                start = len(rows)
                compare(
                    rows,
                    s,
                    policy,
                    name,
                    h,
                    bank,
                    [
                        ("both", "spread"),
                        ("both", "positive"),
                        ("both", "contest"),
                        ("both", "normalized"),
                        ("both", "early_split"),
                        ("both", "geometry"),
                        ("both", "traverse"),
                    ],
                    sub,
                )
                for row in rows[start:]:
                    row["rounds"] = len(h.loc[sub, ["series", "demo", "round"]].drop_duplicates())
                    row["demos"] = len(h.loc[sub, ["series", "demo"]].drop_duplicates())


def analyze():
    z = data()
    rows = []
    adjust, masks = shifts(z)
    for s in SPLITS:
        ix = np.flatnonzero(z["flags"][s][1].any(0))
        price = support(z, s, ix, rows)
        win(z, s, ix, adjust, masks, rows, price)
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "spruceflow.csv", index=False, float_format="%.10f")
    print(
        f.query("scope=='all' and ref=='both' and model=='spread'")[
            ["split", "policy", "base", "score", "gain", "series_low", "series_high", "series_up", "ref_ece10", "ece10"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    analyze()
