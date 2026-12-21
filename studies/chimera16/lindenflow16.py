"""Linden. Development spectator estimates for player equipment and close fights.

At a preplant pause use the following adjustments to Rowanblend Online.
Market multiplies the sum of Force and Utility by 4 p (1-p), adds to
incumbent T-win probability p, then clips to the existing resolution bounds.
Force operates when either side had under 10,000 total equipment value
two seconds after freeze end. Use .025 times the difference, T minus CT,
in current live primary guns weighted by remaining HP / 100. Pine inventory
classes 1 to 7 count as primary even if stowed. Utility applies only with
all ten alive. For each slot subtract current grenade inventory from the
count at two seconds. Take each side's minimum across all five slots and
multiply T minus CT by .035. Negative changes are possible on pickups.
The minimum is a proxy for how widespread a stock change has been, not
proof that utility was used. Freeze gear is an inventory value, not spend.
The same equipment may have been brought forward from an earlier round.

Light keeps only positive Force, and counts HE grenades in Utility.
Reserve keeps positive Force and positive Utility separately. From_freeze
counts grenades at freeze end, both_freeze also changes Force eligibility.
Map_center subtracts prior-round mean Utility on still-5v5 pauses at the
same second of that demo, with five zero pseudo-observations. Stale uses
inventory eight seconds earlier. Peer variants reassign current grenade
or primary inventory to a different living teammate. Total utility counts
sum smokes, flashes, HE grenades and both fire grenade types. Small panels
may have few independent activating cases.

Independently estimate who wins each T-CT matchup if it produces the
first unique opposing firearm death in the next five seconds. Fit ridge
on those pairs in each outer training fold. Coarse uses HP, cost and
geometry. Gun adds weapons, armor and coarse vulnerability interactions.
Full adds current weapon by range. Ago uses two-second-old range only in
these added interactions. Trade adds other teammates' current or projected
shot alignment on the same target, weighted by readiness, HP and primaries.
This is potential support, not an observed trade. Blend retains .75 of
North's conditional T-first chance, .25 Trade. Pair is diagnostic at the
realized pair. Opening5 integrates all 25 possibilities with North masses
held fixed. Point_* overlays on Market use integrated probabilities only.

Clock weights observations equally. Review balances series then rounds
then clocks in each scope. Positive gain favors the second model. Strict
excludes event, map and both teams. Four development panels overlap.
Over 1,500 inventory, mask and weight comparisons informed these choices.
Intervals resample series keeping forecasts fixed and omit selection and
retraining uncertainty. No causal inference or player awareness claim."""

import numpy as np
import pandas as pd
from birchflow16 import load
from costhurt16 import family
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, SPLITS, I, J
from larchearly16 import LINK
from order16 import weights
from pineearly16 import read_pine
from tarnearly16 import compare
from zephyrflow16 import calibrate


def prepare():
    d, h = development()[:2]
    r, x = read_pine()
    n = len(r)
    row = np.arange(n)
    f = d.iloc[r].reset_index(drop=True)
    with np.load(FILE) as z:
        np.testing.assert_array_equal(r, z["r"])
        carry = z["carry"]
        pos = z["pos"][:, 0]
        valid = z["valid"]
        flags = {s: (z[s + "_train"], z[s + "_test"]) for s in SPLITS}
    now = h[r, -1]
    live = now[:, :, 5] > 0
    np.testing.assert_array_equal(live[:, I] & live[:, J], valid)
    peer = rotate(live)
    freeze = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 1]
    stock = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1]
    gun, helm, armor = load("costhurt", r, "held", "helmet", "armor")
    np.testing.assert_array_equal(helm * live, x[:, :, 1])
    slot = family(gun)
    hp = now[:, :, 5] / 100 * live
    gear = now[:, :, 7] / 5000 * live
    start = freeze[:, :, 2] / 5000
    age = f.seconds.to_numpy()
    (raw,) = load("wakeroute", r, "dist")
    (focus,) = load("oakgrid", r, "focus")
    access = np.exp(-raw[row, focus, -1] / 850) * live
    valid2 = valid[:, :25]
    motion = now[:, :, :3] - h[r, -3, :, :3]
    count = live.reshape(n, 2, 5).sum(2)
    return dict(
        r=r,
        h=f,
        live=live,
        peer=peer,
        carry=carry,
        now=now,
        freeze=freeze,
        stock=stock,
        inv=x.astype("f"),
        gun=slot,
        helmet=helm * live,
        armor=armor * live / 100,
        hp=hp,
        gear=gear,
        start=start,
        time=age,
        access=access,
        valid=valid2,
        motion=motion,
        count=count,
        flags=flags,
        pos=pos,
        prior=h[r, -5],
    )


def adjust(z):
    n = len(z["r"])
    row = np.arange(n)[:, None]
    peer = z["peer"]
    live = z["live"]
    k = z["inv"]
    a = z["start"]
    b = z["gear"]
    hp = z["hp"]
    stock = z["stock"]
    count = z["count"]

    def side(v):
        return v.reshape(n, 2, 5).sum(2)

    def diff(v):
        return v[:, 0] - v[:, 1]

    def margin(v):
        return diff(side(v))

    def least(v):
        return diff(np.where(live, v, 10).reshape(n, 2, 5).min(2))

    start = z["freeze"][:, :, 7:12]
    now = stock[:, :, 1:6].astype(float)
    old = np.load(OUT / "inventory-local.npy", mmap_mode="r")[z["r"], 0, :, 1:6].astype(float)
    prior = start - old
    prior_arr = prior
    spent = start - now
    total = spent.sum(2)
    primary = k[:, :, 2:9].sum(2)
    active = k[:, :, 11:18].sum(2)
    rich = k[:, :, 2:5].sum(2)
    smg = k[:, :, 7]
    mask = count.min(1) == 5
    low = side(a).min(1) < 2
    select = mask * least(total)
    strength = margin(primary * hp)
    force = 0.025 * low * strength
    use = 0.035 * select
    out = dict(market=force + use, force=force, utility=use)
    for name, v in dict(
        guns=margin(primary),
        smg=margin(smg) * 3,
        rifle=margin(rich),
        helmet=margin(primary * z["helmet"]),
        equip=margin(b),
        start=margin(a * live),
        price=margin(a),
        loss=margin(a - b),
        active=margin(active * hp),
        peer=margin(primary[row, peer] * hp),
        armor=margin(primary * z["armor"]),
        mean=diff(side(primary) * side(hp) / count),
        healthy=margin(hp),
        bank=margin(z["freeze"][:, :, 3] / 5000),
        gear=margin(primary * b),
        minimum=4 * least(primary * hp),
        loaded=margin(primary * (0.5 + 0.5 * hp)),
    ).items():
        out["arms_" + name] = use + 0.025 * low * v
    for threshold in (1, 1.5, 1.75, 2.25, 2.5, 3, 4):
        out["level_" + str(threshold)] = use + 0.025 * (side(a).min(1) < threshold) * strength
    for name, v in dict(
        team=margin(total) / 5,
        carry=margin(now.sum(2)) / 5,
        budget=margin(start.sum(2)) / 5,
        stale=least(prior.sum(2)),
        fixed=least(start.sum(2)),
        current=-least(now.sum(2)),
        prior=least(old.sum(2) - now.sum(2)),
        peer=least(start.sum(2) - now.sum(2)[row, peer]),
        forward=least(total.clip(0)),
        incoming=least(total).clip(-8, 8) - least(total.clip(0)),
        above=least((total > 0).astype(float)),
        widespread=margin((total > 0).astype(float)) / 5,
        smoke=least(spent[:, :, 0]),
        flash=least(spent[:, :, 1]),
        fire=least(spent[:, :, 3:].sum(2)),
        frag=least(spent[:, :, 2]),
        utility=least(spent[:, :, :2].sum(2)),
        peak=diff(total.reshape(n, 2, 5).max(2)),
        negative=-least(-total),
    ).items():
        out["utility_" + name] = force + 0.035 * mask * v
    for name, m in dict(
        even=count[:, 0] == count[:, 1],
        many=count.min(1) >= 4,
        all=np.ones(n),
        other=~mask,
        armed=mask & ~low,
        opening=z["time"] == 10,
    ).items():
        out["when_" + name] = force + 0.035 * m * least(total)
    for name, v in dict(half=0.5, strong=1.5, double=2).items():
        out[name] = out["market"] * v
    freeze0 = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[z["r"], 0]
    ref = freeze0[:, :, 7:12].sum(2)
    d0 = least(ref - now.sum(2))
    transfer = least(total) - least(total.clip(0))
    early = mask & (z["time"] <= 20)
    out["from_freeze"] = force + 0.035 * mask * d0
    out["both_freeze"] = 0.025 * (side(freeze0[:, :, 2]).min(1) < 10000) * strength + 0.035 * mask * d0
    out["balanced"] = force + 0.035 * mask * least(total.clip(0)) + 0.0175 * mask * transfer
    out["instant"] = force + 0.035 * mask * least(total) * early
    out["developed"] = force + 0.035 * mask * least(total) * (~early)
    out["nerf"] = force * 0.8 + use
    out["stock_only"] = 0.035 * mask * d0
    out["acquire"] = 0.035 * mask * transfer
    out["deplete"] = 0.035 * mask * least(total.clip(0))
    out["simple"] = 0.025 * low * margin(primary) + use
    out["reverse"] = force - use
    out["other"] = use - force
    opening = side(a)
    for threshold in (1.75, 2, 2.25, 2.5, 2.75):
        soft = np.clip(0.5 + (threshold - opening.min(1)) / 1.0, 0, 1)
        out["smooth_" + str(threshold)] = 0.025 * soft * strength + use
    # Estimate routine inventory decreases using previous rounds
    # only, matching the same demo and clock phase. No other labels.
    hist = np.zeros((n, 3))
    frame = z["h"]
    panels = np.c_[force, use, force + use]
    for _, ix in frame.groupby(["series", "demo", "seconds"]).indices.items():
        order = ix[np.argsort(frame["round"].to_numpy()[ix])]
        assert np.all(np.diff(frame["round"].to_numpy()[order]) > 0)
        ixv = panels[order]
        hist[order] = (np.cumsum(ixv, axis=0) - ixv) / (np.arange(len(order))[:, None] + 5)
    prior = hist[:, 1]
    for name, v in dict(
        center=use - mask * prior,
        wash=use - 0.5 * mask * prior,
        entire=use - hist[:, 2],
        quiet=use - (mask & ~low) * prior,
        fewer=use * 0.5,
        positive=use.clip(0),
        negative=use.clip(max=0),
        safe=use.clip(-0.035, 0.035),
        flat=use + 0.01 * mask,
        shift=use + 0.01,
        deferred=use + 0.01 * (~mask),
        utility_avg=0.035 * mask * (select + least(prior_arr.sum(2))) / 2,
        asleep=use + (mask & low) * 0.03,
    ).items():
        out["map_" + name] = force + v
    for name, v in dict(
        smaller=force * 0.5,
        positive=force.clip(0),
        negative=force.clip(max=0),
        smooth=force.clip(-0.075, 0.075),
        t=force + 0.5 * (-force).clip(0),
        positive_plus=force + 0.5 * force.clip(0),
        adjust=force + 0.025 * low,
        mix=force + 0.025 * low + 0.01 * (~low),
        light=force + 0.01 * low,
        alternate=force - (low * hist[:, 0]),
    ).items():
        out["money_" + name] = use + v
    out["reserve"] = force.clip(0) + use.clip(0)
    out["light"] = force.clip(0) + out["utility_frag"] - force
    out["blend"] = 0.5 * (out["reserve"] + out["market"])
    out["utility_frag_peer"] = force + 0.035 * mask * least(start[:, :, 2] - now[:, :, 2][row, peer])
    out["utility_frag_team"] = force + 0.035 * mask * margin(spent[:, :, 2]) / 5
    he = mask * least(spent[:, :, 2])
    he_used = mask * least(spent[:, :, 2].clip(0))
    out["light_only"] = force.clip(0)
    out["frag_only"] = he * 0.035
    out["light_swap"] = force.clip(0) + out["utility_frag_peer"] - force
    out["light_avg"] = force.clip(0) + out["utility_frag_team"] - force
    out["light_old"] = force.clip(0) + 0.035 * mask * least(prior_arr[:, :, 2])
    out["light_use"] = force.clip(0) + 0.035 * he_used
    out["light_pick"] = force.clip(0) + 0.035 * (he - he_used)
    out["light_peer"] = 0.025 * low * margin(primary[row, peer] * hp).clip(0) + 0.035 * he
    np.savez(OUT / "lindenflow-inventory-local.npz", r=z["r"], force=force, utility=use, he=he, held=primary, low=low)
    return out, dict(
        he=he != 0,
        he_pick=he != he_used,
        he_use=he_used != 0,
        low=low,
        buys=~low,
        full=mask,
        apart=~mask,
        all_gave=mask & (least(total.clip(0)) != 0),
        gained=mask & (transfer != 0),
        high=mask & (select > 0),
        cold=mask & (select < 0),
        armed=low & (strength != 0),
        t_fav=low & (strength > 0),
        ct_fav=low & (strength < 0),
        opening=z["time"] == 10,
        later=z["time"] > 10,
        late=z["time"] >= 60,
        transition=(strength != 0) & (opening.min(1) >= 1.5) & (opening.min(1) < 2.5),
    )


def trial(z, s, rows):
    ix = np.flatnonzero(z["flags"][s][1].any(0))
    r = z["r"][ix]
    h = z["h"].iloc[ix].reset_index(drop=True)
    y = h.win.to_numpy()
    out = {k: v[ix] for k, v in z["economy"].items()}
    masks = {k: v[ix] for k, v in z["masks"].items()}
    cost, law, mask = orient(z, s, ix)
    tests = [
        ("base", "gun"),
        ("gun", "full"),
        ("ago", "full"),
        ("peer", "full"),
        ("full", "trade"),
        ("north", "trade"),
        ("north", "cheap"),
        ("north", "arm"),
        ("north", "blend"),
        ("arm", "blend"),
        ("cheap", "blend"),
    ]
    compare(rows, s, "clock", "pair", h, cost, tests, mask)
    event = (z["pos"][ix] < 25).astype(float)
    before = {k: dict(t_first=(q - event) ** 2) for k, q in law.items()}
    compare(rows, s, "clock", "opening5", h, before, tests, r >= 0)
    for k in ("base", "gun", "peer", "ago", "north", "trade"):
        out["point_" + k] = out["market"] + 0.25 * (law["full"] - law[k])
    out["point_both"] = out["market"] + 0.25 * (law["trade"] - law["base"])
    for policy in ("clock", "review"):
        (p,) = load(f"rowanblend-{s}-{policy}", r, "online")
        (prior,) = load(f"yarnflow-{s}-{policy}", r, "relay_none")
        mass = prior @ LINK
        w = weights(h) if policy == "review" else np.full(len(r), 1 / len(r))
        u = 4 * p * (1 - p)
        scores = {k: (p + u * v).clip(mass[:, 3], 1 - mass[:, 2]) for k, v in out.items()}
        scores["online"] = p
        np.savez(OUT / f"lindenflow-{s}-{policy}-local.npz", r=r, **scores)
        br = {k: dict(win=(v - y) ** 2) for k, v in scores.items()}
        primary = (
            "utility_frag",
            "money_positive",
            "map_center",
            "money_mix",
            "reserve",
            "light",
            "map_positive",
            "market",
            "force",
            "utility",
            "from_freeze",
            "both_freeze",
            "deplete",
            "acquire",
            "balanced",
            "simple",
            "half",
            "strong",
            "stock_only",
        )
        tests = [("online", k) for k in primary] + [(k, "market") for k in scores if k not in ("market", "online")]
        tests.extend((k, "light") for k in scores if k.startswith("light_"))
        tests.extend([("online", "frag_only"), ("online", "light_only")])
        stats = {k: calibrate(y, v, w) for k, v in scores.items()}
        begin = len(rows)
        compare(rows, s, policy, "all", h, br, tests, r >= 0)
        for line in rows[begin:]:
            line.update({"ref_" + k: v for k, v in stats[line["ref"]].items()})
            line.update(stats[line["model"]])
        masks["no_mirage"] = h["map"].to_numpy() != "mirage"
        masks["omit_major"] = ~h["map"].isin(["mirage", "dust2"]).to_numpy()
        for name, sel in masks.items():
            if h.series[sel].nunique() < 2:
                continue
            compare(
                rows,
                s,
                policy,
                name,
                h,
                br,
                [
                    ("online", "market"),
                    ("online", "force"),
                    ("online", "utility"),
                    ("online", "utility_frag"),
                    ("online", "reserve"),
                    ("online", "light"),
                ],
                sel,
            )
        if s == "strict":
            for name in sorted(h["map"].unique()):
                keep = h["map"].to_numpy() == name
                if h.series[keep].nunique() > 1:
                    compare(
                        rows,
                        s,
                        policy,
                        name,
                        h,
                        br,
                        [("online", "market"), ("online", "light"), ("online", "reserve")],
                        keep,
                    )
                else:
                    sub = h.iloc[keep]
                    sw = weights(sub) if policy == "review" else np.full(len(sub), 1 / len(sub))
                    ref = sw @ br["online"]["win"][keep]
                    for k in ("market", "light", "reserve"):
                        mod = sw @ br[k]["win"][keep]
                        rows.append(
                            dict(
                                split=s,
                                policy=policy,
                                scope=name,
                                task="win",
                                model=k,
                                ref="online",
                                n=len(sub),
                                series_n=1,
                                base=ref,
                                score=mod,
                                gain=ref - mod,
                            )
                        )


def matchups(z):
    r = z["r"]
    n = len(r)
    row = np.arange(n)[:, None]
    t = np.repeat(np.arange(5), 5)
    c = 5 + np.tile(np.arange(5), 5)
    edge = t * 5 + c - 5
    reverse = c * 5 + t
    np.testing.assert_array_equal(I[reverse], c)
    np.testing.assert_array_equal(J[reverse], t)
    with np.load(FILE) as f:
        base = f["base"]
        cue = f["cue"]
        probe = f["front"]

    def pair(*terms):
        return np.stack(terms, 2).astype(np.float32)

    dist = base[:, edge, 0]
    old = np.exp(-np.linalg.norm(z["prior"][:, t, :3] - z["prior"][:, c, :3], axis=2) / 900)

    def basic(idx):
        s = base[:, idx]
        x = cue[:, idx]
        p = probe[:, idx]
        return pair(
            *(s[:, :, k] for k in (2, 5, 7, 9, 11, 13, 16, 18, 20, 22, 24)),
            x[:, :, 0],
            x[:, :, 4],
            p[:, :, 0],
            p[:, :, 1],
        )

    context = basic(edge) - basic(reverse)
    peer = z["peer"]

    def own(a, b):
        gun = z["gun"][row, a]
        hp = z["hp"][row, b]
        helmet = z["helmet"][row, b]
        body = z["armor"][row, b]
        inv = z["inv"][row, a]
        return pair(
            *[gun == k for k in range(1, 9)],
            z["helmet"][row, a],
            z["armor"][row, a],
            inv[:, :, 2],
            inv[:, :, 3],
            inv[:, :, 4],
            inv[:, :, 5],
            inv[:, :, 6],
            inv[:, :, 7],
            inv[:, :, 8],
            inv[:, :, 9],
            (gun == 1) * (hp > 0.55),
            np.isin(gun, [3, 4]) * (body > 0),
            np.isin(gun, [4, 7]) * helmet,
            (gun == 7) * (body == 0),
            (gun == 7) * (hp < 0.35),
            (gun == 3) * (hp < 0.35),
            (gun == 4) * (hp < 0.35),
        )

    primary = own(t, c) - own(c, t)
    wrong = own(peer[:, t], peer[:, c]) - own(peer[:, c], peer[:, t])

    def coverage(idx):
        s = base[:, :, 2] * base[:, :, 16] * np.maximum(base[:, :, 9], probe[:, :, 0])
        pos = idx % 5
        side = idx // 25
        q = np.arange(5)
        other = 25 * side[:, None] + 5 * q + pos[:, None]
        choice = idx[:, None] != other
        a = s[:, other] * choice
        return pair(
            a.max(2), a.sum(2), np.sum(a * z["hp"][:, I[other]], 2), np.sum(a * z["inv"][:, I[other], 2:9].sum(3), 2)
        )

    back = coverage(edge) - coverage(reverse)
    aim = base[:, edge, 2] - base[:, reverse, 2]
    hp = z["hp"][:, t] - z["hp"][:, c]
    core = pair(dist, hp * dist, aim * dist, (z["gear"][:, t] - z["gear"][:, c]) * dist)
    blocks = [
        core,
        context,
        primary,
        wrong,
        primary[:, :, :10] * dist[:, :, None],
        primary[:, :, :10] * old[:, :, None],
        wrong[:, :, :10] * dist[:, :, None],
        back,
    ]
    names = dict(
        base=[0, 1], gun=[0, 1, 2], trade=[0, 1, 2, 4, 7], full=[0, 1, 2, 4], ago=[0, 1, 2, 5], peer=[0, 1, 3, 6]
    )
    fields = np.split(np.arange(sum(b.shape[2] for b in blocks)), np.cumsum([b.shape[2] for b in blocks])[:-1])
    cols = {k: np.concatenate([fields[i] for i in use]) for k, use in names.items()}
    x = np.concatenate(blocks, axis=2)
    idx = z["pos"]
    g = np.flatnonzero(idx < 50)
    pair_id = np.where(idx[g] < 25, idx[g], idx[g] // 5 - 5 + 5 * (idx[g] % 5))
    assert z["valid"][g, pair_id].all()
    return dict(g=g, pair=pair_id, x=x, cols=cols)


def orient(z, s, ix):
    info = z["duel"]
    g, idx, x, cols = (info[k] for k in ("g", "pair", "x", "cols"))
    y = (z["pos"][g] < 25).astype(float)
    design = x[g, idx].astype(float)
    bank = {k: np.zeros(x.shape[:2]) for k in cols}
    for train, test in zip(*z["flags"][s], strict=True):
        assert not np.any(train & test)
        a = train[g]
        u = design[a]
        avg = u.mean(0)
        scale = u.std(0).clip(0.1)
        u = (u - avg) / scale
        gram = u.T @ u + 300 * np.eye(u.shape[1])
        rhs = u.T @ (y[a] - y[a].mean())
        coef = np.zeros((len(avg), len(cols)))
        for j, ids in enumerate(cols.values()):
            coef[ids, j] = np.linalg.solve(gram[np.ix_(ids, ids)], rhs[ids])
        active = y[a].mean() + (x[test] - avg) @ (coef / scale[:, None])
        for j, k in enumerate(cols):
            bank[k][test] = active[:, :, j].clip(0.001, 0.999)
    pos = z["pos"][ix]
    with np.load(OUT / f"northprior-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], z["r"][ix])
        mass = f["edge_blend"].sum(1)
    forward = mass[:, :25]
    reverse = mass[:, 25:].reshape(len(ix), 5, 5).swapaxes(1, 2).reshape(len(ix), 25)
    total = forward + reverse
    target = pos < 25
    which = np.where(pos < 25, pos, pos // 5 - 5 + 5 * (pos % 5))
    mark = pos < 50
    bank = {k: v[ix] for k, v in bank.items()}
    bank["north"] = np.where(total > 0, forward / total.clip(1.0e-9), 0.5)
    cost = {}
    law = {}
    bank["blend"] = 0.75 * bank["north"] + 0.25 * bank["trade"]
    bank["arm"] = 0.75 * bank["north"] + 0.25 * bank["full"]
    bank["cheap"] = 0.75 * bank["north"] + 0.25 * bank["base"]
    for k, v in bank.items():
        cost[k] = dict(direction=(v[np.arange(len(ix)), which] - target) ** 2)
        law[k] = (v * total).sum(1)
    np.savez(
        OUT / f"lindenflow-{s}-direction-local.npz",
        r=z["r"][ix],
        mass=total,
        north=bank["north"],
        trade=bank["trade"],
        blend=bank["blend"],
    )
    return cost, law, mark


if __name__ == "__main__":
    z = prepare()
    z["economy"], z["masks"] = adjust(z)
    z["duel"] = matchups(z)
    rows = []
    for s in SPLITS:
        trial(z, s, rows)
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "lindenflow.csv", index=False, float_format="%.10f")
    print(
        f[(f.scope == "all") & (f.ref == "online") & (f.model == "market")][
            ["split", "policy", "base", "score", "gain", "series_low", "series_high", "ref_ece10", "ece10"]
        ].to_string(index=False)
    )
