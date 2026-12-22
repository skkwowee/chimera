"""Hiddenite: predict whether the FIRST hit is fatal after a teammate loss.

Spectator-only development replay. Prehnite's 0.5s quiet survivor clocks.
Primary diagnostic: given the player, the original killer, and WHICH of
them deals the first gun HP in their next encounter, predict a gun kill
by that actor on that exact tick. The match must be the survivor's first
unambiguous opposing firearm damage exchange in the next 96 ticks.
This ordered conditional test is not an early warning. To forecast on
all clocks, predict both ordered event masses separately and multiply
each by its estimated conversion, retaining no-contact and wrong contacts.

Empirical lethality uses distributions of uncapped first-tick damage
including simultaneous pellets, from Costhurt preplant snapshots. Pool
by weapon family and protection group, shrink toward pooled damage tails.
Use the observed active weapon at the initial death and armor at pause,
not any weapon actually used later. No element of the test series enters
this calculation. Each training example also excludes its own series.
All models receive assigned health, armor, ammo, flash, geometry and
anonymous bearing cues. Main control adds weapon and health separately.
Swap gives the opposite player's gun to the probability lookup, flat
drops weapon from the lookup. Strict excludes tournament, teams and map.
Bootstrap series with refits fixed. Positive gains lower Brier except
for calibration rows reporting observed minus predicted. First calls
are earliest per threshold and round, highest score wins simultaneous ties.
Clean means at least one second to both the listener shot and first HP.
Calls can overlap across thresholds. Cells adds weapon x HP and weapon x
protection terms. Cells_plus adds the empirical tail to cells. Narrow adds
five-HP bins to cells. Curve is the standalone empirical probability.
Direct models target ordered instant death in one fit, with weapon, gear,
motion, geometry, and sound. The same design predicts the two order
probabilities for the prospective product. Weapon and helmet are sampled
at the initial kill, so switches during the next 32 ticks are unobserved.
No player advice.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from costhurt16 import family
from dahliaview16 import load
from exactbridge16 import partners
from firstrike16 import I, J
from history16 import OUT
from prehniteview16 import data, features, hp
from rotateroute16 import bootstrap
from varisciteview16 import ridge


def inputs(t, y, f, z):
    base = features(t, y, f, z)["actual"]
    event, _ = load()
    idx = {(r, tick): j for j, (r, tick) in enumerate(zip(event["r"], event["tick"], strict=True))}
    e = np.array([idx[(r, k - 32)] for r, k in zip(t["r"], t["tick"], strict=True)])
    i = t["i"]
    k = z["killer"]
    assert np.array_equal(event["i"][e], k)
    rows = np.arange(len(k))
    weapon = family(event["weapon"][e, 1])
    helmet = event["helmet"][e, 1].astype(int)
    a = np.stack([i, k], axis=1)
    status = z["now"][rows[:, None], a]
    t["loadout"] = weapon[rows[:, None], a].astype(int)
    t["armor"] = (status[:, :, 6] > 0).astype(int) + 2 * helmet[rows[:, None], a]
    t["health"] = status[:, :, 5].astype(int)
    assert (t["health"] >= 1).all() and (t["health"] <= 100).all()
    feats = []
    for arm in range(2):
        gun = t["loadout"][:, arm]
        feats.append(
            np.c_[
                np.eye(9)[gun],
                hp(t["health"][:, arm]),
                np.eye(4)[t["armor"][:, arm]],
                status[:, arm, 8] <= 0,
                status[:, arm, 9],
                status[:, arm, 14] > 0,
            ]
        )
    table = np.c_[base, *feats].astype(float)
    ev = np.load(OUT / "popfire-local.npz")["events"]
    death = ev[(ev[:, 4] == 1) & (ev[:, 5] == 1)]
    killed = set(map(tuple, death[:, :4]))
    fatal = np.zeros(len(i), bool)
    for j in np.flatnonzero(y["link"]):
        s, v = (i[j], k[j]) if y["role"][j] == 1 else (k[j], i[j])
        fatal[j] = (t["r"][j], t["tick"][j] + y["lag"][j], s, v) in killed
    t["killer"] = k
    y["fatal"] = fatal
    print("counts", y["link"].sum(), fatal.sum(), "families", np.bincount(t["loadout"].flatten()), flush=True)
    return table, feats


def setup(d, t):
    r = t["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()
    ids, ix, b = np.unique(demo[r], return_index=True, return_inverse=True)
    groups = r[ix]
    maps = d["map"].to_numpy()[groups]
    series = d.series.to_numpy()[groups]
    folds = dict(
        strict=list(partners(d, groups, 0, "both", True)),
        teams=list(partners(d, groups, 0, "both", False)),
        maps=[(maps != m, maps == m) for m in np.unique(maps)],
    )
    for sets in folds.values():
        assert (sum(test.astype(int) for _, test in sets) == 1).all()
        assert all(not (tr & te).any() for tr, te in sets)
    with np.load(OUT / "costhurt-local.npz") as c:
        a, j = np.where((c["time"] <= 192) & (c["raw"] > 0))
        r0 = c["r"][a]
        # Deduplicate absolute impacts even if windows overlap.
        tick = d.seconds.to_numpy()[r0] * 64 + c["time"][a, j]
        key = np.c_[demo[r0], d["round"].to_numpy()[r0], tick, I[j], J[j]]
        _, unique = np.unique(key, axis=0, return_index=True)
        a = a[unique]
        j = j[unique]
        demo0 = demo[r0[unique]]
        gun = family(c["actual"][a, j]).astype(int)
        protection = (c["armor"][a, J[j]] > 0).astype(int) + 2 * c["helmet"][a, J[j]].astype(int)
        raw = c["raw"][a, j].astype(int).clip(1, 100)
    freq = np.zeros((len(ids), 9, 4, 101), int)
    keep = np.isin(demo0, ids)
    np.add.at(freq, (ids.searchsorted(demo0[keep]), gun[keep], protection[keep], raw[keep]), 1)
    total = freq[:, :, :, ::-1].cumsum(3)[:, :, :, ::-1]
    print("source", keep.sum(), "demos", len(ids), flush=True)
    return folds, b, total, series


def tails(total, series, tr):
    # For both training and test rows remove the complete focal series.
    # More shrinkage for low-support weapons and protection cells.
    same = series[:, None] == series[None, :]
    counts = (tr[None, :] & ~same).astype(float) @ total.reshape(len(tr), -1)
    c = counts.reshape(total.shape)
    pool = c.sum((1, 2), keepdims=True)
    pooled = pool / pool[:, :, :, :1].clip(min=1)
    bygun = c.sum(2, keepdims=True)
    bygear = c.sum(1, keepdims=True)
    main = (bygun + 50 * pooled) / (bygun[:, :, :, :1] + 50)
    full = (c + 24 * main) / (c[:, :, :, :1] + 24)
    flat = (bygear + 50 * pooled) / (bygear[:, :, :, :1] + 50)
    full[:, 0] = flat[:, 0]
    return full, flat[:, 0]


def forecast(d, t, y, z, base, feats):
    folds, b, total, series = setup(d, t)
    r = t["r"]
    n = len(r)
    rows = np.arange(n)
    link = y["link"]
    direction = (y["role"] != 1).astype(int)  # 0 listener initiates, 1 original killer initiates
    mass = np.eye(2)[direction] * link[:, None]
    base = np.c_[base, feats[0], feats[1]]
    direct = ridge(base, mass * y["fatal"][:, None], r >= 0, b, folds, 90, True)
    p = ridge(base, mass, r >= 0, b, folds, 90, True)
    labels = np.c_[y["fatal"], y["goal"], y["death"], y["trade"]].astype(float)
    attr = []
    distance = np.linalg.norm(z["now"][rows, t["i"], :3] - z["now"][rows, z["killer"], :3], axis=1)
    for a in range(2):
        s, v = (t["i"], z["killer"]) if a == 0 else (z["killer"], t["i"])
        attr.append(
            np.c_[
                np.ones(n),
                np.full(n, a),
                feats[a],
                feats[1 - a],
                z["geom"][rows, s, v],
                z["geom"][rows, v, s],
                distance.clip(0, 3300) / 1500,
                np.exp(-distance / 500),
                z["now"][rows, s, 7] / 5000,
                z["now"][rows, v, 7] / 5000,
            ]
        )
    x = np.stack(attr, axis=1)
    # Flexible discriminative comparator. Saturate all four HP threshold /
    # health terms and protection dummies against actual firearm family.
    # Same ridge penalty and twice scaling for nonlinear cross products.
    both = np.stack([np.c_[hp(t["health"][:, 1 - j]), np.eye(4)[t["armor"][:, 1 - j]]] for j in [0, 1]], 1)
    cells = 2 * (np.eye(9)[t["loadout"]][:, :, :, None] * both[:, :, None, :]).reshape(n, 2, -1)
    # Five-HP bins give the classifier a chance to learn lethal breakpoints.
    # These additive terms are estimated only on training encounters.
    knots = 3 * np.eye(20)[(t["health"][:, ::-1] - 1) // 5]
    out = {}
    health = t["health"][:, ::-1]
    armor = t["armor"][:, ::-1]
    gun = t["loadout"]
    ix = np.flatnonzero(link)
    for split, pairs in folds.items():
        success = p[split].clip(0, 1)
        success /= success.sum(1, keepdims=True).clip(min=1)
        scores = {
            key: np.zeros((n, 2, 4))
            for key in ("joint", "base", "flat", "swap", "curve", "cells", "cells_plus", "narrow")
        }
        for tr, te in pairs:
            c, flat = tails(total, series, tr)
            train = ix[tr[b[ix]]]
            test = np.flatnonzero(te[b])
            u = direction[train]
            # Score both potential orderings for every test opportunity.
            live = np.repeat(test, 2)
            role = np.tile([0, 1], len(test))

            def lookup(a, g, c=c, flat=flat):
                demo = b[a]
                h = health[a, g]
                arm = armor[a, g]
                return np.c_[c[demo, gun[a, g], arm, h], flat[demo, arm, h], c[demo, gun[a, 1 - g], arm, h]]

            old = lookup(train, u)
            now = lookup(live, role)
            scores["curve"][test, :, 0] = now[:, 0].reshape(-1, 2)
            for j, key in enumerate(["joint", "flat", "swap", "base", "cells", "cells_plus", "narrow"]):
                begin = x[train, u]
                end = x[live, role]
                if j < 3:
                    begin = np.c_[begin, 4 * old[:, j]]
                    end = np.c_[end, 4 * now[:, j]]
                elif key in ("cells", "cells_plus", "narrow"):
                    begin = np.c_[begin, cells[train, u]]
                    end = np.c_[end, cells[live, role]]
                    if key == "cells_plus":
                        begin = np.c_[begin, 4 * old[:, 0]]
                        end = np.c_[end, 4 * now[:, 0]]
                    if key == "narrow":
                        begin = np.c_[begin, knots[train, u]]
                        end = np.c_[end, knots[live, role]]
                reg = np.eye(begin.shape[1]) * 36
                reg[0, 0] = 0
                w = np.linalg.solve(begin.T @ begin + reg, begin.T @ labels[train])
                scores[key][test] = (end @ w).reshape(-1, 2, 4).clip(0, 1)
        scores["direct"] = np.zeros_like(scores["base"])
        scores["direct"][:, :, 0] = direct[split].clip(0, 1)
        out[split] = (success, scores)
    return labels, mass, out


def compare(d, t, y, labels, mass, out, rows):
    r = t["r"]
    role = mass.argmax(1)
    a = np.arange(len(r))
    link = y["link"]
    armed = t["loadout"][a, role] > 0
    h = t["health"][a, 1 - role]
    for split, (p, scores) in out.items():
        for scope, use in dict(
            conditional=link,
            listener=mass[:, 0] > 0,
            killer=mass[:, 1] > 0,
            armed=link & armed,
            full=link & (h == 100),
            fragile=link & (h <= 35),
            prospective=r >= 0,
        ).items():
            if split != "strict" and scope not in ("conditional", "prospective", "listener", "killer"):
                continue
            ci = bootstrap(d, r[use])
            for j, name in enumerate(["fatal", "surviving_trade", "dies", "trade"]):
                if j and scope not in ("conditional", "prospective"):
                    continue
                for choice in ["any", "dealt", "received"] if scope == "prospective" and j == 0 else ["any"]:
                    weight = np.ones(2) if choice == "any" else np.eye(2)[int(choice == "received")]
                    truth = (labels[:, j] * (mass * weight).sum(1))[use]
                    v = p if scope == "prospective" else mass
                    probs = {k: ((v * weight) * s[:, :, j]).sum(1)[use] for k, s in scores.items()}
                    if scope == "prospective" and j == 0:
                        probs["direct"] = (scores["direct"][:, :, 0] * weight).sum(1).clip(0, 1)
                    target = probs["joint"]
                    err = (target - truth) ** 2
                    for ref in ["base", "flat", "swap", "curve", "cells", "cells_plus", "narrow", "direct"]:
                        if ref == "direct" and (scope != "prospective" or j):
                            continue
                        if ref == "curve" and j:
                            continue
                        other = (probs[ref] - truth) ** 2
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                target=name,
                                choice=choice,
                                ref=ref,
                                n=use.sum(),
                                events=truth.sum(),
                                rate=truth.mean(),
                                pred=target.mean(),
                                base=other.mean(),
                                brier=err.mean(),
                                **ci(other - err),
                            )
                        )


def alerts(d, t, y, mass, out, rows):
    p, s = out["strict"]
    r = t["r"]
    for j, side in enumerate(["dealt", "received"]):
        truth = (mass[:, j] > 0) & y["fatal"]
        for key in ("joint", "base", "flat", "direct"):
            prob = p[:, j] * s[key][:, j, 0] if key != "direct" else s[key][:, j, 0]
            for cut in (0.03, 0.05, 0.10, 0.15):
                ix = first(r, t["tick"], prob, prob >= cut)
                if len(ix) < 10:
                    continue
                hit = ix[truth[ix]]
                rows.append(
                    dict(
                        split="calls",
                        scope=key,
                        target="fatal",
                        choice=side,
                        cut=cut,
                        n=len(ix),
                        rounds=len(np.unique(r)),
                        events=len(hit),
                        pred=prob[ix].mean(),
                        rate=len(hit) / len(ix),
                        one=(y["lag"][hit] >= 64).sum(),
                        clean=((y["lag"][hit] >= 64) & (y["fire"][hit] >= 64)).sum(),
                        median=np.median(y["lag"][hit]) / 64 if len(hit) else np.nan,
                        no_link=(~y["link"][ix]).sum(),
                        survive=y["goal"][hit].sum(),
                        wins=y["win"][hit].sum(),
                        **bootstrap(d, r[ix])(truth[ix] - prob[ix]),
                    )
                )
                if key == "joint":
                    for control in ("base", "direct"):
                        pred = p[:, j] * s[control][:, j, 0] if control == "base" else s[control][:, j, 0]
                        err = (prob[ix] - truth[ix]) ** 2
                        other = (pred[ix] - truth[ix]) ** 2
                        rows.append(
                            dict(
                                split="same_calls",
                                scope=key,
                                ref=control,
                                target="fatal",
                                choice=side,
                                cut=cut,
                                n=len(ix),
                                events=len(hit),
                                base=other.mean(),
                                brier=err.mean(),
                                **bootstrap(d, r[ix])(other - err),
                            )
                        )
                    if cut == 0.05:
                        lift = prob - p[:, j] * s["base"][:, j, 0]
                        for ids in (hit[(y["lag"][hit] >= 64) & (y["fire"][hit] >= 64)], hit, ix[~truth[ix]]):
                            if not len(ids):
                                continue
                            k = ids[lift[ids].argmax()]
                            g = d.iloc[r[k]]
                            print(
                                side,
                                g.pair,
                                g["map"],
                                g["round"],
                                t["tick"][k],
                                t["i"][k] + 1,
                                t["killer"][k] + 1,
                                "HP",
                                t["health"][k],
                                "weapon",
                                t["loadout"][k],
                                "armor",
                                t["armor"][k],
                                "prob",
                                round(prob[k], 4),
                                "base",
                                round(prob[k] - lift[k], 4),
                                "lag",
                                y["lag"][k],
                                "fire",
                                y["fire"][k],
                                "success",
                                truth[k],
                                "survived trade",
                                y["goal"][k],
                                "win",
                                y["win"][k],
                                flush=True,
                            )


def robustness(d, t, y, mass, out, rows):
    p, s = out["strict"]
    r = t["r"]
    role = mass.argmax(1)
    a = np.arange(len(r))
    use = y["link"]
    gun = t["loadout"][a, role]
    armor = t["armor"][a, 1 - role]
    h = t["health"][a, 1 - role]
    v = {key: val[a, role, 0] for key, val in s.items()}
    score = v["joint"]
    first_call = first(r, t["tick"], np.zeros(len(r)), use)
    chosen = np.isin(a, first_call)
    # Same shooter, target and exact damage tick can be repeated if kills
    # cluster. Retain first eligible assessment per actual impact.
    sel = np.flatnonzero(use)
    k = np.c_[r, t["tick"] + y["lag"], t["i"], t["killer"]]
    order = sel[np.argsort(t["tick"][sel], kind="stable")]
    _, once = np.unique(k[order], axis=0, return_index=True)
    pick = np.isin(a, order[once])
    for scope, m in dict(
        first=chosen,
        unique=pick,
        late=y["lag"] >= 64,
        non_awp=gun != 1,
        helmet=armor >= 2,
        full_helmet=(armor >= 2) & (h == 100),
        unknown=gun == 0,
        awp=gun == 1,
        ak=gun == 3,
        m4=gun == 4,
        pistol=gun == 7,
    ).items():
        ids = np.flatnonzero(m & use)
        if not len(ids):
            continue
        truth = y["fatal"][ids]
        b = (v["base"][ids] - truth) ** 2
        e = (score[ids] - truth) ** 2
        rows.append(
            dict(
                scope=scope,
                split="audit",
                target="fatal",
                ref="base",
                n=len(ids),
                pred=score[ids].mean(),
                rate=truth.mean(),
                events=truth.sum(),
                base=b.mean(),
                brier=e.mean(),
                **bootstrap(d, r[ids])(b - e),
            )
        )


def main():
    d, t, y, f, z = data()
    base, feats = inputs(t, y, f, z)
    labels, mass, out = forecast(d, t, y, z, base, feats)
    rows = []
    compare(d, t, y, labels, mass, out, rows)
    alerts(d, t, y, mass, out, rows)
    robustness(d, t, y, mass, out, rows)
    pd.DataFrame(rows).to_csv(OUT / "hiddeniteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
