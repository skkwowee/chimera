"""Can the defenders cover both sites after the opening duel?

Development spectator experiment, motivated by HLTV's discussion of
anchors, rotators and disrupting the two-site split after a casualty
https://www.hltv.org/news/38480/how-to-watch-counter-strike

For the split score each defender may cover just one site. Enumerate all 32 assignments
(dead slots have zero weight) and give the defense the split minimizing
the stronger of two potential T pushes. The T alternatives are mutually
exclusive. Compare a defense able to count each player's entire mass at
both sites, defenders assigned to the wrong site, static and reversed
progress, the opposite site alone and raw proximity. The simpler overload
score picks the site with more T mass and subtracts CT mass there.
Each live slot contributes health/gear-weighted exp(-distance/1200).
Distance is the map route, with a straight fallback, minus one second
of approach at the mean rate since one second before the opener, capped
at 250 units in either direction. The site nearer the fighting CT just
before death breaks ties. There is no intended destination or C4 label.
The final simple ablation uses the same site rule and time weighting,
but uses current route lengths and a unit weight for each survivor.

Late scores multiply by exp(-seconds_left/30) before plant, zero after.
Multiply by +1 for T opening kills, -1 otherwise.
All variants are exploratory. The deadline and overload comparisons were
added after checking unweighted pressure. Masks up/down require a change
of >=5 percentage points by the chain overload model vs the chain control.
In the away subset the site with greater T mass differs from the opening
CT's nearest site, before any plant. Same is its preplant complement.

Use the same four training landmarks and folds as exactchain16. Compare
only still-intact +32 tick scenes. Fit a direct opener-win logistic and
a second logistic conditioned on net manpower change at five seconds.
The held value marginalizes the latter over the unchanged held
base_5_full transition probabilities, never realized outcomes. Positive
gain is reference minus candidate Brier. Series percentile intervals
condition on fitted models. The two core splits cover the same rounds.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from exactrole16 import design, read
from exactvalue16 import inputs
from fuserisk16 import sets
from gapdouble16 import setup
from gapradar16 import sites
from gapsitegrid16 import routes
from history16 import OUT, development, load_forecasts
from pairpaths16 import graph
from popwin16 import fit
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

BITS = ((np.arange(32)[:, None] >> np.arange(5)) & 1).astype(float)


def distances(d, t):
    """Freeze fight side from the CT duelist one tick before the kill."""
    with np.load(OUT / "exactgrid-local.npz") as z:
        r, x, off, g = z["r"], z["x"], z["offsets"], t["g"]
        np.testing.assert_array_equal(r[g], t["r"])
        np.testing.assert_array_equal(z["tick"][g], t["tick"])
        frames = np.searchsorted(off, [-64, -1, 0, 16, 32, 64])
        np.testing.assert_array_equal(off[frames], [-64, -1, 0, 16, 32, 64])
        assert z["present"][:, frames[:3]].all()
        x = x[:, frames]
    q = np.searchsorted(off[frames], t["age"])
    np.testing.assert_array_equal(x[g, q], t["now"])
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    dist = np.zeros((len(r), len(frames), 2, 10, 2))
    for m, ix in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{m}.json")
        for site, regions in enumerate(sites(m, tree.data, meta["de_" + m])):
            dist[ix, :, site] = routes(tree, adj, regions, x[ix, :, :, :3])[0]
    ct = np.maximum(t["k"], t["v"])
    focus = dist[g, 1, :, ct, 0].argmin(1)
    row = np.arange(len(g))

    def order(a):
        return a[row[:, None], np.c_[focus, 1 - focus]]

    return order(dist[g, q]), order(dist[g, 0]), order(dist[g, 1]), order(dist[g, 2]), x[g, 1]


def exposure(dist, capacity):
    return capacity[:, None, :] * np.exp(-np.maximum(dist, 0) / 1200)


def assign(power, swap=False):
    """Return best T pressure under one-site vs simultaneous CT cover."""
    atk = power[:, :, :5].sum(2)
    guard = power[:, :, 5:]
    if swap:
        guard = guard[:, ::-1]
    gap = atk - guard.sum(2)
    left = atk[:, 0, None] - guard[:, 0] @ BITS.T
    right = atk[:, 1, None] - guard[:, 1] @ (1 - BITS).T
    limit = np.maximum(left, right).min(1)
    assert (limit >= gap.max(1) - 1e-6).all()
    return limit, gap


def capacity(x):
    # Distance remains the primary scale; low health / gear dampen arrival weight.
    return (x[:, :, 5] > 0) * (0.5 + 0.25 * x[:, :, 5] / 100 + 0.25 * (x[:, :, 7] / 5000).clip(0, 1))


def features(d, t, details=None):
    now, prior, pre, opening, old = distances(d, t)
    x = t["now"]
    n = len(x)
    k, v = t["k"], t["v"]
    sign = np.where(k < 5, 1.0, -1.0)
    row = np.arange(n)
    w = capacity(x)
    live = x[:, :, 5] > 0
    assert (live.sum(1) == 9).all()
    d0 = now[:, :, :, 0]
    approach = ((prior - now) / (1 + t["age"][:, None, None, None] / 64)).clip(-250, 250)
    speed = approach[:, :, :, 0]
    static = exposure(d0, w)
    moving = exposure(d0 - speed, w)
    before = exposure(pre[:, :, :, 0], capacity(old))
    removed = before.copy()
    removed[row, :, v] = 0
    friends = moving.copy()
    friends[row, :, k] = 0
    limit, gap = assign(moving)
    raw, rawgap = assign(static)
    wrong, wronggap = assign(moving, True)
    depletion = assign(removed)[0] - assign(before)[0]
    # At the kill this change is zero. Later only motion of the nine survivors enters.
    shift = raw - assign(exposure(opening[:, :, :, 0], w))[0]
    t_mass = moving[:, :, :5].sum(2)
    ct_mass = moving[:, :, 5:].sum(2)
    direct = assign(exposure(now[:, :, :, 1] - approach[:, :, :, 1], w))[0]
    reverse = assign(exposure(d0 + speed, w))[0]
    # A placement control grants every defender full coverage of both sites.
    best = gap.max(1)
    preplant = ~x[:, :, 13].any(1)
    late = preplant * np.exp(-np.maximum(115 - t["clock"], 0) / 30)
    # Interacting with urgency distinguishes pressure when C4 time runs low.
    clock = np.c_[late, preplant]
    allocation = np.c_[limit, limit - best, depletion, shift]
    # Restrict the same test to later pressure. No access to the eventual
    # plant tick or location. Preplant clock is measured from freeze end.
    support = assign(friends)[0]
    site_choice = t_mass.argmax(1)
    overloaded = gap[row, site_choice]
    if details is not None:
        details.update(away=site_choice == 1, projected_t=t_mass, projected_ct=ct_mass)

    def choice(power):
        attack = power[:, :, :5].sum(2)
        site = attack.argmax(1)
        return attack[row, site] - power[row, site, 5:].sum(1)

    np.testing.assert_allclose(choice(moving), overloaded)
    # Decouple the attackers' choice from the defense while preserving both
    # sides' marginal masses. Keep a separate one-player-per-side ablation.
    misplaced = t_mass[row, site_choice] - ct_mass[row, 1 - site_choice]
    straight = exposure(now[:, :, :, 1] - approach[:, :, :, 1], w)
    unweighted = exposure(d0 - speed, live)
    # Track whether the apparent assignment depends on the opening casualty.
    restored = moving.copy()
    restored[row, :, v] = before[row, :, v]
    no_death = assign(restored)[0]
    # Stale assumes all survivors at their pre-opening positions with current weights.
    stale = assign(exposure(pre[:, :, :, 0], w))[0]
    simple = exposure(d0, live)
    attack = simple[:, :, :5].sum(2)
    guard = simple[:, :, 5:].sum(2)
    chosen = attack.argmax(1)
    local = attack[row, chosen] - guard[row, chosen]
    if details is not None:
        details.update(simple_t=attack, simple_ct=guard)
    models = dict(
        control=np.empty((n, 0)),
        focus=gap[:, 0],
        opposite=gap[:, 1],
        both_gaps=gap,
        t_only=t_mass,
        ct_only=ct_mass,
        reuse=best,
        split=limit,
        flexibility=limit - best,
        off_fight=support,
        volume=assign(exposure(d0, live))[0],
        static=raw,
        line=direct,
        reversed=reverse,
        wrong_site=wrong,
        depletion=depletion,
        rotation=shift,
        combined=allocation,
        misplaced=np.c_[wrong, wrong - wronggap.max(1), depletion, shift],
        fixed=np.c_[raw, raw - rawgap.max(1), depletion, shift],
        quarter=limit,
        quarter_bundle=allocation,
        clock=clock,
        clock_split=np.c_[clock, limit],
        clock_wrong=np.c_[clock, wrong],
        clock_support=np.c_[clock, support],
        deadline=np.c_[clock, limit, limit * late],
        deadline_wrong=np.c_[clock, wrong, wrong * late],
        deadline_alone=limit * late,
        early_weight=limit * preplant * (1 - late),
        late_only=late,
        late_wrong=wrong * late,
        late_reversed=reverse * late,
        late_line=direct * late,
        late_stale=stale * late,
        late_static=raw * late,
        late_both=best * late,
        late_restored=no_death * late,
        late_support=support * late,
        late_focus=gap[:, 0] * late,
        late_opposite=gap[:, 1] * late,
        late_overload=overloaded * late,
        late_weak=limit * late,
        plain_overload=overloaded,
        other_site=gap[row, 1 - site_choice] * late,
        swapped=misplaced * late,
        support=choice(friends) * late,
        standing=choice(static) * late,
        opposite_speed=choice(exposure(d0 + speed, w)) * late,
        direct_line=choice(straight) * late,
        unweighted=choice(unweighted) * late,
        simple=local * late,
        simple_misaligned=(attack[row, chosen] - guard[row, 1 - chosen]) * late,
        simple_focus=(attack[:, 0] - guard[:, 0]) * late,
        simple_no_clock=local,
        simple_line=choice(exposure(now[:, :, :, 1], live)) * late,
        restored=choice(restored) * late,
        attack=t_mass[row, site_choice] * late,
        guard=ct_mass[row, site_choice] * late,
        two_sides=np.c_[t_mass[row, site_choice], ct_mass[row, site_choice]] * late[:, None],
    )
    # No orientation from the eventual planted location. Roles are known at this clock.
    result = {name: sign[:, None] * value.reshape(n, -1) for name, value in models.items()}
    assert all(np.isfinite(z).all() for z in result.values())
    return result


def held(d, n, t, base, models, won, split):
    r, age, k = t["r"], t["age"], t["k"]
    use = (r >= n) == (split == "extra")
    half = use & (age == 32)
    with np.load(OUT / f"exactchain-{split}-local.npz") as z:
        np.testing.assert_array_equal([r[use], age[use], t["tick"][use]], [z["r"], z["age"], z["tick"]])
        transition = np.zeros((len(r), 3))
        transition[use] = z["base_5_full"]
        refs = np.stack([z["win_economy"], z["win_base_5_full"]], 1)[half[use]]
    with np.load(OUT / f"exactvalue-{split}-local.npz") as z:
        np.testing.assert_array_equal(z["base"][half[use]], refs[:, 0])
    ahead = np.sign(((t["dying"] <= 320) * np.where(k[:, None] // 5 == np.arange(10) // 5, -1, 1)).sum(1))
    p = {name: np.full((len(r), 2), np.nan) for name in models}
    seen = np.zeros(len(r), int)
    only = np.arange(-1, 2) * 4
    for a, b in sets(d, n, r, split):
        b = b & half
        if not b.any():
            continue
        assert not np.intersect1d(r[a], r[b]).size
        seen[b] += 1
        scale = StandardScaler().fit(base[a])
        train, test = scale.transform(base[a]), scale.transform(base[b])
        for name, x in models.items():
            X, Z = train, test
            if x.shape[1]:
                s = StandardScaler().fit(x[a])
                weight = 0.25 if name.startswith("quarter") else 0.5 if name == "late_weak" else 1.0
                X = np.c_[train, weight * s.transform(x[a])]
                Z = np.c_[test, weight * s.transform(x[b])]
            direct = fit(X, won[a], 0.006)
            joint = fit(np.c_[X, 4 * ahead[a]], won[a], 0.006)
            logit = Z @ joint.coef_[0, :-1] + joint.intercept_[0]
            values = expit(logit[:, None] + joint.coef_[0, -1] * only)
            p[name][b, 0] = direct.predict_proba(Z)[:, 1]
            p[name][b, 1] = (values * transition[b]).sum(1)
    np.testing.assert_array_equal(seen, half)
    np.testing.assert_allclose(p["control"][half], refs, rtol=0, atol=1e-9)
    assert all(np.isfinite(v[half]).all() for v in p.values())
    return half, p


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    won = (d.win.to_numpy(int)[r] == (t["k"] < 5)).astype(int)
    base = inputs(d, t, design(t)[0])["base"]
    details = {}
    models = features(d, t, details)
    cache = OUT / "exactspace-local.npz"
    tmp = cache.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        r=r,
        age=t["age"],
        tick=t["tick"],
        score=models["deadline_alone"][:, 0],
        overload=models["late_overload"][:, 0],
        simple=models["simple"][:, 0],
        **details,
    )
    tmp.replace(cache)
    rows = []
    for split in ("maps", "teams", "extra"):
        half, p = held(d, n, t, base, models, won, split)
        assert len(np.unique(r[half])) == sum(half)
        planted = t["now"][:, :, 13].any(1)
        change = p["late_overload"][:, 1] - p["control"][:, 1]
        away = details["away"] & ~planted
        for label, select in (
            ("largest rise", change >= 0.05),
            ("largest fall", change <= -0.05),
            ("away rise", away & (change >= 0.05)),
            ("away fall", away & (change <= -0.05)),
        ):
            ids = np.flatnonzero(half & select)
            if len(ids):
                j = ids[np.argmax(abs(change[ids]))]
                print(
                    split,
                    label,
                    len(ids),
                    r[j],
                    d.demo.iloc[r[j]],
                    d["round"].iloc[r[j]],
                    "kill_tick",
                    t["tick"][j],
                    "clock",
                    round(t["clock"][j], 3),
                    "k",
                    t["k"][j],
                    "v",
                    t["v"][j],
                    "before",
                    round(p["control"][j, 1], 3),
                    "after",
                    round(p["late_overload"][j, 1], 3),
                    "simple",
                    round(p["simple"][j, 1], 3),
                    "simple_T",
                    details["simple_t"][j].round(3),
                    "simple_CT",
                    details["simple_ct"][j].round(3),
                    "win",
                    won[j],
                    "mass_T",
                    details["projected_t"][j].round(3),
                    "mass_CT",
                    details["projected_ct"][j].round(3),
                )
        for scope, mask in (
            ("all", half),
            ("T", half & (t["k"] < 5)),
            ("CT", half & (t["k"] >= 5)),
            ("early", half & ~planted & (t["clock"] < 75)),
            ("late", half & ~planted & (t["clock"] >= 75)),
            ("away", half & away),
            ("same", half & ~planted & ~away),
            ("up", half & (change >= 0.05)),
            ("down", half & (change <= -0.05)),
        ):
            if mask.sum() < 10:
                continue
            diff = setup(d, r[mask])
            y = won[mask]
            for col, task in enumerate(("direct", "chain")):
                loss = {name: (pred[mask, col] - y) ** 2 for name, pred in p.items()}
                for name, v in loss.items():
                    if scope != "all" and (
                        col == 0
                        or name not in ("control", "split", "deadline_alone", "late_overload", "swapped", "simple")
                    ):
                        continue
                    refs = ["control"]
                    if scope in ("away", "same") and name == "late_overload":
                        refs.extend(["late_focus", "swapped", "simple"])
                    if col == 1 and scope == "all":
                        if name == "split":
                            refs.extend(["wrong_site", "static", "line", "reversed", "reuse", "off_fight"])
                        elif name == "combined":
                            refs.extend(["misplaced", "fixed", "split"])
                        elif name == "clock_split":
                            refs.extend(["clock", "clock_wrong", "split"])
                        elif name == "deadline":
                            refs.extend(["clock", "clock_split", "deadline_wrong"])
                        elif name == "clock_support":
                            refs.extend(["clock", "clock_split"])
                        elif name == "simple":
                            refs.extend(
                                ["simple_misaligned", "simple_focus", "simple_no_clock", "simple_line", "late_only"]
                            )
                        elif name == "late_overload":
                            refs.extend(
                                [
                                    "late_only",
                                    "late_focus",
                                    "deadline_alone",
                                    "plain_overload",
                                    "other_site",
                                    "swapped",
                                    "support",
                                    "standing",
                                    "opposite_speed",
                                    "direct_line",
                                    "unweighted",
                                    "simple",
                                    "restored",
                                    "attack",
                                    "guard",
                                    "two_sides",
                                ]
                            )
                        elif name == "deadline_alone":
                            refs.extend(
                                [
                                    "split",
                                    "late_only",
                                    "late_wrong",
                                    "late_reversed",
                                    "late_line",
                                    "late_static",
                                    "late_stale",
                                    "late_both",
                                    "late_restored",
                                    "late_support",
                                    "late_focus",
                                    "late_opposite",
                                    "late_overload",
                                ]
                            )
                    for ref in refs:
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                task=task,
                                model=name,
                                ref=ref,
                                n=len(y),
                                series=d.series.iloc[r[mask]].nunique(),
                                observed=y.mean(),
                                expected=p[name][mask, col].mean(),
                                brier=v.mean(),
                                **diff(loss[ref] - v),
                            )
                        )
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.round(8).to_csv(OUT / "exactspace.csv", index=False)
    print(
        out.query(
            "scope=='all' and task=='chain' and ref=='control' and model in ('split','deadline_alone','late_overload')"
        )
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
