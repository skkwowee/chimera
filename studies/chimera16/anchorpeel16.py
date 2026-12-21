"""Who leaves after a teammate backs away, before everyone has left?

Use seven postplant landmarks at 3, 5, 10, 15, 20, 25, 30s, both sides
alive. Include current defuse flags. Every currently living CT
with a living teammate enters. All controls stop at the landmark.
A departure or approach is reaching 200 units further from or closer
to the plant location while alive within 3s. These are nonexclusive.
Early deaths and endings stay in the denominator. An alive loss is a
lost CT round with this player alive at round end, not a verified save.
No evidence of intent, communication or a specific player hearing a cue.
Failed = crossing the departure threshold and then dead at round end.

Base uses own motion through the current tick, teammate current location,
health, kits, fire, steps, damage and pooled T motion. Pool adds average CT
teammate signed progress, plus fractions moving away and toward the plant.
Earlier shifts the same measurements back one second. Long adds distance
change since plant. Nearest/far contrast CT partners only when at least
two alternatives live. Prediction windows can overlap. Train without the
held teams, event and map. Series intervals fix fits and any matches.

Cue = firearm discharge or HP loss in the second before the teammate
movement window. Flat = focal radial movement under 50 in that window
and under 30 in its final half. It does not preclude lateral motion.
A peel requires the nearest teammate to move >100 away. Commit is >100
toward. Lagging indicates all other CTs already >200 further since plant
while this defender is not. First comparisons take the first qualifying
clock per round. Observed equipment at next round start is available
only on a same-roster subset, and is not evidence of retaining a gun.
Matched selects one flat case per round and one cross-series control at
the same landmark, living CT count and broad cue status, without reusing
control rounds. A control may become a case later. Sensitivity 'three'
matches three distinct control rounds per case with tighter pre-trend
weights and reuse across cases. Series bootstrap treats matches as fixed.
Inference is exploratory. No multiplicity adjustment.
"""

import numpy as np
import pandas as pd
from breachdrop16 import predict
from exactbridge16 import partners
from fusebehavior16 import labels
from fuseclock16 import rounds
from history16 import OUT, development, load_forecasts
from startcover16 import bootstrap


def norm(v):
    return np.linalg.norm(v, axis=-1)


def followup(d, b):
    # Label-only. Tick of first crossing even when death follows before +3s.
    r = b["r"]
    age = b["age"]
    live = b["live"]
    n = len(r)
    end = np.zeros_like(live)
    wait = np.full((n, 10), -1, int)
    returned = np.zeros_like(live)
    seen = np.zeros(n, bool)
    for key, plant, bomb, x, _e in rounds(d):
        ids = np.flatnonzero(r == key)
        if not len(ids):
            continue
        for hole in np.flatnonzero((x == 0).all((1, 2))):
            assert hole > 0
            x[hole] = x[hole - 1]
        distance = norm(x[:, :, 2:5] - bomb)
        active = x[:, :, 0] > 0
        for a in ids:
            t = int(age[a] * 64)
            assert b["tick"][a] == plant + t
            np.testing.assert_array_equal(live[a], active[t])
            end[a] = active[-1]
            delta = distance[t + 1 :] - distance[t]
            reach = (delta >= 200) & active[t + 1 :] & live[a]
            leave = reach[:192]
            assert len(leave)
            wait[a] = np.where(leave.any(0), leave.argmax(0) + 1, -1)
            returned[a] = ((np.maximum.accumulate(reach, axis=0)) & (delta <= 0) & active[t + 1 :]).any(0) & (
                wait[a] > 0
            )
            seen[a] = True
    assert seen.all()
    y = labels(r, b["tick"])
    np.testing.assert_array_equal(wait > 0, y[:, :, 4])
    keep = np.load(OUT / "fusecarry-local.npy")
    gear = np.full((len(d), 10), -1.0)
    gear[keep[:, 0].astype(int), keep[:, 1].astype(int)] = keep[:, 5]
    return wait, end, returned, y, gear


def design(d):
    with np.load(OUT / "fusepulse-local.npz") as z:
        b = dict(z)
    live = b["live"]
    rows, j = np.where(live[:, 5:] & (live[:, 5:].sum(1, keepdims=True) >= 2))
    j += 5
    r = b["r"][rows]
    tick = b["tick"][rows]
    age = b["age"][rows]
    line = b["line"][rows]
    route = b["route"][rows]
    assert live[rows, :5].any(1).all()
    here = np.arange(len(rows))
    x = b["x"][rows]
    now = x[:, -1]
    alive = live[rows]
    cue = b["cues"][rows]
    other = alive & (np.arange(10) >= 5) & (np.arange(10) != j[:, None])
    enemy = alive & (np.arange(10) < 5)
    vec = now[:, :, :3] - now[here, j, None, :3]
    gap = norm(vec)
    nearest = np.where(other, gap, np.inf).argmin(1)
    least = np.where(other, gap, -np.inf).argmax(1)
    front = np.where(other, line[:, -1], np.inf).argmin(1)
    weight = np.exp(-gap / 750)
    marker = b["bomb"][rows]
    yaw = np.deg2rad(now[:, :, 3])
    radial = now[:, :, :2] - marker[:, None, :2]
    facing = np.cos(yaw - np.arctan2(radial[:, :, 1], radial[:, :, 0]))

    def pick(v):
        return v[here, j]

    def mean(v, m=other):
        return (v * m).sum(1) / m.sum(1)

    def closest(v, m=other):
        return np.where(m, v, np.inf).min(1)

    def progress(k, l):
        return (line[:, l] - line[:, k]).clip(-260, 260)

    radial_now = progress(1, -1)
    prior = progress(0, 1)
    push = progress(2, -1)
    walk = norm(x[:, -1, :, :3] - x[:, 1, :, :3])
    with np.load(OUT / "fusefield-local.npz") as z:
        at = np.searchsorted(z["r"], r)
        np.testing.assert_array_equal(z["r"][at], r)
        np.testing.assert_array_equal(z["tick"][at] + age * 64, tick)
        initial = z["line"][at, -1]
        same = (z["x"][at, -1, :, 5] == now[:, :, 5]).all(1)
    delta = line[:, -1] - initial
    # Hold static location of each surviving ally fixed in all models.
    health = now[:, :, 5]
    kit = now[:, :, 15]
    gear = now[:, :, 7]
    access = route[:, -1]
    danger = (b["wall"][rows] & ~b["smoke"][rows]) & alive[:, None] & alive[:, :, None]
    exposed = (danger & enemy[:, None]).any(2)
    own_fire = cue[:, -2:, :, 0].sum(1) > 0
    hurt = cue[:, -2:, :, 2].sum(1) > 0
    steps = cue[:, -2:, :, 1].sum(1) > 0
    guns = cue[:, :, :, 0] > 0
    damage = cue[:, :, :, 2] > 0
    lost = ((x[:, 0, :, 5] > 0) & ~alive).sum(1)
    clock = np.c_[
        age,
        (age - 15).clip(0),
        enemy.sum(1),
        other.sum(1),
        mean(health, enemy),
        mean(health),
        mean(kit),
        mean(gear),
        closest(access, enemy),
        closest(access),
        closest(gap, enemy),
        closest(gap),
        mean(access),
    ]
    focal = np.c_[
        pick(health),
        pick(kit),
        pick(gear),
        pick(access),
        pick(line[:, -1]),
        pick(facing),
        pick(exposed),
        pick(own_fire),
        pick(hurt),
        pick(steps),
        np.log1p(cue[here, -2:, j, 3:5].sum(1)),
        pick(radial_now),
        pick(prior),
        pick(push),
        pick(progress(3, -1)),
        pick(walk),
        pick(route[:, -1] - route[:, 2]).clip(-180, 180),
    ]
    shared = np.c_[
        mean(exposed),
        mean(own_fire),
        mean(hurt),
        mean(steps),
        mean(radial_now, enemy),
        mean(push, enemy),
        mean(facing, enemy),
        pick(now[:, :, 12]),
        mean(now[:, :, 12]),
        guns.any((1, 2)),
        damage.any((1, 2)),
        lost,
    ]
    ownlong = np.c_[
        pick(delta).clip(-1200, 1200), pick(delta) > 200, pick(delta) < -200, mean(delta.clip(-1200, 1200), enemy)
    ]
    base = np.c_[clock, focal, shared, ownlong]

    def team(v, z):
        return np.c_[mean(v), mean(z), mean(v > 100), mean(v < -100)]

    def slot(k, v=radial_now, z=push):
        return np.c_[v[here, k], z[here, k], v[here, k] * weight[here, k], v[here, k] * own_fire[here, k]]

    meta = np.c_[mean(facing), mean(walk), mean(x[:, 1, :, 5] - now[:, :, 5])]
    pool = team(radial_now, (route[:, -1] - route[:, 1]).clip(-300, 300))
    earlier = team(prior, (route[:, 1] - route[:, 0]).clip(-300, 300))
    long = np.c_[
        mean(delta.clip(-1200, 1200)),
        mean(delta > 200),
        mean(delta < -200),
        closest(delta).clip(-1200, 1200),
        closest(delta) > 200,
    ]
    forms = dict(
        long=np.c_[base, long],
        both=np.c_[base, long, pool],
        base=base,
        pool=np.c_[base, pool],
        earlier=np.c_[base, earlier],
        pose=np.c_[base, meta],
        team=np.c_[base, meta, pool],
        nearest=np.c_[base, meta, pool, slot(nearest)],
        far=np.c_[base, meta, pool, slot(least)],
        front=np.c_[base, meta, pool, slot(front)],
    )
    gear_own = gear
    wait, end, returned, y, gear = followup(d, b)
    leave = wait[rows, j] > 0
    death = ~end[rows, j]
    ctwin = d.win.to_numpy()[r] == 0
    targets = dict(leave=leave, approach=y[rows, j, 3], alive_loss=~death & ~ctwin, ctwin=ctwin, failed=leave & death)
    movement = pick(radial_now)
    quiet = (abs(movement) < 50) & (abs(pick(push)) < 30)
    combat = guns.any((1, 2)) | damage.any((1, 2))
    assert np.isfinite(base).all()
    return (
        dict(
            r=r,
            j=j,
            age=age,
            tick=tick,
            near=nearest,
            first=radial_now[here, nearest],
            own=movement,
            quiet=quiet,
            walk=pick(walk),
            nct=other.sum(1) + 1,
            nt=enemy.sum(1),
            hp=pick(health),
            price=pick(gear_own),
            clean=same,
            access=pick(access),
            delta=pick(delta),
            ally=delta[here, nearest],
            last=prior[here, nearest],
            old=pick(prior),
            group=closest(delta) > 200,
            cue_shot=guns[:, :2].any((1, 2)),
            cue_hurt=damage[:, :2].any((1, 2)),
            cue_ct=guns[:, :2, 5:].any((1, 2)),
            cue_t=guns[:, :2, :5].any((1, 2)),
            cue_peer=(guns[:, :2] | damage[:, :2])[here, :, nearest].any(1),
            cue_steps=(cue[:, :2, :5, 1] > 0).any((1, 2)),
            charge=mean(radial_now),
            combat=combat,
            cue=guns[:, :2].any((1, 2)) | damage[:, :2].any((1, 2)),
            lost=lost,
            shot=own_fire[here, nearest],
            injured=hurt[here, nearest],
            range=gap[here, nearest],
            many=other.sum(1) >= 2,
            safe=~pick(own_fire) & ~pick(hurt),
            wait=wait[rows, j],
            back=returned[rows, j],
            gear=gear[r, j],
            death=death,
        ),
        forms,
        targets,
    )


def first(p, mask):
    # Resolve equal-time eligibility by defender slot, never by outcome.
    ids = np.flatnonzero(mask)
    order = ids[np.lexsort((p["j"][ids], p["tick"][ids], p["r"][ids]))]
    selected = np.zeros(len(mask), bool)
    selected[order[np.unique(p["r"][order], return_index=True)[1]]] = True
    return selected


def masks(p):
    flat = p["quiet"]
    lag = (p["delta"] <= 200) & p["group"]
    peel = p["first"] > 100
    press = p["first"] < -100
    neutral = ~(peel | press)
    return dict(
        all=p["r"] >= 0,
        first=first(p, p["r"] >= 0),
        flat=flat,
        stationary=p["walk"] < 60,
        cue=p["cue"],
        flat_cue=p["cue"] & flat,
        lag=lag,
        peel=flat & peel,
        commit=flat & press,
        neutral=flat & neutral,
        after_peel=flat & p["cue"] & peel,
        after_commit=flat & p["cue"] & press,
        after_neutral=flat & p["cue"] & neutral,
        gun=flat & peel & p["cue_shot"],
        hurt=flat & peel & p["cue_hurt"],
        their_gun=flat & peel & p["cue_t"],
        peer_event=flat & peel & p["cue_peer"],
        step_only=flat & peel & p["cue_steps"] & ~p["cue"],
        no_event=flat & peel & ~p["cue"],
        lost=flat & peel & (p["lost"] > 0),
        lag_clean=lag & p["clean"],
        lag_cue=lag & p["cue"],
        lag_flat=lag & flat,
        fresh=flat & p["cue"] & peel & (p["last"] <= 50),
        many=p["many"],
    )


def match(d, p, eligible, treatment, neutral, extra=False):
    # Nearest eligible control without replacement by round. A control
    # may later qualify as a case. No outcomes used for this assignment.
    candidates = np.flatnonzero(eligible & neutral)
    cases = np.flatnonzero(first(p, eligible & treatment))
    cases = np.random.default_rng(16).permutation(cases)
    features = np.c_[
        p["own"] / 30,
        p["old"] / 100,
        p["walk"] / 80,
        p["delta"].clip(-500, 500) / 300,
        p["access"] / 700,
        p["range"] / 600,
        p["hp"] / 60,
        p["price"] / 3000,
        p["nt"],
        p["lost"],
        p["safe"],
        p["clean"],
    ]
    if extra:
        features = np.c_[features, p["own"] / 10, p["old"] / 35, p["walk"] / 45, p["cue_hurt"], p["cue_t"]]
    series = d.series.to_numpy()[p["r"]]
    left = []
    right = []
    for ix in cases:
        allowed = (
            (series[candidates] != series[ix])
            & (p["age"][candidates] == p["age"][ix])
            & (p["nct"][candidates] == p["nct"][ix])
            & (p["cue"][candidates] == p["cue"][ix])
        )
        domain = candidates[allowed]
        if not len(domain):
            continue
        dist = np.sum((features[domain] - features[ix]) ** 2, axis=1)
        if extra:
            candidates_by_distance = domain[dist.argsort()]
            idx = np.unique(p["r"][candidates_by_distance], return_index=True)[1]
            if len(idx) < 3:
                continue
            left.append(ix)
            right.extend(candidates_by_distance[np.sort(idx)[:3]])
            continue
        mate = domain[dist.argmin()]
        left.append(ix)
        right.append(mate)
        candidates = candidates[p["r"][candidates] != p["r"][mate]]
    return np.array(left), np.array(right)


def contrast(series, case, base):
    # Resample whole series across both arms jointly.
    g = pd.factorize(series)[0]
    n = g.max() + 1
    boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)

    def rate(ix, v):
        numerator = boot @ np.bincount(g[ix], weights=v[ix], minlength=n)
        den = boot @ np.bincount(g[ix], minlength=n)
        return np.divide(numerator, den, out=np.full(len(den), np.nan), where=den > 0)

    def diff(v):
        l, u = np.nanquantile(rate(case, v) - rate(base, v), [0.025, 0.975])
        return dict(
            n=len(case),
            count=v[case].sum(),
            rate=v[case].mean(),
            comparison=v[base].mean(),
            gain=v[case].mean() - v[base].mean(),
            low=l,
            high=u,
        )

    return diff


def report(d, p, targets, forecasts):
    r = p["r"]
    outcome = np.column_stack(list(targets.values())).astype(float)
    n = len(load_forecasts()[0])
    subsets = masks(p)
    subsets.update(core=r < n, extra=r >= n)
    series = d.series.to_numpy()[r]
    rows = []
    for label, m in subsets.items():
        sampling = bootstrap(series[m])
        for a, b in [
            ("pool", "base"),
            ("pool", "earlier"),
            ("long", "base"),
            ("both", "long"),
            ("both", "pool"),
            ("team", "pose"),
            ("nearest", "team"),
            ("nearest", "far"),
            ("front", "team"),
        ]:
            if label not in ("all", "many") and (a, b) not in (("pool", "base"), ("pool", "earlier"), ("both", "long")):
                continue
            if label not in ("all", "many", "core", "extra", "first", "flat", "flat_cue", "lag"):
                continue
            for k, key in enumerate(targets):
                y = outcome[m, k]
                pred = forecasts[a][m, k]
                err = (pred - y) ** 2
                diff = (forecasts[b][m, k] - y) ** 2 - err
                rows.append(
                    dict(
                        metric="brier",
                        subset=label,
                        model=a,
                        ref=b,
                        target=key,
                        n=m.sum(),
                        rounds=np.unique(r[m]).size,
                        rate=y.mean(),
                        predicted=pred.mean(),
                        brier=err.mean(),
                        **sampling(diff),
                    )
                )
    for name, test in subsets.items():
        if name in ("core", "extra", "many", "first"):
            continue
        for unit, m in [("window", test), ("first", first(p, test))]:
            moved = m & targets["leave"]
            known = m & (p["gear"] >= 0)
            rows.append(
                dict(
                    metric=unit,
                    subset=name,
                    n=m.sum(),
                    rounds=np.unique(r[m]).size,
                    **{k: v[m].sum() for k, v in targets.items()},
                    death=p["death"][m].sum(),
                    median=np.median(p["wait"][moved]) / 64 if moved.any() else np.nan,
                    returned=p["back"][moved].sum(),
                    follow=known.sum(),
                    retained=(p["gear"][known] > 2000).sum(),
                    base_leave=forecasts["base"][m, 0].sum(),
                    expected=forecasts["pool"][m, 0].sum(),
                )
            )
    for condition, eligible in [
        ("flat", p["quiet"]),
        ("after", p["quiet"] & p["cue"]),
        ("still", p["walk"] < 60),
        ("off", p["quiet"] & ~p["cue"]),
    ]:
        for action, test in [("peel", p["first"] > 100), ("commit", p["first"] < -100)]:
            for extra in [False, True]:
                case, control = match(d, p, eligible, test, abs(p["first"]) <= 100, extra)
                stats = contrast(series, case, control)
                for key, v in dict(
                    **targets,
                    own_motion=p["own"],
                    pretrend=p["old"],
                    residual=targets["leave"] - forecasts["base"][:, 0],
                ).items():
                    rows.append(
                        dict(
                            metric="three" if extra else "matched",
                            subset=condition,
                            model=action,
                            target=key,
                            controls=len(control),
                            **stats(v),
                        )
                    )
    # First clock with just one defender still short of the 200-unit mark.
    # This avoids counting longer withdrawals repeatedly.
    for maskname in ("lag", "lag_clean", "after_peel", "peel"):
        m = first(p, subsets[maskname])
        for model in ("pool", "both"):
            for k, key in enumerate(targets):
                score = forecasts[model][m, k]
                y = outcome[m, k]
                error = (y - score) ** 2
                gain = (y - forecasts["base"][m, k]) ** 2 - error
                rows.append(
                    dict(
                        metric="first_score",
                        subset=maskname,
                        model=model,
                        target=key,
                        ref="base",
                        n=m.sum(),
                        count=y.sum(),
                        rate=y.mean(),
                        predicted=score.mean(),
                        brier=error.mean(),
                        **bootstrap(series[m])(gain),
                    )
                )
    for k, key in enumerate(["leave", "approach"]):
        for model in ["base", "pool", "both"]:
            for threshold in [0.1, 0.2, 0.3]:
                m = first(p, p["quiet"] & (forecasts[model][:, k] >= threshold))
                if not m.any():
                    continue
                hit = m & targets[key]
                rows.append(
                    dict(
                        metric="alert",
                        subset="flat",
                        target=key,
                        model=model,
                        threshold=threshold,
                        n=m.sum(),
                        count=hit.sum(),
                        predicted=forecasts[model][m, k].mean(),
                        eligible=np.unique(r[p["quiet"] & targets[key]]).size,
                        median=np.median(p["wait"][hit]) / 64 if k == 0 and hit.any() else np.nan,
                    )
                )
    for result in [True, False]:
        possible = subsets["after_peel"] & (targets["leave"] == result)
        if possible.any():
            ix = np.where(possible, forecasts["pool"][:, 0], -1).argmax()
            ex = d.iloc[r[ix]]
            print(
                "left",
                result,
                ex.demo,
                ex["round"],
                "plant age",
                p["age"][ix],
                "CT",
                p["j"][ix],
                "ally",
                p["near"][ix],
                "motion",
                p["own"][ix],
                p["first"][ix],
                "gun",
                p["cue_shot"][ix],
                "hp",
                p["cue_hurt"][ix],
                "teammate",
                p["cue_peer"][ix],
                "delay",
                p["wait"][ix],
                "died",
                p["death"][ix],
                flush=True,
            )
    return pd.DataFrame(rows)


def main():
    d = development()[0]
    p, forms, y = design(d)
    groups = list(partners(d, p["r"], len(load_forecasts()[0]), "both", True))
    outcomes = np.column_stack(list(y.values())).astype(float)
    pred = {name: predict(value, outcomes, groups) for name, value in forms.items()}
    data = report(d, p, y, pred)
    data.to_csv(OUT / "anchorpeel.csv", index=False, float_format="%.8f")
    print(
        data.loc[
            (data.metric == "brier") & (data.subset == "all") & data.model.isin(["pool", "both"]),
            ["target", "model", "ref", "brier", "gain", "low", "high"],
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
