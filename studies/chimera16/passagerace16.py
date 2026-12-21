"""Which side could reinforce either site before a possible C4 plant?

All development preplant clocks in commitjoint16 order. The first block
of 13 columns is the focus site chosen from current T access and C4 route.
The second block is the other site. Every living T except the current
carrier can escort. For a drop we know no future retriever. Use the prior
release origin and leading T recovery leg from leanclock16, retaining all
living Ts. Speeds, delays, the 500-unit perimeter and the product of
individual access weights are approximations, not actual paths, evidence
of perception, intentions or calibrated probabilities.

Cache includes feature arrays only. For each site, columns are feasibility
relative to the earlier of 15s and time remaining, feasibility under a
carrier sight threat, T and CT perimeter counts, summed T and CT access
weights, strongest T and CT access, weighted T and CT equipment and health,
joint access of an escort with no defender, and feasible T and CT support.
Site assignment, eligibility and estimates all use cutoff history only.

Projected movement uses the last second of progress, current waypoint
alignment and recent displacement. Delays apply to local step, gun,
potential sight, own shooting and injury signals. These are emitted or
inferred cues, not proof of player awareness. Still removes movement and
delays. Wrong cycles these jointly among live teammates. Locked cycles
among noncarriers only. Back reverses the displacement and progress terms.
No_ct removes only the CT movement and delay adjustment. Fixed uses seven
seconds of support time and still features full ETA feasibility. Alternate
swaps CT travel times to the other site. Current already includes counts,
resources, C4 distances, position, movement, sight and cue aggregates.

Every forecast excludes both tested teams, event and map from its training
sample. The two binary targets are any plant within 15 seconds and eventual
T win. Brier gain is reference loss less model loss. First calls select
the first eligible clock meeting a fixed threshold in a round. Outside
requires a live carrier outside the in-game plant zones. Distant further
requires at least 400 route units to BOTH sites. Calls score observed
frequency minus predicted probability. Site is the number of correct
alerts also matching the cutoff focus site by nearest radar footprint.
Omit-one-map precision range uses fixed calls. Series intervals are
pointwise and conditional on the fitted models. No independent test.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data, fitlog
from exactbridge16 import partners
from gapfresh16 import rotate as within_team
from history16 import OUT, development, load_forecasts
from rotateroute16 import bootstrap
from scipy.special import expit


def design(g, t):
    r = g["r"]
    n = len(r)
    assert n == 24968
    live = g["live"]
    carrier = g["carrier"]
    held = carrier.any(1)
    assert not (carrier & ~live).any() and not carrier[:, 5:].any()
    with np.load(OUT / "leanclock-local.npz") as f:
        np.testing.assert_array_equal(f["held"][r], held)
        travel = f["travel"][r]
        known = f["known"][r]
        left = f["left"][r]
    order = np.c_[t["site"], 1 - t["site"]]
    q = np.arange(n)
    travel = travel[q[:, None], order]
    path = g["route"]
    np.testing.assert_allclose((path * carrier[:, None]).sum(2)[held], travel[held], atol=1e-4)
    prior = np.load(OUT / "pastview-local.npz")["possible"][r, -1, 5:, :5]
    watched = (prior & carrier[:, None, :5]).any((1, 2))
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1]
    in_zone = (zone * carrier).any(1)
    clock = np.minimum(15, left)[:, None]
    speed = g["step"]
    direction = g["align"]
    peer = g["peer"]
    escort = live & ~carrier
    health = (g["health"] + g["gear"].clip(0, 1.5)) / 2
    signals = g["signals"]

    def burden(c):
        # Exposure to nearby gunfire, step or sight, own shots and injury.
        alert = 0.12 * c[:, :, 0] + 0.25 * c[:, :, 1] + 0.45 * c[:, :, 2]
        own = 0.4 * c[:, :, 4] + 0.5 * c[:, :, 5]
        return (alert + own).clip(0, 1.5)

    delay = burden(signals[:, 1])[:, None]
    advance = 1.2 * speed[:, :, 1] + 0.65 * direction[:, :, :, 3] + 0.35 * direction[:, :, :, 0]
    old = 1.85 * speed[:, :, 0] + 0.35 * direction[:, :, :, 2]
    reverse = -1.2 * speed[:, :, 1] - 0.65 * direction[:, :, :, 3] + 0.35 * direction[:, :, :, 0]

    def rotate(a):
        return np.take_along_axis(a, peer[:, None], axis=2)

    def build(move=0, penalty=0, fixed=False, other=False):
        # All times in seconds. Prior momentum pays up to 2.2 seconds
        # toward the leg outside the perimeter. No simulated new kill.
        actor = penalty - move
        total = travel / 220
        if not np.isscalar(actor):
            total = total + (actor * carrier[:, None]).sum(2) * np.minimum(1, travel / 440)
        deadline = total.clip(min=0) + 3.2
        possible = expit((clock - deadline) / 1.6) * known[:, None]
        marker = np.full_like(deadline, 7) if fixed else np.minimum(deadline, clock)
        legs = (path - 500).clip(min=0)
        times = (legs / 220 + actor * np.minimum(1, legs / 440)).clip(min=0)
        if other:
            times[:, :, 5:] = times[:, ::-1, 5:].copy()
        mass = expit((marker[:, :, None] - times) / 1.5) * escort[:, None]
        amt = mass * health[:, None]
        inside = (path <= 500) & escort[:, None]

        def sides(v):
            return v[:, :, :5].sum(2), v[:, :, 5:].sum(2)

        ts, cts = sides(mass)
        clear = (1 - (1 - mass[:, :, :5]).prod(2)) * (1 - mass[:, :, 5:]).prod(2)
        y = np.stack(
            [
                possible,
                possible * watched[:, None],
                *sides(inside),
                ts,
                cts,
                mass[:, :, :5].max(2),
                mass[:, :, 5:].max(2),
                *sides(amt),
                clear,
                possible * ts,
                possible * cts,
            ],
            2,
        )
        assert np.isfinite(y).all()
        return y.astype("f").reshape(n, 26)

    features = dict(
        x=build(advance, delay),
        wrong=build(rotate(advance), rotate(delay)),
        back=build(reverse, delay),
        still=build(),
        lag=build(old, burden(signals[:, 0])[:, None]),
        fixed=build(advance, delay, fixed=True),
        alternate=build(advance, delay, other=True),
        motion=build(advance),
        wrong_cue=build(advance, rotate(delay)),
    )
    meta = dict(travel=travel, left=left, known=known, held=held, watched=watched, in_zone=in_zone)
    team = (~carrier)[:, None]
    perma = carrier[:, None]

    stay = within_team(escort)

    def locked(a):
        return np.take_along_axis(a, stay[:, None], axis=2) * team + a * perma

    ct = (np.arange(10) >= 5)[None, None, :]
    alone = advance * perma
    no_step = signals[:, 1].copy()
    no_step[:, :, 0] = 0
    no_fire = signals[:, 1].copy()
    no_fire[:, :, 1] = 0
    meta["checks"] = dict(
        carrier=build(alone, delay * perma),
        others=build(advance * team, delay * team),
        no_ct=build(advance * (~ct), delay * (~ct)),
        locked=build(locked(advance), locked(delay)),
        no_step=build(advance, burden(no_step)[:, None]),
        no_fire=build(advance, burden(no_fire)[:, None]),
        feasibility=features["x"][:, [0, 1, 13, 14]],
        static_perimeter=features["still"][:, [0, 1, 2, 3, 13, 14, 15, 16]],
        perimeter=features["x"][:, [0, 1, 2, 3, 13, 14, 15, 16]],
    )
    return features, meta


def cache(g, t):
    forms, meta = design(g, t)
    path = OUT / "passagerace-local.npz"
    archive = dict(r=g["r"], **forms)
    same = False
    if path.exists():
        with np.load(path) as f:
            same = set(f.files) == set(archive) and all(np.array_equal(f[k], v) for k, v in archive.items())
    if not same:
        np.savez(path, **archive)
    return forms, meta


def base(g, meta):
    r = g["r"]
    n = len(r)
    live = g["live"]
    carrier = g["carrier"]
    reach = live * np.exp(-g["route"][:, 0] / 1200)
    rear = live * np.exp(-g["route"][:, 1] / 1200)
    travel = meta["travel"]
    clock = g["clock"] / 100
    move = g["step"][:, 0, 1]
    angle = g["align"][:, 0, :, 0]
    sight = np.load(OUT / "pastview-local.npz")["possible"][r, -1, 5:, :5]

    def sides(x):
        return (x * live).reshape(n, 2, 5).sum(2)

    def holder(x):
        return (x * carrier).sum(1)

    near = travel.min(1)
    simple = np.c_[
        clock,
        clock**3,
        sides(live),
        sides(g["health"]),
        sides(g["gear"]),
        sides(reach),
        sides(rear),
        sides(reach * g["health"]),
        reach[:, :5].max(1),
        reach[:, 5:].max(1),
        g["confidence"],
        meta["held"],
        meta["known"],
        travel / 2500,
        np.exp(-travel / 750),
        np.exp(-near / 1600),
        meta["in_zone"],
        holder(g["stride"][:, -2:].sum(1) < 0.5),
        meta["watched"],
        sight.any((1, 2)),
    ]
    activity = g["signals"][:, 1]
    current = np.c_[
        simple,
        sides(move),
        sides(move * reach),
        sides(reach * angle),
        sides(move > 0.45),
        holder(move),
        holder(angle),
        holder(g["align"][:, 0, :, 3]),
        sides(activity[:, :, 0]),
        sides(activity[:, :, 1]),
        sides(activity[:, :, 4]),
        sides(activity[:, :, 5]),
    ]
    assert np.isfinite(current).all()
    return simple, current


def extras(g, features, meta):
    simple, current = base(g, meta)
    models = dict(state=simple, current=current)
    for key, v in (features | meta["checks"]).items():
        models[key] = np.c_[current, v]
    return models


def forecast(d, r, forms, targets):
    folds = list(partners(d, r, 0, "both", True))
    np.testing.assert_array_equal(sum(test.astype(int) for train, test in folds), np.ones(len(r)))
    pred = {}
    for name, features in forms.items():
        repeated = {}
        p = np.zeros_like(targets, dtype=float)
        for train, test in folds:
            key = np.packbits(train).tobytes()
            if key not in repeated:
                tr = features[train]
                mu = tr.mean(0)
                sd = tr.std(0).clip(min=0.1)
                a = ((tr - mu) / sd).clip(-5, 5)
                models = [fitlog(a, targets[train, j], 0.01) for j in range(targets.shape[1])]
                repeated[key] = (mu, sd, models)
            mu, sd, models = repeated[key]
            b = ((features[test] - mu) / sd).clip(-5, 5)
            for j, f in enumerate(models):
                p[test, j] = expit(b @ f.coef_[0] + f.intercept_[0])
        pred[name] = p
        print(name, ((targets - p) ** 2).mean(0), flush=True)
    return pred


def outcomes(d, g, t):
    """Plants are future labels only, assigned by nearest 3D radar site."""
    import json
    from pathlib import Path

    from gapradar16 import sites
    from history16 import DEST
    from pairpaths16 import graph
    from scipy.spatial import cKDTree

    r = g["r"]
    frame = d.iloc[r]
    root = Path.home() / ".awpy"
    info = json.loads((root / "maps/map-data.json").read_text())
    record = np.full((len(r), 4), np.nan)
    for (s, m), ix in frame.groupby(["series", "demo"]).indices.items():
        clock = np.load(DEST / "clock_local" / f"{s}_{m}.npy")
        record[ix] = clock[frame["round"].to_numpy(int)[ix] - 1]
    delay = record[:, 0] / 64 - frame.seconds.to_numpy()
    delay = np.where(np.isfinite(delay), delay, np.inf)
    assert (delay > 0).all()
    np.testing.assert_array_equal(delay, np.load(OUT / "plantregion-local.npz")["delay"][r])
    actual = np.full(len(r), -1)
    for m, ix in frame.groupby("map").indices.items():
        sub = ix[np.isfinite(delay[ix])]
        tree, _ = graph(root / "navs" / f"de_{m}.json")
        roots = sites(m, tree.data, info["de_" + m])
        dist = [cKDTree(tree.data[indices]).query(record[sub, 1:])[0] for indices in roots]
        actual[sub] = np.argmin(dist, axis=0)
    return np.c_[delay <= 15, frame.win.to_numpy(int)], delay, actual == t["site"]


def evaluate(d, g, meta, y, delay, match, pred):
    r = g["r"]
    n = len(load_forecasts()[0])
    away = meta["held"] & ~meta["in_zone"]
    distant = away & (meta["travel"].min(1) >= 400)
    u = d.iloc[r]
    rd = u.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    early = g["clock"] <= 45
    low = g["live"].reshape(len(r), 2, 5).sum(2).min(1) <= 2
    engaged = g["signals"][:, 1, :, 4].any(1)
    rows = []
    pairs = [
        ("current", "state"),
        ("x", "current"),
        ("still", "current"),
        ("x", "still"),
        ("x", "wrong"),
        ("x", "back"),
        ("x", "lag"),
        ("x", "motion"),
        ("x", "wrong_cue"),
        ("x", "fixed"),
        ("x", "alternate"),
        ("x", "carrier"),
        ("x", "others"),
        ("x", "locked"),
        ("x", "no_ct"),
        ("x", "no_step"),
        ("x", "no_fire"),
        ("x", "feasibility"),
        ("x", "perimeter"),
        ("still", "static_perimeter"),
        ("static_perimeter", "current"),
        ("perimeter", "current"),
        ("feasibility", "current"),
    ]
    for scope, use in dict(
        all=r >= 0,
        core=r < n,
        extra=r >= n,
        outside=away,
        distant=distant,
        dropped=meta["known"] & ~meta["held"],
        early=early,
        late=~early,
        active=engaged,
        small=low,
        both_three=~low,
    ).items():
        stats = bootstrap(d, r[use])
        for key, ref in pairs:
            if scope not in {"all", "outside", "distant"} and ref not in {
                "current",
                "wrong",
                "still",
                "locked",
                "carrier",
                "motion",
            }:
                continue
            for j, task in enumerate(["plant15", "t_win"]):
                truth = y[use, j]
                p = pred[key][use, j]
                q = pred[ref][use, j]
                loss = (truth - p) ** 2
                old = (truth - q) ** 2
                rows.append(
                    dict(
                        task=task,
                        scope=scope,
                        model=key,
                        ref=ref,
                        n=use.sum(),
                        rounds=len(np.unique(rd[use])),
                        positive=truth.sum(),
                        pred=p.mean(),
                        score=loss.mean(),
                        base=old.mean(),
                        **stats(old - loss),
                    )
                )
    # Every call is first in its round after the eligibility screen,
    # never ranked with knowledge of later clocks or their outcomes.
    for scope, use in dict(
        all=r >= 0, outside=away, distant=distant, core_distant=distant & (r < n), extra_distant=distant & (r >= n)
    ).items():
        eligible = len(np.unique(rd[use]))
        positives = len(np.unique(rd[use & (y[:, 0] > 0)]))
        for key in ["current", "x", "still", "carrier"]:
            p = pred[key][:, 0]
            for cut in [0.4, 0.6, 0.8]:
                high = np.flatnonzero(use & (p >= cut))
                order = high[np.lexsort((g["clock"][high], rd[high]))]
                select = order[np.unique(rd[order], return_index=True)[1]]
                if len(select) < 12:
                    continue
                hit = y[select, 0].astype(bool)
                ok = hit & match[select]
                true = select[hit]
                arena = pd.factorize(u["map"].iloc[select])[0]
                size = np.bincount(arena)
                total = np.bincount(arena, hit.astype(float))
                omit = (hit.sum() - total) / (len(hit) - size).clip(1)
                rows.append(
                    dict(
                        task="call",
                        scope=scope,
                        model=key,
                        cut=cut,
                        n=len(select),
                        rounds=eligible,
                        opportunities=positives,
                        positive=hit.sum(),
                        site=ok.sum(),
                        lead5=(delay[true] >= 5).sum(),
                        median=np.median(delay[true]) if len(true) else None,
                        score=hit.mean(),
                        base=p[select].mean(),
                        win=y[select, 1].mean(),
                        omin=omit.min(),
                        omax=omit.max(),
                        **bootstrap(d, r[select])(hit - p[select]),
                    )
                )
    return pd.DataFrame(rows)


def main():
    d = development()[0]
    g, t = data()
    f, m = cache(g, t)
    forms = extras(g, f, m)
    y, delay, match = outcomes(d, g, t)
    pred = forecast(d, g["r"], forms, y)
    df = evaluate(d, g, m, y, delay, match, pred)
    df.to_csv(OUT / "passagerace.csv", index=False, float_format="%.9g")
    print(df.query("scope=='all' and task=='plant15'").iloc[:, :12].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
