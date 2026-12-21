"""Ten-second carrier forecasts from routine preplant development pauses.

Use every live T identified in inventory as holding C4. All outcomes
follow this original player even after a transfer. Exact objective-label
bomb_planted author and time are extended to earlier rows in that round.
Verify all 897 against plant clocks, roster and C4 inventory one sampled
frame before completion. No attempt or aborted plant is inferred.

Lead requires no personal gunfire, opposing HP exchange, opposing kill,
own death or team plant in ticks 1..63. All outcomes score earlier events
and missing outcomes as failures. Horizon never restarts. Plant means the
forecast player completes the plant by tick 640 and Team allows any T.
Fire is a gun discharge, Hit is incoming opposing gun HP and Down is any
death, each strictly before any plant within the horizon. Clear means a
personal completion without any of those three preceding it, Challenged
is the rest of the personal completions. Events overlap. A player can
fire, take damage and still plant. Danger means Hit or Down. Unplanted
means Fire, Hit or Down without personal completion inside the horizon.
Events tied with plant do not count as preceding it. Early round endings
without success count as negatives.

Base and Activity from Havenview use public counts, movement, equipment,
static approach routes and friendly telemetry including sampled potential
sight proxies. Enemy positions or identities are not supplied. State adds
held item, C4 draw and route interactions. Team adds friendly anonymous
step occupancy totals from Marshview, Actual adds carrier exposures and
interactions over one second. Prior shifts exposure back one second. Peer
substitutes nearest living escort or zero. Support adds escort progress,
readiness, potential exposure and activity tied to proximity and route
position. Wrong rotates these among live escorts holding positions fixed.
Stale shifts progress and step timing one second, preserving current
contact and equipment. Missing sound messages count as absent. No claim
of hearing, intent, or causation. Probe geometry assumes static cover.

Ridge refits use independent clipped scores. Drive adds approach speed
and remaining distance projected 1.5s along the route. Lagdrive uses earlier
motion on the same current route. Logistic uses Support inputs, Arrival
and Lagarrival use Drive and Lagdrive respectively. Other log variants
fit the named input subsets. Refit trains Arrival without drawn cases.
All grouped fits exclude both test teams, event and map. Gain is reference
minus model Brier at fixed eligible pauses. All intervals are pointwise
series resampling at fixed predictions. Multiple exploratory comparisons.

Drawn uses active weapon category three. Outside excludes drawn and plant
zone. Approach also restricts route distance to 1400 units. Quiet restricts
undrawn to no personal firing, HP decrease or sampled enemy on screen over
the second. First takes earliest threshold crossing in each round per rule.
Lead and Delay in seconds are medians among hits to first tracked event
and target respectively. Actual counts personal completions even if early.
Other counts other planters. Early fails lead. None has no tracked event.
Calibration intervals are observed minus predicted. Matched outside sets
cutoffs by held scores only for retrospective equal-volume comparisons.
Lift compares precision against Support. Earlier and Later compare selected
pauses within shared rounds. No realized urgency filters the calls.

Local r is absolute development row and c the original player's slot.
Plant_lag, lag, shot, outgoing, death, first are raw outcome tick delays,
999 absent. Planter is -1 absent. Those keys never enter predictors.
Plant, hit, down, fire and clear use Support. Arrival is another Plant
score. Held means sampled possession at five half-second frames."""

import numpy as np
import pandas as pd
from bayview16 import fit
from groveview16 import clock
from havenview16 import design
from history16 import OUT, development
from rotateroute16 import bootstrap


def events(d, t):
    r, c = t["r"], t["c"]
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    starts = np.full(group.max() + 1, len(d))
    np.minimum.at(starts, group, np.arange(len(d)))
    tick = clock(d)
    plants = np.load(OUT / "objective-labels-local.npy")[:, :, 0]
    pos, slot = np.where(plants > 0)
    key = group[pos]
    assert len(np.unique(key)) == len(key) and (slot < 5).all()
    planted = np.full(len(starts), 10**8)
    planted[key] = tick[pos] + plants[pos, slot]
    who = np.full(len(starts), -1)
    who[key] = slot
    # Identity from the completion event. Independently verify position
    # in the roster against pre-completion C4 inventory.
    with np.load(OUT / "fusekit-local.npz") as z:
        k = group[z["r"]]
        np.testing.assert_array_equal(np.sort(k), np.sort(key))
        np.testing.assert_array_equal(z["tick"], planted[k])
        held = z["c4"][:, 1]
        assert (held.sum(1) == 1).all()
        np.testing.assert_array_equal(who[k], held.argmax(1))
    delay = planted[group[r]] - tick[r]
    expected = np.load(OUT / "plantregion-local.npz")["delay"][r]
    np.testing.assert_array_equal(np.where(delay <= 640, delay, 999), np.where(expected <= 10, expected * 64, 999))
    assert (delay > 0).all()
    plant_lag = np.where(delay <= 640, delay, 999)
    planter = np.where(delay <= 640, who[group[r]], -1)
    log = np.load(OUT / "popfire-local.npz")["events"]
    ix, when, a, b, gun, kind, value = log.T
    opp = (a >= 0) & (b >= 0) & (a // 5 != b // 5)
    hurt = opp & (kind == 0) & (value > 0)
    query = (starts[group[r]] * 10 + c) * 10**8 + tick[r]

    def future(mask, subject):
        stamps = np.sort((ix[mask] * 10 + subject[mask]) * 10**8 + when[mask])
        diff = np.r_[stamps, np.iinfo(np.int64).max][np.searchsorted(stamps, query, side="right")] - query
        return np.where((diff > 0) & (diff <= 640), diff, 999)

    lag = future(hurt & (gun == 1), b)
    outgoing = future(hurt & (gun == 1), a)
    shot = future((kind == 2) & (gun == 1), a)
    death = future(kind == 1, b)
    first = np.minimum.reduce([plant_lag, shot, death, future(hurt, a), future(hurt, b), future((kind == 1) & opp, a)])
    timely = first >= 64
    plant = timely & (planter == c)
    fire = timely & (shot < plant_lag)
    hit = timely & (lag < plant_lag)
    down = timely & (death < plant_lag)
    clean = plant & ~fire & ~hit & ~down
    assert not (plant & down).any()
    y = dict(
        plant=plant,
        hit=hit,
        fire=fire,
        down=down,
        clear=clean,
        team=timely & (planter >= 0),
        danger=hit | down,
        challenged=plant & ~clean,
        unplanted=~plant & (hit | fire | down),
    )
    u = dict(plant_lag=plant_lag, planter=planter, lag=lag, outgoing=outgoing, shot=shot, death=death, first=first)
    return y, u


def data(d, h):
    t, x, plans = design(d, h)
    r, c = t["r"], t["c"]
    row = np.arange(len(r))
    live = t["live"]
    ally = t["ally"]
    gear = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, :, :, 0]
    item = gear[row, -1, c]
    drawn = item == 3
    zone = t["zone"]
    dist = t["dist"]
    heading = t["progress"] / 250
    proxy = np.exp(-dist / 600)
    with np.load(OUT / "radargrid-local.npz") as z:
        rr = z["dist"][r, t["site"], :, :5, 0]
    near = np.exp(-t["near"] / 600) * ally
    access = np.exp(-rr[:, -1] / 600) * ally
    ahead = (rr[:, -1] < dist[:, None] - 100) & ally
    zone_before = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -3, c]
    inventory = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -5:, :5, :]
    retained = inventory[row, :, c, 0].all(1)
    utility = inventory[:, -1, :, 1:6].sum(2)
    health = h[r, -1, c, 5]
    base = np.c_[
        np.eye(6)[item],
        drawn & zone,
        drawn * heading,
        gear[row, -2, c] == 3,
        gear[row, -3, c] == 3,
        zone_before,
        retained,
        utility[row, c],
        (utility * ally).sum(1),
        proxy,
        proxy**2,
        proxy * heading,
        proxy * (t["opp"] - t["count"]),
        np.maximum(0, 1 - dist[:, None] / [400, 800, 1400]),
        proxy * (t["count"] == 1),
        t["progress"] > 150,
        heading * (dist < 1400),
        heading * (dist < 600),
        health < 40,
        (health < 40) * proxy,
        zone * (item == 5),
    ]
    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        index = np.full((len(d), 10), -1)
        index[z["r"], z["j"]] = np.arange(len(z["r"]))
        where = index[r, :5]
        np.testing.assert_array_equal(where >= 0, live)
        bins = z["bits"][where].sum(-1) * live[:, :, None]
    assert np.array_equal(bins[row, c, 0] > 0, t["step"])
    peer = np.where(ally, t["near"], np.inf).argmin(1)
    team = np.c_[bins.sum(1) / 4, (bins > 0).sum(1)]

    def acoustic(b):
        a, z = b[:, 0] / 4, b[:, 1] / 4
        return np.c_[a, z, a * z, a > 0, z > 0, a * proxy, z * proxy, a * heading, a * drawn, a * t["quiet"], a * zone]

    def support(slot, lag=0):
        advance = (rr[row[:, None], -3 - lag, slot] - rr[row[:, None], -1 - lag, slot]).clip(-250, 250) / 250
        pace = advance * ally
        noise = bins[row[:, None], slot, lag] / 4
        hot = t["escort"][row[:, None], slot]
        contact = t["peer_contact"][row[:, None], slot]
        return np.c_[
            (pace * near).sum(1),
            (pace * access).sum(1),
            (ahead * hot).sum(1),
            (near * hot).max(1),
            (access * hot).max(1),
            (access * noise).max(1),
            (near * noise).max(1),
            (noise * ahead).max(1),
            (contact * access).max(1),
            (contact * near).max(1),
            ((pace > 0.4) * ahead).sum(1),
        ]

    own = np.broadcast_to(np.arange(5), ally.shape)
    order = (own[:, :, None] + np.arange(1, 6)) % 5
    swap = np.take_along_axis(order, ally[row[:, None, None], order].argmax(2)[..., None], 2)[..., 0]
    blocks = dict(
        base=base,
        team=team,
        actual=acoustic(bins[row, c]),
        prior=acoustic(bins[row, c, 2:]),
        peer=acoustic(bins[row, peer, :] * (t["count"] > 1)[:, None]),
        support=support(own),
        wrong=support(swap),
        stale=support(own, 2),
    )
    offset = x.shape[1]
    idx = {}
    for k, v in blocks.items():
        idx[k] = np.arange(offset, offset + v.shape[1])
        offset += v.shape[1]
    spec = dict(base=plans["base"], activity=plans["activity"])

    def build(*keys):
        return np.concatenate([plans["activity"], idx["base"], *[idx[k] for k in keys]])

    spec.update(state=build(), team=build("team"))
    for k in ["actual", "prior", "peer"]:
        spec[k] = build("team", k)
    for k in ["support", "wrong", "stale"]:
        spec[k] = build("team", "actual", k)
    full = np.column_stack([x, *blocks.values()])
    assert np.isfinite(full).all()
    fields = dict(drawn=drawn, item=item, health=health, bins=bins[row, c, 0], old_bins=bins[row, c, 1], held=retained)
    return t, full, spec, fields


def matched(d, t, y, u, fields, p, log, rows):
    r = t["r"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    series = pd.factorize(d.series.to_numpy()[r])[0]
    m = series.max() + 1
    draws = np.random.default_rng(16).multinomial(m, np.full(m, 1 / m), size=5000)
    use = ~fields["drawn"] & ~t["zone"]
    scores = dict(
        support=p["support"][:, 0], logistic=log["logistic"], arrival=log["arrival"], lagarrival=log["lagarrival"]
    )

    def band(ix):
        total = draws @ np.bincount(series[ix], minlength=m)
        events = draws @ np.bincount(series[ix], weights=y["plant"][ix], minlength=m)
        assert total.min() > 0
        return events / total

    for budget in [132, 254, 500]:
        ref = None
        for name, score in scores.items():
            a = np.flatnonzero(use)
            order = a[np.argsort(-score[a], kind="stable")]
            rank = np.empty(len(r), int)
            rank[order] = np.arange(len(order))
            _, starts = np.unique(seq[order], return_index=True)
            q = a[rank[a] <= np.sort(starts)[budget - 1]]
            call = q[np.unique(seq[q], return_index=True)[1]]
            assert len(call) == budget
            if ref is None:
                ref = call
            common, i, j = np.intersect1d(seq[call], seq[ref], return_indices=True)
            label = y["plant"][call]
            delay = u["plant_lag"][call[label]]
            lift = band(call) - band(ref)
            rows.append(
                dict(
                    scope="matched_outside",
                    target="plant",
                    model=name,
                    ref="support",
                    n=len(call),
                    cut=score[call].min(),
                    observed=label.sum(),
                    rate=label.mean(),
                    estimate=score[call].mean(),
                    delay=np.median(delay) / 64,
                    false=(~label).sum(),
                    early=(u["first"][call] < 64).sum(),
                    common=len(common),
                    earlier=(call[i] < ref[j]).sum(),
                    later=(call[i] > ref[j]).sum(),
                    lift=label.mean() - y["plant"][ref].mean(),
                    lift_low=np.quantile(lift, 0.025),
                    lift_high=np.quantile(lift, 0.975),
                )
            )


def more(d, t, x, spec, fields, y, p):
    from commitjoint16 import fitlog
    from exactbridge16 import partners

    r, c = t["r"], t["c"]
    row = np.arange(len(r))
    near = t["dist"]
    with np.load(OUT / "radargrid-local.npz") as z:
        route = z["dist"][r, t["site"], :, :5, 0]
        line = z["dist"][r, t["site"], :, :5, 1]

    def approach(age):
        diff = (route[:, -3 - age] - route[:, -1 - age]).clip(-250, 250)
        recent = (route[:, -2 - age] - route[:, -1 - age]).clip(-125, 125) * 2
        gain = diff[row, c] / 250
        last = recent[row, c] / 250
        direct = (line[:, -3 - age] - line[:, -1 - age]).clip(-250, 250)[row, c] / 250
        travel = np.maximum(0, near - 1.5 * diff[row, c])
        possible = np.exp(-travel / 450)
        allies = np.exp(-np.maximum(0, route[:, -1] - 1.5 * diff) / 550) * t["ally"]
        attack = np.maximum(0, gain)
        return np.c_[
            gain,
            last,
            direct,
            attack,
            np.maximum(0, last),
            np.abs(last - gain),
            gain * direct,
            possible,
            possible * attack,
            possible * t["screen"],
            possible * fields["drawn"],
            possible * t["quiet"],
            possible * fields["bins"] / 4,
            possible * t["aligned"],
            (possible * (t["opp"] - t["count"])),
            allies.sum(1),
            allies.max(1),
            possible * allies.sum(1),
            possible * allies.max(1),
            possible * (near < 800),
        ]

    A = x[:, spec["support"]]
    recent, old = approach(0), approach(2)
    aug = np.c_[A, recent, old]
    idx = np.arange(A.shape[1])
    shift = np.arange(recent.shape[1]) + A.shape[1]
    p.update(
        fit(
            d,
            r,
            aug,
            np.column_stack(list(y.values())),
            dict(drive=np.r_[idx, shift], lagdrive=np.r_[idx, shift + len(shift)]),
        )
    )
    # Full-data and no-draw training comparisons on held no-draw rows.
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(group, return_index=True, return_inverse=True)
    variants = dict(
        log_state=x[:, spec["state"]],
        log_wrong=x[:, spec["wrong"]],
        log_prior=x[:, spec["prior"]],
        log_own=x[:, spec["actual"]],
        logistic=A,
        arrival=np.c_[A, recent],
        lagarrival=np.c_[A, old],
        refit=np.c_[A, recent],
    )
    scores = {name: np.full(len(r), np.nan) for name in variants}
    for train, test in partners(d, r[ix], 0, "both", True):
        for name, z in variants.items():
            eligible = train[g] & (~fields["drawn"] if name == "refit" else True)
            take = test[g]
            model = fitlog(z[eligible], y["plant"][eligible], 0.12)
            scores[name][take] = model.predict_proba(z[take])[:, 1]
    assert all(np.isfinite(v).all() for v in scores.values())
    return scores


def evaluate(d, t, y, u, fields, p, log):
    r = t["r"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    undrawn = ~fields["drawn"]
    scopes = dict(
        all=r >= 0,
        drawn=~undrawn,
        undrawn=undrawn,
        outside=undrawn & ~t["zone"],
        approach=undrawn & ~t["zone"] & (t["dist"] <= 1400),
        quiet=undrawn & t["quiet"],
    )
    roles = list(y)
    rows = []
    pairs = [
        ("activity", "base"),
        ("state", "activity"),
        ("team", "state"),
        ("actual", "team"),
        ("actual", "prior"),
        ("actual", "peer"),
        ("support", "actual"),
        ("support", "wrong"),
        ("support", "stale"),
        ("drive", "support"),
        ("drive", "lagdrive"),
    ]
    cutoffs = dict(plant=[0.35, 0.50, 0.60], clear=[0.50], down=[0.30], hit=[0.35], fire=[0.4])

    def first(mask):
        a = np.flatnonzero(mask)
        assert np.all(np.diff(r[a]) > 0)
        return a[np.unique(seq[a], return_index=True)[1]]

    for key, levels in cutoffs.items():
        pred = {name: s[:, roles.index(key)] for name, s in p.items()}
        contrast = pairs
        if key == "plant":
            pred.update(log)
            contrast = pairs + [
                ("logistic", "log_state"),
                ("logistic", "log_wrong"),
                ("logistic", "log_own"),
                ("log_own", "log_prior"),
                ("logistic", "support"),
                ("arrival", "logistic"),
                ("arrival", "lagarrival"),
                ("arrival", "drive"),
            ]
        for scope, mask in scopes.items():
            ci = bootstrap(d, r[mask])
            label = y[key][mask]
            checks = contrast + ([("refit", "arrival")] if key == "plant" and scope not in ("all", "drawn") else [])
            for name, ref in checks:
                a = pred[name][mask]
                b = pred[ref][mask]
                err = (a - label) ** 2
                before = (b - label) ** 2
                rows.append(
                    dict(
                        scope=scope,
                        target=key,
                        model=name,
                        ref=ref,
                        n=mask.sum(),
                        observed=label.sum(),
                        rate=label.mean(),
                        estimate=a.mean(),
                        brier=err.mean(),
                        baseline=before.mean(),
                        **ci(before - err),
                    )
                )
            if scope not in ("all", "undrawn", "outside"):
                continue
            for name in ["support"] + (["arrival", "logistic"] if key == "plant" else []):
                for cut in levels:
                    a = first(mask & (pred[name] >= cut))
                    if len(a) < 10:
                        continue
                    label = y[key][a]
                    score = pred[name][a]
                    lead = u["first"][a[label]]
                    delay = u[dict(plant="plant_lag", clear="plant_lag", hit="lag", down="death", fire="shot")[key]][
                        a[label]
                    ]
                    ci = bootstrap(d, r[a])
                    band = ci(label - score)
                    actual = u["planter"][a] == t["c"][a]
                    rows.append(
                        dict(
                            scope="first_" + scope,
                            target=key,
                            model=name,
                            n=len(a),
                            cut=cut,
                            rounds=len(np.unique(seq[mask])),
                            observed=label.sum(),
                            false=(~label).sum(),
                            rate=label.mean(),
                            estimate=score.mean(),
                            brier=np.mean((score - label) ** 2),
                            early=(u["first"][a] < 64).sum(),
                            none=(u["first"][a] == 999).sum(),
                            actual=actual.sum(),
                            other=((u["planter"][a] >= 0) & ~actual).sum(),
                            lead=np.median(lead) / 64 if len(lead) else np.nan,
                            delay=np.median(delay) / 64 if len(delay) else np.nan,
                            **{k: v[a].sum() for k, v in y.items()},
                            cal_low=band["low"],
                            cal_high=band["high"],
                            series=band["series"],
                        )
                    )
    matched(d, t, y, u, fields, p, log, rows)
    pd.DataFrame(rows).to_csv(OUT / "quayview.csv", index=False, float_format="%.9g")


def run():
    d, h = development()[:2]
    t, x, spec, fields = data(d, h)
    y, u = events(d, t)
    p = fit(d, t["r"], x, np.column_stack(list(y.values())), spec)
    log = more(d, t, x, spec, fields, y, p)
    evaluate(d, t, y, u, fields, p, log)
    keys = ["r", "c", "zone", "dist", "progress", "step", "quiet", "armed", "count", "opp", "screen", "site", "aligned"]
    np.savez_compressed(
        OUT / "quayview-local.npz",
        **{k: t[k] for k in keys},
        **fields,
        **u,
        **log,
        **{k: p["support"][:, i] for i, k in enumerate(y)},
    )


if __name__ == "__main__":
    run()
