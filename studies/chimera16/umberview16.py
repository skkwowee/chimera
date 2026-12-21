"""Pair commitment at ordinary development preplant clocks.

Each living player is linked to their nearest living teammate in XYZ.
Tarnview removes duplicate edges and supplies the same public and friendly
inputs. The presence of unmatched estimated step messages at a listener
is a proxy. No emitter identities or unseen enemy locations are model
inputs. Peer information assumes shared team telemetry.

Windows include later plants. Require no personal gunfire, opposing damage
in either direction, opposing kill or own death in the pair in ticks 1..63.
Earlier activity counts as a miss. Press means at least one firearm discharge
or opposing gun HP exchange by either player by +512. Clash is HP alone.
Single is one active player and no activity from the other, Joint both.
Split is Single with an HP exchange, Both is two players with HP exchanges.
Cross requires both exchange gun HP with a common enemy. Linked also requires
their first exchanges with that enemy to be within two seconds. Isolated
means the participant dies in Split. None of these outcomes establishes
intended support, retreat or abandonment. Short rounds are retained. Quiet = neither player fired, lost HP or had
sampled opponent presence in the past second. Cross and Linked do not
require shots by either player. Dual requires actual gun discharges by both,
Passive is Joint with at least one player not firing, Focus means both dealt
gun damage (possibly to different enemies). Rapid compares first Press
times within two seconds. Full means eight seconds of follow-up available.

Direct uses separate clipped ridge fits. Base, motion, stale, swap, team,
sound, wrong and lag are Tarnview features. Motion captures alignment and
relative displacement, stale and lag shift one second back, swap and wrong
substitute cyclic live teammates. Team pools anonymous estimated step-bin
occupancy over living allies. Sound adds listener assignment to team. Pace
adds movement interactions, front and back estimate static opening angles.
Sync tests simultaneous excess pulse timing over one second. Rotate shifts
one listener by 250ms within each half second. Older lags this block one
second. Only friendly information and public roster counts assumed. No
claim of actual perception or coordination.

Shape and Smooth refit on quiet pairs with mutually exclusive labels,
then recalibrate via three inner partitions grouped by series, respectively
with nonlinear and linear terms. Project nonnegative probabilities onto
a unit sum. Every outer test excludes its teams, map and tournament.
Partition holds Shape's activity mass fixed, splitting only between
single and joint for a three-class Brier score. Given_press diagnostics
train and evaluate conditional on actual timely activity. First calls at
the earliest qualifying clock per round, highest score then lowest slots.
Lead is median first activity and Delay target time in seconds on successes,
using first HP for isolated and split. First and nested_first full counts
are on successes. Detail counts apply to the whole stated subset.

Round is a separate friendly-only model fitted on quiet pairs. Round_
and Alive_ diagnostics show retrospective team wins and differences from
that forecast on fixed Shape alerts, not causal effects. Alive checks
both players surviving with observed follow-up through Delay seconds
after the later first Press. Positive gains favor the named model except
for calibration rows reporting observed minus predicted. Pointwise 95%
series bootstrap intervals condition on fits. Thresholds exploratory.
Local NPZ rows match Tarnview. Event ticks are outcomes only, relative to
the pause at 64 Hz, absent events 999. Shape and Friendly_win are defined
only for both_quiet. Unprefixed direct scores are Sync.
"""

import numpy as np
import pandas as pd
from bayview16 import fit
from defuseaudit16 import round_limits
from groveview16 import clock
from history16 import OUT, development
from rotateroute16 import bootstrap
from tarnview16 import inputs, take


def outcomes(d, t):
    r, i, j = t["r"], t["i"], t["j"]
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rep = np.full(group.max() + 1, len(d))
    np.minimum.at(rep, group, np.arange(len(d)))
    base = rep[group[r]]
    tick = clock(d)[r]
    log = np.load(OUT / "popfire-local.npz")["events"]
    rid, at, a, b, gun, kind, hp = log.T
    enemy = (a >= 0) & (b >= 0) & (a // 5 != b // 5)
    hit = (kind == 0) & (hp > 0) & enemy
    firearm = hit & (gun == 1)
    fire = (kind == 2) & (gun == 1) & (a >= 0)
    death = (kind == 1) & (b >= 0)
    stamp = 10**8

    def code(slot, other=0):
        return (rid * 100 + slot * 10 + other) * stamp + at

    def first(events, slot, other=0):
        q = (base * 100 + slot * 10 + other) * stamp + tick
        lag = np.r_[events, np.iinfo(np.int64).max][np.searchsorted(events, q, side="right")] - q
        return np.where(lag <= 512, lag, 999)

    issued = np.sort(code(a)[fire])
    taken = np.sort(code(b)[firearm])
    given = np.sort(code(a)[firearm])
    dead = np.sort(code(b)[death])
    other = np.sort(np.r_[code(b)[hit], code(a)[hit], code(a)[death & enemy]])
    shared = np.sort(np.r_[code(a, b)[firearm], code(b, a)[firearm]])
    out = {}
    foe = (1 - i // 5)[:, None] * 5 + np.arange(5)

    def player(prefix, slot):
        shot = first(issued, slot)
        hurt = first(taken, slot)
        deal = first(given, slot)
        died = first(dead, slot)
        clash = np.minimum(hurt, deal)
        pressure = np.minimum(clash, shot)
        activity = np.minimum.reduce((pressure, died, first(other, slot)))
        for name, value in zip(
            ["shot", "hurt", "deal", "dead", "clash", "press", "first"],
            [shot, hurt, deal, died, clash, pressure, activity],
            strict=True,
        ):
            out[prefix + name] = value
        duels = np.stack([first(shared, slot, k) for k in foe.T], 1)
        np.testing.assert_array_equal(duels.min(1), clash)
        return duels

    a1 = player("i", i)
    b1 = player("j", j)
    earliest = np.minimum(out["ifirst"], out["jfirst"])
    lead = earliest >= 64
    ia, ja = out["ipress"], out["jpress"]
    ih, jh = out["iclash"], out["jclash"]
    press = np.minimum(ia, ja)
    clash = np.minimum(ih, jh)
    cross = np.maximum(a1, b1)
    linked = np.where(abs(a1 - b1) <= 128, cross, 999).min(1)
    cross = cross.min(1)
    single = lead & (press <= 512) & (np.maximum(ia, ja) == 999)
    split = single & (clash <= 512)
    death = np.where(ia < ja, out["idead"], out["jdead"])
    out.update(earliest=earliest, cross_tick=cross, linked_tick=linked, full=round_limits(d)[r] >= 512)
    y = dict(
        press=lead & (press <= 512),
        clash=lead & (clash <= 512),
        single=single,
        split=split,
        joint=lead & (np.maximum(ia, ja) <= 512),
        both=lead & (np.maximum(ih, jh) <= 512),
        cross=lead & (cross <= 512),
        linked=lead & (linked <= 512),
        isolated=split & (death <= 512),
        early=~lead,
        rapid=lead & (abs(ia - ja) <= 128) & (np.maximum(ia, ja) <= 512),
        late=lead & (press > 192) & (press <= 512),
        soon=lead & (press <= 192),
        quiet_partner=split & (np.where(ia < ja, out["jfirst"], out["ifirst"]) == 999),
        backed=lead & (np.maximum(ia, ja) <= 512) & (clash <= 512),
    )
    dual = (out["ishot"] <= 512) & (out["jshot"] <= 512)
    focus = (out["ideal"] <= 512) & (out["jdeal"] <= 512)
    both_dead = (out["idead"] <= 512) & (out["jdead"] <= 512)
    y.update(
        dual=lead & dual,
        passive=y["joint"] & ~dual,
        focus=lead & focus,
        double_loss=y["joint"] & both_dead,
        escaped=y["joint"] & (out["idead"] > 512) & (out["jdead"] > 512),
    )
    assert np.all(y["joint"].astype(int) + single == y["press"])
    assert np.all(y["backed"].astype(int) + split == y["clash"])
    return y, out


def design(d, h):
    t, x, forms, deltas = inputs(d, h)
    r, i, j = t["r"], t["i"], t["j"]
    with np.load(OUT / "tarnview-local.npz") as z:
        for k in ("r", "i", "j", "seq"):
            np.testing.assert_array_equal(t[k], z[k])
    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        index = np.full((len(d), 10), -1)
        index[z["r"], z["j"]] = np.arange(len(z["r"]))
        rhythm = z["bits"]
    with np.load(OUT / "mapopen-local.npz") as z:
        probes = z["x"]
        lookup = np.full((len(d), 10), -1)
        lookup[z["r"], z["j"]] = np.arange(len(probes))

    def pair(a, b):
        return np.c_[np.minimum(a, b), np.maximum(a, b)]

    close = np.exp(-t["gap"] / 500)
    side = i < 5
    quiet = t["both_quiet"]

    def features(slot):
        pos = h[r, -1, slot]
        prev = h[r, -2, slot]
        delta = pos[:, :2] - prev[:, :2]
        heading = np.deg2rad(pos[:, 3])
        direction = np.c_[np.cos(heading), np.sin(heading)]
        pace = np.linalg.norm(delta, axis=1) / 125
        advance = (direction * delta).sum(1) / 125
        turn = np.cos(np.deg2rad(pos[:, 3] - prev[:, 3]))
        z = probes[lookup[r, slot]]
        first = np.c_[pace, advance, turn, pace < 0.1, pace > 0.7, pace * advance, turn * advance]
        return (
            first,
            z[:, 5:11] / [32, 32, 12, 32, 32, 12],
            z[:, 12:18] / [32, 32, 12, 32, 32, 12],
            rhythm[index[r, slot]],
        )

    a, ray, rev, left = features(i)
    b, ray2, rev2, right = features(j)
    np.testing.assert_array_equal(left[:, 0].sum(1), t["ibins"])
    np.testing.assert_array_equal(right[:, 0].sum(1), t["jbins"])

    def link(age, roll):
        u = left[:, age : age + 2].reshape(len(i), 8)
        v = right[:, age : age + 2].reshape(len(i), 8)
        if roll:
            v = np.roll(v.reshape(len(i), 2, 4), 2, axis=2).reshape(len(i), 8)
        same = (u & v).sum(1) / 4
        separate = (u ^ v).sum(1) / 4
        count = u.sum(1) / 4
        other = v.sum(1) / 4
        return np.c_[
            same,
            separate,
            same * close,
            same * side,
            same * quiet,
            separate * close,
            pair(a[:, :3] * count[:, None], b[:, :3] * other[:, None]),
        ]

    run = np.c_[pair(a, b), a[:, :3] * b[:, :3], side, close, quiet]
    state = np.c_[run * side[:, None], run * close[:, None], run * quiet[:, None]]
    add = dict(
        pace=state,
        front=pair(ray, ray2),
        back=pair(rev, rev2),
        sync=link(0, False),
        older=link(2, False),
        rotate=link(0, True),
    )

    def ids():
        offset = x.shape[1]
        result = {}
        for key, value in add.items():
            result[key] = np.arange(offset, offset + value.shape[1])
            offset += value.shape[1]
        return result

    cols = ids()

    def combine(key, *keys):
        return np.concatenate([forms[key], *(cols[k] for k in keys)])

    forms["pace"] = combine("sound", "pace")
    for key in ["front", "back"]:
        forms[key] = combine("pace", key)
    for key in ["sync", "older", "rotate"]:
        forms[key] = combine("front", key)
    t["unison"] = (left[:, 0] & right[:, 0]).sum(1)
    return t, np.column_stack([x, *add.values()]), forms


def refine(d, t, x, forms, y, rows, u):
    """A second-stage competing outcomes model fitted only inside the outer training fold."""
    from exactbridge16 import partners

    g = d.groupby(["series", "demo"]).ngroup().to_numpy()[t["r"]]
    _, ix, g = np.unique(g, return_index=True, return_inverse=True)
    sub = d.series.to_numpy()[t["r"][ix]]
    inner = pd.factorize(sub)[0] % 3
    q = t["both_quiet"]
    groups = [np.flatnonzero((g == k) & q) for k in range(len(ix))]
    several = y["both"] & ~y["linked"]
    handoff = y["joint"] & y["clash"] & ~y["both"]
    nohp = y["joint"] & ~y["clash"]
    categories = np.column_stack(
        [
            y["early"],
            ~y["press"] & ~y["early"],
            y["single"] & ~y["clash"],
            y["split"],
            nohp,
            handoff,
            several,
            y["linked"],
        ]
    ).astype(float)
    assert np.all(categories.sum(1) == 1)
    x = np.ascontiguousarray(x[:, forms["sync"]])
    gram = np.stack([x[k].T @ x[k] for k in groups])
    rhs = np.stack([x[k].T @ categories[k] for k in groups])
    reg = 20 * np.eye(x.shape[1])
    reg[0, 0] = 0

    def fitone(train):
        return np.linalg.solve(gram[train].sum(0) + reg, rhs[train].sum(0))

    def transform(z):
        early = z[:, 0]
        pair = z[:, 4:].sum(1)
        single = z[:, 2:4].sum(1)
        fight = single + pair
        clash = z[:, 3] + z[:, 5:].sum(1)
        return np.c_[
            np.ones(len(z)),
            z[:, 1:],
            early * pair,
            early * single,
            early * clash,
            early**2,
            pair**2,
            single**2,
            clash**2,
            early * pair**2,
            early * single**2,
            single * pair,
            np.maximum(0, early - 0.15),
            np.maximum(0, pair - 0.18),
            np.maximum(0, single - 0.3),
            np.maximum(0, fight - 0.45),
        ]

    def project(z):
        positive = np.maximum(z, 0)
        return positive / positive.sum(1, keepdims=True)

    def combine(z):
        return dict(
            early=z[:, 0],
            press=z[:, 2:].sum(1),
            clash=z[:, 3] + z[:, 5:].sum(1),
            single=z[:, 2:4].sum(1),
            split=z[:, 3],
            joint=z[:, 4:].sum(1),
            backed=z[:, 5:].sum(1),
            both=z[:, 6:].sum(1),
            linked=z[:, 7],
        )

    predictions = {k: np.full(categories.shape, np.nan) for k in ["quiet", "smooth", "shape"]}
    for train, test in partners(d, t["r"][ix], 0, "both", True):
        takeout = np.concatenate([groups[k] for k in np.flatnonzero(test)])
        pred = x[takeout] @ fitone(train)
        predictions["quiet"][takeout] = project(pred)
        ref = []
        answer = []
        for k in range(3):
            held = train & (inner == k)
            use = np.concatenate([groups[j] for j in np.flatnonzero(held)])
            ref.append(transform(x[use] @ fitone(train & ~held)))
            answer.append(categories[use])
        features = np.vstack(ref)
        actual = np.vstack(answer)
        testx = transform(pred)
        for name, width in [("smooth", 8), ("shape", features.shape[1])]:
            m = features[:, :width]
            ridge = np.eye(width) * 0.4
            ridge[0, 0] = 0
            beta = np.linalg.solve(m.T @ m + ridge, m.T @ actual)
            predictions[name][takeout] = project(testx[:, :width] @ beta)
    for z in predictions.values():
        assert np.isfinite(z[q]).all() and np.isnan(z[~q]).all()
        np.testing.assert_allclose(z[q].sum(1), 1)
    return {k: combine(v) for k, v in predictions.items()}


def alerts(d, t, y, u, p, rows):
    q = t["both_quiet"]
    r = t["r"]
    keys = ["press", "clash", "single", "split", "joint", "both", "linked"]
    ci = bootstrap(d, r[q])
    for k in keys:
        for model, ref in [("quiet", "sync"), ("shape", "quiet"), ("shape", "smooth"), ("shape", "sync")]:
            a = p[model][k][q]
            b = p[ref][k][q]
            v = (a - y[k][q]) ** 2
            w = (b - y[k][q]) ** 2
            rows.append(
                dict(
                    scope="refine",
                    target=k,
                    model=model,
                    ref=ref,
                    n=len(v),
                    brier=v.mean(),
                    baseline=w.mean(),
                    **ci(w - v),
                )
            )
    delays = dict(
        press=np.minimum(u["ipress"], u["jpress"]),
        clash=np.minimum(u["iclash"], u["jclash"]),
        joint=np.maximum(u["ipress"], u["jpress"]),
        both=np.maximum(u["iclash"], u["jclash"]),
        linked=u["linked_tick"],
    )
    delays.update(single=delays["press"], split=delays["clash"])
    cuts = dict(
        press=[0.45, 0.50, 0.55, 0.60],
        clash=[0.40, 0.45, 0.50],
        single=[0.35, 0.4, 0.45],
        joint=[0.20, 0.25, 0.3, 0.35],
        split=[0.25, 0.30],
        both=[0.1, 0.15],
        linked=[0.05, 0.1],
    )
    for model in ("quiet", "shape"):
        for key, thresholds in cuts.items():
            score = p[model][key]
            for cut in thresholds:
                k = take(t, q & (score >= cut), score)
                if len(k) < 20:
                    continue
                good = k[y[key][k]]
                ci = bootstrap(d, r[k])
                rows.append(
                    dict(
                        scope="nested_first",
                        target=key,
                        model=model,
                        ref="calibration",
                        n=len(k),
                        cut=cut,
                        estimate=score[k].mean(),
                        rate=len(good) / len(k),
                        observed=len(good),
                        false=len(k) - len(good),
                        possible=len(np.unique(t["seq"][q & y[key]])),
                        lead=np.median(u["earliest"][good]) / 64,
                        delay=np.median(delays[key][good]) / 64,
                        full=u["full"][good].sum(),
                        **{a: b[k].sum() for a, b in y.items()},
                        **ci(y[key][k] - score[k]),
                    )
                )


def diagnostic(d, t, x, spec, y, u, p, rows):
    """Separate imminent pair activity from the question of one versus both."""
    r = t["r"]
    q = t["both_quiet"]
    press = q & y["press"]
    target = {
        "joint": y["joint"],
        "linked": y["linked"],
        "dual": y["dual"],
        "passive": y["passive"],
        "focus": y["focus"],
        "double_loss": y["double_loss"],
    }
    ci = bootstrap(d, r[press])
    z = np.column_stack(list(target.values()))
    models = fit(d, r[press], x[press], z[press], spec)
    for col, key in enumerate(target):
        for model, ref in [
            ("motion", "base"),
            ("motion", "stale"),
            ("motion", "swap"),
            ("team", "motion"),
            ("sound", "team"),
            ("sound", "wrong"),
            ("sound", "lag"),
            ("sync", "sound"),
            ("sync", "front"),
            ("sync", "rotate"),
        ]:
            a = models[model][:, col]
            b = models[ref][:, col]
            va = (a - z[press, col]) ** 2
            vb = (b - z[press, col]) ** 2
            rows.append(
                dict(
                    scope="given_press",
                    target=key,
                    model=model,
                    ref=ref,
                    n=len(a),
                    estimate=a.mean(),
                    rate=z[press, col].mean(),
                    brier=va.mean(),
                    baseline=vb.mean(),
                    **ci(vb - va),
                )
            )
    # Diagnostics on prospectively selected calls. The label masks are
    # used after selection, and never to construct alerts.
    for key, cut in [("joint", 0.30), ("single", 0.40), ("clash", 0.45)]:
        score = p["shape"][key]
        calls = take(t, q & (score >= cut), score)
        for group, m in dict(
            calls=q,
            both=y["joint"],
            linked=y["linked"],
            single=y["single"],
            full=u["full"],
            near=t["gap"] <= 900,
            far=t["gap"] > 900,
            shared=(t["ibins"] * t["jbins"]) > 0,
            unison=t["unison"] > 0,
        ).items():
            k = calls[m[calls]]
            if len(k) == 0:
                continue
            good = k[y[key][k]]
            rows.append(
                dict(
                    scope="detail_" + group,
                    target=key,
                    cut=cut,
                    model="shape",
                    n=len(k),
                    observed=len(good),
                    rate=len(good) / len(k),
                    estimate=score[k].mean(),
                    full=u["full"][k].sum(),
                    **{a: b[k].sum() for a, b in y.items()},
                )
            )


def extend(d, t, y, u, p, rows):
    """Compare joint vs single probabilities conditional on the same prospective activity risk."""
    q = t["both_quiet"]
    r = t["r"]
    risk = p["shape"]["press"]
    for scope, m in dict(
        quiet=q, near=q & (t["gap"] <= 900), far=q & (t["gap"] > 900), shared=q & (t["unison"] > 0)
    ).items():
        actual = np.column_stack([y["joint"][m], y["single"][m], ~y["press"][m]])
        ci = bootstrap(d, r[m])

        def score(name, mask=m, truth=actual):
            z = p[name]
            a = z["joint"][mask]
            b = z["single"][mask]
            share = np.divide(a, a + b, out=np.full(len(a), 0.5), where=(a + b) > 0)
            prob = risk[mask]
            return np.sum((np.column_stack([share * prob, (1 - share) * prob, 1 - prob]) - truth) ** 2, axis=1)

        checks = {
            model: score(model)
            for model in ("motion", "base", "stale", "swap", "team", "sound", "wrong", "lag", "sync", "shape", "rotate")
        }
        for model, ref in [
            ("shape", "sync"),
            ("sound", "team"),
            ("sound", "wrong"),
            ("sound", "lag"),
            ("motion", "base"),
            ("motion", "swap"),
            ("sync", "rotate"),
        ]:
            a = checks[model]
            b = checks[ref]
            rows.append(
                dict(
                    scope="partition_" + scope,
                    target="joint",
                    model=model,
                    ref=ref,
                    n=len(a),
                    brier=a.mean(),
                    baseline=b.mean(),
                    **ci(b - a),
                )
            )


def consequence(d, t, x, spec, y, u, p, rows):
    """Forecast win using friendly inputs only. Outcome strata are retrospective."""
    r = t["r"]
    side = d.win.to_numpy()[r] == (t["i"] < 5)
    q = t["both_quiet"]
    forms = {k: spec[k] for k in ["base", "motion", "team", "sound", "lag", "wrong", "sync"]}
    held = fit(d, r[q], x[q], side[q, None], forms)
    rate = np.full(len(r), np.nan)
    rate[q] = held["sync"][:, 0]
    ci = bootstrap(d, r[q])
    for mod, ref in [
        ("motion", "base"),
        ("team", "motion"),
        ("sound", "team"),
        ("sound", "lag"),
        ("sound", "wrong"),
        ("sync", "sound"),
    ]:
        a = (side[q] - held[mod][:, 0]) ** 2
        b = (side[q] - held[ref][:, 0]) ** 2
        rows.append(
            dict(
                scope="round",
                target="win",
                model=mod,
                ref=ref,
                n=len(a),
                brier=a.mean(),
                baseline=b.mean(),
                **ci(b - a),
            )
        )
    first_out = np.minimum(u["ideal"], u["jdeal"])
    first_in = np.minimum(u["ihurt"], u["jhurt"])
    for key, cut in [("joint", 0.30), ("single", 0.40)]:
        score = p["shape"][key]
        calls = take(t, q & (score >= cut), score)
        for group, m in dict(
            all=q,
            joint=y["joint"],
            single=y["single"],
            early=y["early"],
            passive=y["passive"],
            dual=y["dual"],
            linked=y["linked"],
            alone=y["isolated"],
            joint_give=y["joint"] & (first_out < first_in),
            joint_take=y["joint"] & (first_in < first_out),
            single_give=y["single"] & (first_out < first_in),
            single_take=y["single"] & (first_in < first_out),
        ).items():
            k = calls[m[calls]]
            if len(k) < 20:
                continue
            rows.append(
                dict(
                    scope="round_" + group,
                    target=key,
                    cut=cut,
                    model="sync",
                    ref="win",
                    n=len(k),
                    observed=side[k].sum(),
                    rate=side[k].mean(),
                    estimate=rate[k].mean(),
                    **bootstrap(d, r[k])(side[k] - rate[k]),
                )
            )
    # Look for players killed too quickly to have an opportunity to fire.
    # Survival is post-cutoff, so these rows cannot evaluate a trigger or
    # estimate the effect of shooting.
    calls = take(t, q & (p["shape"]["joint"] >= 0.30), p["shape"]["joint"])
    engaged = calls[y["joint"][calls]]
    # Require both alive after the later player's first press.
    end = np.maximum(u["ipress"], u["jpress"])
    limit = np.minimum(round_limits(d)[r], 512)
    for lag in (0, 32, 64):
        follow = (np.minimum(u["idead"], u["jdead"]) > end + lag) & (limit >= end + lag)
        for name in ("dual", "passive"):
            k = engaged[(follow & y[name])[engaged]]
            if not len(k):
                continue
            rows.append(
                dict(
                    scope="alive_" + name,
                    target="joint",
                    cut=0.30,
                    model="sync",
                    ref="win",
                    n=len(k),
                    delay=lag / 64,
                    observed=side[k].sum(),
                    rate=side[k].mean(),
                    estimate=rate[k].mean(),
                    **bootstrap(d, r[k])(side[k] - rate[k]),
                )
            )
    return rate


def summarize(d, t, y, u, p, rows):
    r = t["r"]
    q = t["both_quiet"]
    close = t["gap"] <= 900
    active = (t["ibins"] + t["jbins"]) > 0
    shared = (t["ibins"] * t["jbins"]) > 0
    targets = ["press", "clash", "joint", "single", "both", "split", "isolated", "linked", "backed", "rapid"]
    pairs = [
        ("motion", "base"),
        ("motion", "stale"),
        ("motion", "swap"),
        ("team", "motion"),
        ("sound", "team"),
        ("sound", "wrong"),
        ("sound", "lag"),
        ("pace", "sound"),
        ("front", "pace"),
        ("front", "back"),
        ("sync", "front"),
        ("sync", "rotate"),
        ("sync", "older"),
    ]
    for name, mask in dict(
        all=r >= 0, quiet=q, near=q & close, far=q & ~close, active=q & active, shared=q & shared
    ).items():
        ci = bootstrap(d, r[mask])
        for key in targets:
            for model, ref in pairs:
                if name not in ("all", "quiet") and (
                    key not in ("press", "clash", "joint", "single") or model not in ("sound", "sync")
                ):
                    continue
                first = p[model][key][mask]
                a = (first - y[key][mask]) ** 2
                b = (p[ref][key][mask] - y[key][mask]) ** 2
                rows.append(
                    dict(
                        scope=name,
                        target=key,
                        model=model,
                        ref=ref,
                        n=len(a),
                        estimate=first.mean(),
                        rate=y[key][mask].mean(),
                        brier=a.mean(),
                        baseline=b.mean(),
                        **ci(b - a),
                    )
                )
    delays = dict(
        press=np.minimum(u["ipress"], u["jpress"]),
        clash=np.minimum(u["iclash"], u["jclash"]),
        joint=np.maximum(u["ipress"], u["jpress"]),
        both=np.maximum(u["iclash"], u["jclash"]),
        linked=u["linked_tick"],
        cross=u["cross_tick"],
    )
    for key in ("single", "split", "isolated", "backed", "rapid"):
        delays[key] = delays["press" if key == "single" else "clash" if key in ("split", "isolated") else "joint"]
    model = "sync"
    cuts = dict(
        press=[0.55, 0.60, 0.65, 0.70],
        clash=[0.40, 0.45, 0.5, 0.55],
        single=[0.35, 0.4, 0.45],
        joint=[0.20, 0.25, 0.3, 0.35],
        split=[0.25, 0.3, 0.35],
        both=[0.10, 0.15],
        linked=[0.05, 0.1],
        isolated=[0.15, 0.20],
        backed=[0.15, 0.20],
        rapid=[0.15, 0.20],
    )
    for name, mask in dict(quiet=q, active=q & active, near=q & close, far=q & ~close, shared=q & shared).items():
        for key, thresholds in cuts.items():
            if name not in ("quiet", "active") and key not in ("press", "clash", "single", "joint"):
                continue
            score = p[model][key]
            possible = len(np.unique(t["seq"][mask & y[key]]))
            for cut in thresholds:
                k = take(t, mask & (score >= cut), score)
                if len(k) < 20:
                    continue
                good = k[y[key][k]]
                if not len(good):
                    continue
                ci = bootstrap(d, r[k])
                rows.append(
                    dict(
                        scope="first_" + name,
                        target=key,
                        model=model,
                        ref="calibration",
                        n=len(k),
                        cut=cut,
                        estimate=score[k].mean(),
                        rate=len(good) / len(k),
                        observed=len(good),
                        false=len(k) - len(good),
                        possible=possible,
                        lead=np.median(u["earliest"][good]) / 64,
                        delay=np.median(delays[key][good]) / 64,
                        full=u["full"][good].sum(),
                        **{a: b[k].sum() for a, b in y.items()},
                        **ci(y[key][k] - score[k]),
                    )
                )


def run():
    d, h = development()[:2]
    t, x, spec = design(d, h)
    y, u = outcomes(d, t)
    with np.load(OUT / "tarnview-local.npz") as z:
        np.testing.assert_array_equal(u["earliest"], z["earliest"])
        np.testing.assert_array_equal(np.minimum(u["ihurt"], u["jhurt"]), z["impact"])
    keys = [k for k in y if k not in {"dual", "passive", "focus", "double_loss", "escaped"}]
    probs = fit(d, t["r"], x, np.column_stack([y[k] for k in keys]), spec)
    p = {k: dict(zip(keys, v.T, strict=True)) for k, v in probs.items()}
    rows = []
    summarize(d, t, y, u, p, rows)
    p.update(refine(d, t, x, spec, y, rows, u))
    alerts(d, t, y, u, p, rows)
    diagnostic(d, t, x, spec, y, u, p, rows)
    extend(d, t, y, u, p, rows)
    extra = {"shape_" + k: v for k, v in p["shape"].items()}
    extra["friendly_win"] = consequence(d, t, x, spec, y, u, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "umberview.csv", index=False, float_format="%.9g")
    np.savez_compressed(OUT / "umberview-local.npz", **t, **u, **p["sync"], **extra)


if __name__ == "__main__":
    run()
