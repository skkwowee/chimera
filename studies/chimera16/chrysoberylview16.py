"""Chrysoberyl. Which quiet teammate is worth watching a second in advance?

At Cerussite's half-second pause following preplant firearm injury,
rank surviving teammates of the recipient. Development only. Primary:
among injuries with two or more quiet helpers within 1400 units of the
injury, both with a possible anonymous gun cue and valid nav snaps,
compare choosing the highest predicted delayed clean minus delayed risk
against highest predicted delayed contact. Limit decisions to the two
nearest eligible helpers. Score realized delayed clean minus risk per
injury with an additional common lead rule: both choices score zero if
EITHER candidate fires, deals or takes gun damage or dies in ticks
1..63 after the pause. Early actions are never used to filter a forecast.
Thus a model cannot gain in this comparison by picking an already-engaged
player whose imminent loss fails the lead requirement. Report each
candidate's own lead and unrestricted risks separately.

Clean means dealing firearm HP to the original attacker, taking no such
damage from them, and surviving through tick 320 or round end. Risk means
taking that attacker's gun damage without hitting them. Contact is either
direction, including two-way exchanges. Late labels also require no own
action as above in the first 63 ticks. Stable requires delayed clean and
a positive future casualty balance for the injured side continuously from
+3s through +5s, keeping terminal counts. No claim of causal effects,
hearing, line of sight or actual communications. The predicted role is a
selection among observed people, not an instruction to substitute one for
another. Repeated injuries can overlap.

No private rival telemetry enters features. Friendly team reports,
pose, public roster and clip proxies through the pause only. Quiet means
no own gun discharge or incoming gun HP in the half second after impact
and no estimated opponent screen at ticks 0,8,16 relative to impact.
Estimate anonymous gun/step sectors from the final eight ticks to impact,
radii 2000/1100 and 30 degree bins, suppressing friendly overlaps. Screen
uses estimated FOV, wall, smoke and flash. A nominal quick access route
is the Cerussite static estimated distance to an open line on the marker.

Frozen holds aim and velocity features at impact with current roster and
health. Motion updates own action. Report adds possible bearing alignment
and friendly response. Wrong rotates the response to another live teammate
when possible; lag uses the prior half second of motion. Direct uses Cerussite navigation including current alignment
interactions. Aligned, fixed, stale, permute, gun and step share simpler
geometry stripped of directional interactions. Fixed drops response to
cues, stale and permute substitute lagged or reassigned yaw shifts only,
gun and step retain just one response channel. Motion timing remains as
a control. Reports are anonymous and do not identify the injured side's
attacker. All lag and receiver controls are refit. Signed deltas and Brier gains
use fixed predictions and 5000 series resamples. Strict holds out both
teams, event and map. Teams permits the same map. Maps excludes only map.

Secondary analyses:
- Broad includes two quiet teammates without distance or cue restrictions.
  Active drops quiet from primary. Steps uses the estimated step cue
  instead of gun and does not require valid nav. Own and surprise use
  the named candidate's own lead test alone. Surprise additionally debits
  immediate unanswered risk. Pair_call uses earliest eligible per round,
  different restricts to discordant names, active additionally requires
  delayed contact forecast >=.10 for the net preference.
- Open is first personal gunfire 1..5s after the pause, before incoming
  gun damage and death. It may or may not hit. Fired adds subsequently
  or simultaneously damaging the original attacker. Ready adds clean to
  open. Urgent is the corresponding opening in ticks 1..63. First_half,
  second_half, second and later use 1..32,33..63,64..127 and 128..320.
  First alerts use the earliest qualifying quiet helper in a round,
  highest score on ties. Median is seconds among hits. Score gives
  summed squared loss per injury. Quiet and timing use per-candidate
  Brier for all quiet helpers. Other gain values are rate differences,
  except first where intervals concern the actual positive rate.
- Hazard multiplies P(no early event) by a separate training-only
  conditional fit for later outcomes given no early event. Hybrid omits
  updated responses to anonymous bearings in the conditional fit, and
  no_update drops these in both fits. Stale_gate and wrong_gate change
  only the first stage and leave the conditional fit untouched. These
  are secondary diagnostic models and do not use future test eligibility.
"""

import numpy as np
import pandas as pd
from apatiteview16 import cosine, wrap
from camelliaview16 import first
from cassiteriteview16 import outcomes
from cerussiteview16 import design, geometry, labels
from dahliaview16 import forecast, norm
from foxgloveview16 import matrix
from history16 import OUT, development
from lazuliteview16 import assemble
from rotateroute16 import bootstrap


def targets(t, z, give, take, side):
    y = outcomes(t, z, give, take, side)
    b, k = z["b"], z["k"]
    ev = np.load(OUT / "popfire-local.npz")["events"]
    hp = ev[
        (ev[:, 5] == 0)
        & (ev[:, 4] == 1)
        & (ev[:, 2] >= 0)
        & (ev[:, 3] >= 0)
        & (ev[:, 2] // 5 != ev[:, 3] // 5)
        & (ev[:, 6] > 0)
    ]
    pos = (z["r"] * 10 + t["order"][b, k]) * 1000000 + z["clock"]
    items = np.sort((hp[:, 0] * 10 + hp[:, 2]) * 1000000 + hp[:, 1])
    give_any = np.r_[items, 10**15][np.searchsorted(items, pos + 1)] - pos
    lag = np.minimum.reduce([z["fire"], give_any, z["incoming"], z["dt"]])
    z.update(lag=lag, net=t["net"][b], won=side["win"][b])
    clear = lag >= 64
    np.testing.assert_array_equal(y["late"], y["clean"] & clear)
    # A later isolated first shot may hit on the discharge tick. It
    # must precede incoming firearm HP and any death, and must be by 5s.
    opens = (z["fire"] <= 320) & (z["fire"] < z["incoming"]) & (z["fire"] < z["dt"]) & (z["fire"] <= give_any)
    return dict(
        open=clear & opens,
        any_open=opens,
        urgent=(~clear) & opens,
        first_half=opens & (z["fire"] <= 32),
        second_half=opens & (z["fire"] > 32) & (z["fire"] < 64),
        second=clear & opens & (z["fire"] < 128),
        later=clear & opens & (z["fire"] >= 128),
        fired=clear & opens & (give <= 320),
        ready=clear & opens & y["clean"],
        clean=y["late"],
        risk=y["risk"] & clear,
        contact=y["contact"] & clear,
        stable=y["stable"] & clear,
        any_clean=y["clean"],
        any_risk=y["risk"],
        any_contact=y["contact"],
        early=~clear,
        late_win=y["late"] & side["win"][b],
    )


def features(t, z, x, f):
    b, k = z["b"], z["k"]
    was = t["was"][b, k]
    now = t["now"][b, k]
    old = t["old"][b, k]
    marker = t["origin"][b]

    def pool(v):
        total = np.zeros((len(t["r"]), v.shape[1]))
        np.add.at(total, b, v)
        return (total[b] - v) / 3

    idx = np.full((len(t["r"]), 5), -1)
    idx[b, k] = np.arange(len(b))
    opts = idx[b[:, None], (k[:, None] + np.arange(1, 6)) % 5]
    other = opts[np.arange(len(b)), (opts >= 0).argmax(1)]

    def bearing(diff):
        return np.degrees(np.arctan2(diff[:, 1], diff[:, 0]))

    def move(a, c):
        diff = c[:, :3] - a[:, :3]
        target = marker - c[:, :3]
        speed = norm(diff)
        return np.c_[
            np.exp(-norm(target) / 250),
            np.exp(-norm(target) / 800),
            speed / 125,
            (norm(target + diff) - norm(target)) / 125,
            speed < 15,
            cosine(c[:, 3] - a[:, 3]),
            cosine(bearing(target) - c[:, 3]),
            cosine(bearing(diff) - c[:, 3]) * (speed > 15),
        ]

    hit = t["j"][b] % 5
    static = np.c_[
        np.ones(len(b)),
        t["seconds"][b] / 100,
        t["count"][b],
        t["j"][b] < 5,
        t["present"][b],
        t["fatal"][b],
        t["dmg"][b] / 100,
        t["now"][b, hit, 5] / 100,
        t["ally"][b].sum(1),
        now[:, 5] / 100,
        now[:, 6] / 100,
        now[:, 7] / 5000,
        now[:, 5] < 50,
        now[:, 5] < 25,
        was[:, 8] > 0,
        was[:, 9],
        was[:, 14] > 0,
        t["signal"][b, k, :4][:, :, [0, 1, 3]].sum(1),
        t["sight"][b, :4, k].any(1),
    ]
    past = move(old, was)
    present = move(was, now)
    current = np.c_[
        t["active"][b, k][:, [0, 1, 3]],
        t["sight"][b, 4:, k].any(1),
        now[:, 14] > 0,
        z["ready"],
        now[:, 10],
        now[:, 11],
        now[:, 8].clip(0, 30) / 30,
    ]
    angles = t["sector"][b, k]
    noise = t["heard"][b, k]
    signals = np.c_[noise, cosine(angles) * noise, t["signal"][b, k, :3, 4:].sum(1)]

    def align(turn):
        change = (cosine(angles - turn[:, None]) - cosine(angles)) * noise
        turned = (cosine(angles - turn[:, None]) > 0.7) & noise
        absolute = was[:, 3, None] + angles
        peer = was[other, 3, None] + turn[other, None]
        overlap = cosine(absolute - peer) * noise * (other != np.arange(len(b)))[:, None]
        return np.c_[change, turned, overlap, overlap * turned, change * z["ready"][:, None]]

    delta = wrap(now[:, 3] - was[:, 3])
    real = align(delta)
    before = align(wrap(was[:, 3] - old[:, 3]))
    wrong = align(delta[other])
    dy = t["track"][b, k]
    phase = np.c_[
        abs(wrap(dy[:, 0] - was[:, 3])) / 180,
        abs(wrap(dy[:, 2] - dy[:, 0])) / 180,
        abs(wrap(dy[:, 3] - dy[:, 2])) / 180,
    ]

    # Friendly velocity and spacing relative to a second surviving helper.
    def pair(a, turn):
        dist = norm(a[other, :3] - a[:, :3])
        facing = cosine(bearing(a[other, :3] - a[:, :3]) - a[:, 3])
        active = other != np.arange(len(b))
        return (
            np.c_[
                np.exp(-dist / 500),
                facing,
                cosine(a[:, 3] - a[other, 3]),
                cosine(turn - turn[other]),
                np.exp(-dist / 500) * facing,
            ]
            * active[:, None]
        )

    geo = x[:, np.setdiff1d(f["reach"], f["base"])]
    # Geometry without Cerussite's embedded alignment interactions.
    terrain = np.c_[
        z["line"],
        z["valid"],
        z["cover"],
        np.exp(-z["route"] / 650),
        np.exp(-z["reach"] / 650),
        z["reach"] <= 250,
        z["reach"] < 500,
        z["rank_r"] / 4,
        z["rank_d"] / 4,
        z["rank"] / 4,
    ]

    def channel(data, u):
        return data[:, u::2]

    only_gun = channel(real, 1)
    only_step = channel(real, 0)
    blocks = dict(
        terrain=terrain,
        gun=np.c_[only_gun, pool(only_gun)],
        step=np.c_[only_step, pool(only_step)],
        static=np.c_[static, past, pool(past)],
        event=np.c_[signals, pool(signals)],
        move=np.c_[current, present, phase, pool(current), pool(present), pair(now, delta)],
        extra=np.c_[t["signal"][b, k, 4:, 4:].sum(1), pool(t["signal"][b, k, 4:, 4:].sum(1))],
        reaction=np.c_[real, pool(real)],
        prior=np.c_[before, pool(before)],
        swap=np.c_[wrong, pool(wrong)],
        nav=geo,
    )
    base = "static event move extra"
    forms = dict(
        frozen="static event",
        motion="static move",
        report=base + " reaction",
        prior=base + " prior",
        wrong=base + " swap",
        direct=base + " reaction nav",
        control=base + " nav",
        fixed=base + " terrain",
        aligned=base + " reaction terrain",
        permute=base + " swap terrain",
        stale=base + " prior terrain",
        gun=base + " gun terrain",
        step=base + " step terrain",
    )
    m, forms = matrix(blocks, forms)
    m /= 1.25
    m[:, forms["aligned"][0]] = 1
    return m, forms


def separate(d, z, m, forms, y):
    # Conditional clock refit on the training portion only. Predict all
    # rows of every held demo regardless of the realized lead.
    from exactbridge16 import partners

    key = d.groupby(["series", "demo"]).ngroup().to_numpy()[z["r"]]
    _, idx, g = np.unique(key, return_index=True, return_inverse=True)
    r = z["r"][idx]
    arena = d["map"].to_numpy()[r]
    ix = [np.flatnonzero((g == u) & ~y["early"]) for u in range(len(idx))]
    targets = ["clean", "risk", "contact", "open", "stable"]
    labels = np.column_stack([y[key] for key in targets]).astype(float)
    gram = np.stack([m[a].T @ m[a] for a in ix])
    cross = np.stack([m[a].T @ labels[a] for a in ix])
    for split, p in forecast(d, z, m, forms, y):
        folds = (
            [(arena != key, arena == key) for key in np.unique(arena)]
            if split == "maps"
            else list(partners(d, r, 0, "both", split == "strict"))
        )
        conditional = {}
        for family in ("aligned", "fixed"):
            stage = np.zeros_like(labels)
            c = forms[family]
            assert np.all(m[:, c[0]] == 1)
            for tr, te in folds:
                penalty = 25 * np.eye(len(c))
                penalty[0, 0] = 0
                w = np.linalg.solve(gram[tr].sum(0)[np.ix_(c, c)] + penalty, cross[tr].sum(0)[c])
                stage[te[g]] = (m[te[g]][:, c] @ w).clip(0, 1)
            conditional[family] = stage
        for name, gate, branch in (
            ("hazard", "aligned", "aligned"),
            ("hybrid", "aligned", "fixed"),
            ("no_update", "fixed", "fixed"),
            ("stale_gate", "stale", "fixed"),
            ("wrong_gate", "permute", "fixed"),
        ):
            stage = conditional[branch] * (1 - p[gate]["early"][:, None])
            p[name] = dict(zip(targets, stage.T, strict=True))
        yield split, p


def pairs(z, source):
    b = z["b"]
    ix = np.flatnonzero(source)
    if not len(ix):
        return np.empty((0, 2), int)
    a = ix[np.lexsort((z["k"][ix], z["gap"][ix], b[ix]))]
    firsts = np.flatnonzero(np.r_[True, np.diff(b[a]) != 0])
    ok = np.diff(np.r_[firsts, len(a)]) >= 2
    return a[firsts[ok, None] + np.arange(2)]


def choices(d, t, z, y, p, split, rows):
    b = z["b"]
    eligible = z["valid"] & z["noise"] & (z["gap"] <= 1400)
    for part, flag in dict(
        primary=eligible & z["quiet"],
        broad=z["quiet"],
        active=eligible,
        steps=t["heard"][b, z["k"], 0] & z["quiet"] & (z["gap"] <= 1400),
    ).items():
        duo = pairs(z, flag)
        if len(duo) < 20:
            continue
        assert (b[duo[:, 0]] == b[duo[:, 1]]).all()
        same = (z["lag"][duo] >= 64).all(1)

        def choose(q, duo=duo):
            return duo[np.arange(len(duo)), q[duo].argmax(1)]

        main = p["direct"]
        adjusted = main["clean"] - main["risk"]
        scores = {key: v["clean"] - v["risk"] for key, v in p.items()}
        scores.update(
            near=-z["gap"],
            access=-z["reach"] - z["gap"] * 0.00001,
            opportunity=main["contact"],
            plain=main["clean"],
            unrestricted=main["any_clean"] - main["any_risk"],
            half=main["clean"] - 0.5 * main["risk"],
            cost=main["clean"] - main["any_risk"],
        )
        # Equal scores favor the nearest helper. Repeated injuries may overlap.
        ref = choose(scores["opportunity"])
        net = y["clean"] * 1.0 - y["risk"]
        ci = bootstrap(d, z["r"][ref])
        for model, score in scores.items():
            if model in ("stale", "permute", "step", "gun", "fixed", "no_update", "stale_gate", "wrong_gate"):
                continue
            if part != "primary" and model not in ("direct", "near", "unrestricted", "plain"):
                continue
            selected = choose(score)
            for name, qualified, value in (
                ("shared", same, net),
                ("own", np.ones(len(ref), bool), net),
                ("stable", same, y["stable"] * 1.0),
                ("surprise", np.ones(len(ref), bool), y["clean"] * 1.0 - y["any_risk"]),
            ):
                if (part != "primary" or split != "strict") and name != "shared":
                    continue
                result = value[selected] * qualified
                reference = value[ref] * qualified
                rows.append(
                    dict(
                        scope=part,
                        split=split,
                        label=name,
                        model=model,
                        reference="opportunity",
                        n=len(ref),
                        both=same.sum(),
                        different=(ref != selected).sum(),
                        rate=result.mean(),
                        peer=reference.mean(),
                        hits=(y["clean"][selected] & qualified).sum(),
                        risk=(y["risk"][selected] & qualified).sum(),
                        peer_hits=(y["clean"][ref] & qualified).sum(),
                        peer_risk=(y["risk"][ref] & qualified).sum(),
                        stable=(y["stable"][selected] & qualified).sum(),
                        early=y["early"][selected].sum(),
                        immediate=(y["any_risk"][selected] & y["early"][selected]).sum(),
                        **ci(result - reference),
                    )
                )
            if model != "direct":
                continue
            for alt in (
                "near",
                "plain",
                "motion",
                "frozen",
                "prior",
                "wrong",
                "report",
                "unrestricted",
                "control",
                "aligned",
                "permute",
                "stale",
            ):
                choice = choose(scores[alt])
                gap = (net[selected] - net[choice]) * same
                rows.append(
                    dict(
                        scope="comparison_" + part,
                        split=split,
                        label="shared",
                        model=model,
                        reference=alt,
                        n=len(ref),
                        both=same.sum(),
                        different=(choice != selected).sum(),
                        **ci(gap),
                    )
                )
            if split != "strict" or part != "primary":
                continue
            changed = selected != ref
            for name, mask in dict(
                initial=np.ones(len(ref), bool), different=changed, active=changed & (main["contact"][selected] >= 0.10)
            ).items():
                ids = first(z["r"][ref], z["clock"][ref], adjusted[selected], mask)
                if not len(ids):
                    continue
                u = selected[ids]
                v = ref[ids]
                common = same[ids]
                wins = y["clean"][u] & common
                rows.append(
                    dict(
                        scope="pair_call",
                        split=split,
                        label="shared",
                        model=model,
                        reference=name,
                        n=len(ids),
                        different=changed[ids].sum(),
                        both=common.sum(),
                        hits=wins.sum(),
                        risk=(y["risk"][u] & common).sum(),
                        stable=(y["stable"][u] & common).sum(),
                        early=y["early"][u].sum(),
                        peer_hits=(y["clean"][v] & common).sum(),
                        peer_risk=(y["risk"][v] & common).sum(),
                        median=np.median(z["give"][u[wins]]) / 64 if wins.any() else np.nan,
                        **bootstrap(d, z["r"][u])((net[u] - net[v]) * common),
                    )
                )
                if name == "different":
                    for good in ((wins & z["won"][u]), (y["risk"][u] & common)):
                        ii = np.flatnonzero(good)
                        if not len(ii):
                            continue
                        best = ii[(adjusted[u[ii]] - adjusted[v[ii]]).argmax()]
                        a = np.array([u[best], v[best]])
                        j = b[a[0]]
                        row = d.iloc[z["r"][a[0]]]
                        print(
                            row.demo,
                            row["round"],
                            t["seconds"][j],
                            "victim/helper/alternative",
                            t["j"][j] + 1,
                            t["order"][j, z["k"][a]] + 1,
                            "lag",
                            z["lag"][a],
                            "p",
                            main["clean"][a],
                            main["risk"][a],
                            "gap",
                            z["gap"][a],
                            "turn",
                            z["turn"][a],
                            "sector",
                            z["sector"][a],
                            "give",
                            z["give"][a],
                            "take",
                            z["take"][a],
                            "net",
                            z["net"][a],
                            "win",
                            z["won"][a],
                            "stable",
                            y["stable"][a],
                        )


def audit(d, t, z, y, p, split, rows):
    # Explicit competing timing: selecting a candidate who fires before
    # taking opposing HP. Early openings are failures for delayed targets.
    eligible = z["quiet"] & z["valid"] & z["noise"] & (z["gap"] <= 1400)
    pair = pairs(z, eligible)
    ids = np.arange(len(pair))
    both = (z["lag"][pair] >= 64).all(1)
    assert len(pair) > 0
    q = p["aligned"]
    ci = bootstrap(d, z["r"][pair[:, 0]])

    def pick(v):
        return pair[ids, v[pair].argmax(1)]

    selected = pick(q["open"])
    controls = dict(
        hazard=pick(p["hazard"]["open"]),
        untimed=pick(q["any_open"]),
        nearest=pick(-z["gap"]),
        contact=pick(q["contact"]),
        frozen=pick(p["frozen"]["open"]),
        prior=pick(p["stale"]["open"]),
        wrong=pick(p["permute"]["open"]),
        motion=pick(p["motion"]["open"]),
    )
    for name, other in controls.items():
        for label in ("open", "fired", "ready"):
            v = y[label]
            a = v[selected] & both
            c = v[other] & both
            rows.append(
                dict(
                    scope="open_pair",
                    split=split,
                    model="aligned",
                    reference=name,
                    label=label,
                    n=len(pair),
                    different=(selected != other).sum(),
                    hits=a.sum(),
                    peer_hits=c.sum(),
                    both=both.sum(),
                    early=y["early"][selected].sum(),
                    risk=(y["risk"][selected] & both).sum(),
                    **ci(a * 1.0 - c),
                )
            )
    for source, cut in [(key, value) for key in ("aligned", "hazard", "hybrid") for value in (0.30, 0.40, 0.50)]:
        v = p[source]["open"]
        a = first(z["r"], z["clock"], v, z["quiet"] & (v >= cut))
        if len(a) < 20:
            continue
        selected = y["open"][a]
        rows.append(
            dict(
                scope="first",
                split=split,
                model=source,
                label="open",
                cut=cut,
                n=len(a),
                hits=selected.sum(),
                risk=y["risk"][a].sum(),
                ready=y["ready"][a].sum(),
                fired=y["fired"][a].sum(),
                early=y["early"][a].sum(),
                stable=y["stable"][a].sum(),
                rate=selected.mean(),
                pred=v[a].mean(),
                median=np.median(z["fire"][a[selected]]) / 64 if selected.any() else np.nan,
                **bootstrap(d, z["r"][a])(selected * 1.0),
            )
        )
    # Geometry-held score comparisons for anonymous cue assignment
    # among already-quiet helpers only. Each candidate gets one vote.
    ids = np.flatnonzero(z["quiet"])
    stats = bootstrap(d, z["r"][ids])
    for label in (
        "early",
        "urgent",
        "first_half",
        "second_half",
        "second",
        "later",
        "open",
        "ready",
        "fired",
        "contact",
        "clean",
        "risk",
    ):
        v = y[label][ids]
        pred = q[label][ids]
        for alt in ("frozen", "motion", "fixed", "permute", "stale", "gun", "step"):
            if label in ("first_half", "second_half", "second", "later") and alt not in ("fixed", "permute", "stale"):
                continue
            loss = (v - pred) ** 2
            ref = (v - p[alt][label][ids]) ** 2
            rows.append(
                dict(
                    scope="quiet",
                    split=split,
                    label=label,
                    model="aligned",
                    reference=alt,
                    n=len(ids),
                    hits=v.sum(),
                    rate=v.mean(),
                    pred=pred.mean(),
                    loss=loss.mean(),
                    **stats(ref - loss),
                )
            )


def evaluate(d, t, z, y, p, split, rows):
    b = z["b"]
    n = len(t["r"])
    ci = bootstrap(d, t["r"])
    for label in ("contact", "clean", "risk", "early", "stable"):
        v = y[label]
        loss = {name: np.bincount(b, (v - q[label]) ** 2) for name, q in p.items() if label in q}
        for model, ref in (
            ("report", "motion"),
            ("report", "wrong"),
            ("report", "prior"),
            ("report", "frozen"),
            ("direct", "report"),
            ("direct", "control"),
        ):
            rows.append(
                dict(
                    scope="score",
                    split=split,
                    label=label,
                    model=model,
                    reference=ref,
                    n=n,
                    hits=v.sum(),
                    rate=v.sum() / n,
                    pred=p[model][label].sum() / n,
                    loss=loss[model].mean(),
                    **ci(loss[ref] - loss[model]),
                )
            )
    # Earliest per round from the larger quiet risk set. Thresholds fixed
    # per individual, with no requirement that a teammate also qualifies.
    for label, cutoffs in (("clean", (0.05, 0.08)), ("risk", (0.04, 0.07)), ("contact", (0.10, 0.15))):
        v = y[label]
        q = p["direct"][label]
        for cut in cutoffs:
            a = first(z["r"], z["clock"], q, z["quiet"] & (q >= cut))
            if len(a) < 10:
                continue
            lag = {"clean": z["give"], "risk": z["take"], "contact": np.minimum(z["give"], z["take"])}[label]
            hits = a[v[a]]
            rows.append(
                dict(
                    scope="first",
                    split=split,
                    label=label,
                    model="direct",
                    cut=cut,
                    n=len(a),
                    hits=v[a].sum(),
                    rate=v[a].mean(),
                    pred=q[a].mean(),
                    stable=y["stable"][a].sum(),
                    early=y["early"][a].sum(),
                    median=np.median(lag[hits]) / 64 if len(hits) else np.nan,
                    **bootstrap(d, z["r"][a])(v[a].astype(float)),
                )
            )
    ids = np.flatnonzero(z["quiet"])
    stats = bootstrap(d, z["r"][ids])
    for key in p["hazard"]:
        val = y[key][ids]
        v = p["hazard"][key][ids]
        for name in ("fixed", "aligned", "hybrid"):
            ref = p[name][key][ids]
            rows.append(
                dict(
                    scope="timing",
                    split=split,
                    label=key,
                    model="hazard",
                    reference=name,
                    n=len(ids),
                    rate=val.mean(),
                    pred=v.mean(),
                    loss=np.mean((v - val) ** 2),
                    **stats((ref - val) ** 2 - (v - val) ** 2),
                )
            )
    for key in ("open", "risk", "contact", "clean"):
        val = y[key][ids]
        v = p["hybrid"][key][ids]
        for name in ("no_update", "stale_gate", "wrong_gate", "fixed"):
            ref = p[name][key][ids]
            rows.append(
                dict(
                    scope="timing",
                    split=split,
                    label=key,
                    model="hybrid",
                    reference=name,
                    n=len(ids),
                    rate=val.mean(),
                    pred=v.mean(),
                    loss=np.mean((v - val) ** 2),
                    **stats((ref - val) ** 2 - (v - val) ** 2),
                )
            )
    choices(d, t, z, y, p, split, rows)
    audit(d, t, z, y, p, split, rows)


def main():
    d = development()[0]
    t = assemble(d)
    b, k = np.where(t["ally"])
    _, give, take, side = labels(d, t, b, k)
    x, f, z = design(t, b, k, *geometry(d, t, b, k))
    m, forms = features(t, z, x, f)
    y = targets(t, z, give, take, side)
    print(len(t["r"]), len(np.unique(t["r"])), len(b), {name: int(v.sum()) for name, v in y.items()})
    rows = []
    for split, p in separate(d, z, m, forms, y):
        evaluate(d, t, z, y, p, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "chrysoberylview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
