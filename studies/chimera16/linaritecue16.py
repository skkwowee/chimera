"""Linarite. Which side lands the first damage in an opening?

Exploratory spectator forecasts on Roselite development clocks. The
shooter has made their first eligible miss 1..16 ticks after an
opposing kill and has a living teammate. Choose the rival with the largest projected peak of
alignment times proximity on a smoke-adjusted open ray to the shooter.
Roselite forecasts six horizons up to one second using only information
through the miss. No claim of perceived cues or causal interventions.

Forecast first opposing firearm damage involving that rival and any
living member of the shooter's side within 64 ticks or to round end.
Take means rival hits that member, Give means the reverse. Split ties
across members, then directions within each member. Include no damage.
Roselite Early supplies a fixed opportunity and counterpart model.
A separate logit learns damage direction on first-exchange pairs in
training, one row per tied member. Test every possible pair and multiply
by its forecast mass. Score all 21 outcomes, the direction totals and
the teammate totals excluding the shooter with no future selection.
Conditional scores the direction for the actual member, averaging ties.
Helper restricts this diagnostic to exchanges with a teammate first,
no shooter tie and at least two possible teammates.

Base gives the direction logit Roselite Early, including bidirectional
six-degree alignment, recent member activity, equipment, health, and
opening lines. Broad adds both current exp(-angle/25) terms and Narrow
uses two degrees. Stale uses Broad at the preceding stride pose. Swap
cycles Broad among living members including the shooter. Other replaces
the rival with a different living rival where possible. Angles in
degrees using the displacement between player origins with a fixed
minus 16 vertical offset approximating eye-to-torso bearing. Stale_view
holds current positions but uses previous headings. Stale_position
uses previous positions at current headings. Rival and Member add
only their own side's Broad term. Angular weights decay continuously. Turn uses 2, 6 and 25 degrees at both
poses. Stride spans 8..24 ticks or falls back to current pose.

Mixed adds speed, crouch, priority rival reports and directed gun damage
history for this pair to Turn. Use ages of rival gun reports, opposing
gun damage given and taken and opposing kills of any type, with 5, 18
and 64 tick exponentials and indicators for now and within 6 ticks.
Use the same age transform for pair damage. Delayed ends these additions
32 ticks earlier. Cross substitutes a different rival for all Mixed
additions. Cycle rotates Mixed additions among living members. No_move
omits speed and crouch. No_history removes report and pair damage terms.
Damage keeps only the pair history component of reports. Report keeps
only the rival history. All are refits. Fixed transfers the Mixed fit to Cycle at test.

Direct fits one masked choice among five members times two directions
and no exchange using the same pooled gate inputs as Early and signed
Mixed features for direction. Integrate all forecasts against common
training-only branch prices for shooter death, rival death in the same
window and eventual shooter-side win. Compare to a resource model, to
Roselite Early without direction, and to Raw predicting outcomes from
the same gate features and pooled Mixed additions. Oracle observes
the future branch at scoring as a hindsight diagnostic only.

Strict excludes both teams, event and map. Teams permits the same map.
Maps excludes only map. First selects earliest qualifying miss per round
before any future filters. Other_available requires two living rivals.
Positive Brier differences favor the second design. Joint sums squared
errors over all states. Unadjusted 10,000-draw series bootstrap with
fixed forecasts. Calibration and first crossing per round give predicted
and observed credit. Name a member and damage direction. Any positive
credit counts as a hit in alert counts. Lead in seconds at 64 Hz on
correct alerts. The angular panel groups all clocks by the larger
of the current shooter and rival alignment errors. Examples chosen
after scoring.
"""

import numpy as np
import pandas as pd
import roselitecue16 as r
from roselitecue16 import choice, development, e, g, m, p


def slots(z):
    return np.repeat(z[:, None, :], 10, axis=1)


def cat(*values):
    return np.concatenate(values, axis=2)


def rotate(mask):
    rank = np.argsort(~mask, axis=1, kind="stable")
    prev = (np.argsort(rank, axis=1) - 1) % mask.sum(1, keepdims=True).clip(1)
    earlier = np.take_along_axis(rank, prev, axis=1)
    own = np.arange(10)[None, :]
    assert not ((earlier == own) & mask & (mask.sum(1, keepdims=True) > 1)).any()
    return np.where(mask, earlier, own)


def labels(b):
    hit = b["hit"]
    y = b["truth"]
    first = b["lag"][:, None]
    take = (b["given"] == first).astype(float) * hit[:, None]
    give = (b["received"] == first).astype(float) * hit[:, None]
    assert ((y == 0) | ((take + give) > 0)).all()
    dy = take / (take + give).clip(1)
    truth = np.c_[y * dy, y * (1 - dy), ~hit]
    np.testing.assert_allclose(truth.sum(1), 1)
    b.update(joint=truth, direction=dy, tied=(truth > 0).sum(1) > 1)
    print(
        "take, give, none",
        truth[:, :10].sum(),
        truth[:, 10:20].sum(),
        truth[:, 20].sum(),
        "teammate",
        (y * dy * b["ally"]).sum(),
        (y * (1 - dy) * b["ally"]).sum(),
        "ties",
        b["tied"].sum(),
        flush=True,
    )


def histories(b):
    events = r.f.k.events()
    pair = 100 * b["r"][:, None]
    slot = np.arange(10)[None, :]

    def ages(key, lane, delay):
        arr = events[key]
        at = lane * 10**7 + b["t"][:, None] - delay
        ix = np.searchsorted(arr, at, side="right") - 1
        t = np.where(ix >= 0, at - arr[ix.clip(0)], 999).clip(0, 999)
        return np.stack([np.exp(-t / a) for a in (5, 18, 64)] + [(t == 0), (t <= 6)], axis=2)

    def history(v, delay=0):
        rival = v[:, None]
        common = cat(*[ages(name, pair + rival, delay) for name in ("shot", "give", "take", "kill")])
        return cat(
            slots(common[:, 0]),
            ages("pair", pair + rival * 10 + slot, delay),
            ages("pair", pair + slot * 10 + rival, delay),
        )

    return history


def bearings(u):
    pos, view = r.position(u[:, None], 0)
    delta = pos[:, None] - pos[:, :, None]
    delta[:, :, :, 2] -= 16
    dist = np.linalg.norm(delta, axis=-1).clip(1)
    return np.degrees(np.arccos(((delta * view[:, :, None]).sum(3) / dist).clip(-1, 1)))


def dataset(base):
    b, forms = r.dataset(base)
    labels(b)
    i = b["ix"]
    ids = np.arange(len(i))
    rival = b["priority"]
    priority = ids, rival
    x, x0, enemy, _ = r.poses(base)
    x, x0, enemy = x[i], x0[i], enemy[i]
    assert enemy[priority].all()
    other = rotate(enemy)[priority]
    b["other_available"] = other != rival
    shift = rotate(b["valid"])

    def cycle(u):
        return u[ids[:, None], shift]

    speed = np.linalg.norm(x[:, :, :3] - x0[:, :, :3], axis=2) / base["pose_lag"][i, None].clip(1)
    pose = np.stack([np.exp(-speed), np.exp(-speed / 0.1), x[:, :, 11]], 2)

    def motion(v):
        return cat(pose, slots(pose[ids, v]))

    def angles(u, v):
        return np.stack([np.exp(-z / t) for z in (u[ids, v], u[ids, :, v]) for t in (2, 6, 25)], 2)

    old, now = bearings(x0), bearings(x)
    lagged_heading = x.copy()
    lagged_heading[:, :, 3:5] = x0[:, :, 3:5]
    lagged_body = x.copy()
    lagged_body[:, :, :3] = x0[:, :, :3]
    previous, current = angles(old, rival), angles(now, rival)
    broad = current[:, :, [2, 5]]
    narrow = current[:, :, [0, 3]]
    turn = cat(previous, current)
    history = histories(b)
    move = motion(rival)
    reports = history(rival)
    mixed = cat(reports, turn, move)
    cross = cat(history(other), angles(old, other), angles(now, other), motion(other))
    w, z = forms["early"]
    w0 = cat(w, slots(b["core"][:, -2:]))
    extras = dict(
        broad=broad,
        narrow=narrow,
        stale=previous[:, :, [2, 5]],
        swap=cycle(broad),
        stale_view=angles(bearings(lagged_heading), rival)[:, :, [2, 5]],
        stale_position=angles(bearings(lagged_body), rival)[:, :, [2, 5]],
        other=angles(now, other)[:, :, [2, 5]],
        turn=turn,
        mixed=mixed,
        delayed=cat(history(rival, 32), turn, move),
        cross=cross,
        cycle=cycle(mixed),
        no_move=cat(reports, turn),
        no_history=cat(turn, move),
        damage=cat(turn, move, reports[:, :, 20:]),
        report=cat(turn, move, reports[:, :, :20]),
        rival=broad[:, :, :1],
        member=broad[:, :, 1:],
    )
    np.testing.assert_allclose(mixed[other == rival], cross[other == rival])
    np.testing.assert_allclose(w[:, :, 1:3], current[:, :, [1, 4]], atol=1e-5)
    b.update(angles=broad)
    features = {name: cat(w0, u) for name, u in extras.items()}
    features["base"] = w0
    pooled = np.c_[z, (mixed * b["valid"][:, :, None]).max(1), mixed[ids, b["actor"]]]
    return b, w, z, pooled, features


def direct_design(b, w, feature):
    # Compact to the shooter's five slots for the ten-alternative choice.
    ids = np.arange(len(w))
    team = 5 * (b["actor"] // 5)[:, None] + np.arange(5)[None, :]
    slot = ids[:, None], team
    common = w[slot]
    signed = cat(feature[slot], np.ones_like(common[:, :, :1]))
    design = np.concatenate([cat(common, signed), cat(common, -signed)], axis=1)
    cols = np.c_[team, 10 + team]
    lab = b["joint"][ids[:, None], cols]
    live = b["valid"][slot]
    np.testing.assert_allclose(lab.sum(1), b["hit"])
    return design, lab, np.c_[live, live], cols


def values(b, tr, te):
    raw = b["core"]
    own = (np.arange(10)[None, :] == b["actor"][:, None])[:, :, None].astype(float)
    role = cat(own, b["ally"][:, :, None], b["candidate"] * 0.5) * 4
    sign = cat(own, np.ones_like(own)) * 4
    terms = np.concatenate([cat(role, sign), cat(role, -sign)], 1)
    observed = (terms[tr] * b["joint"][tr, :-1, None]).sum(1)
    x, st = m.transform(raw, tr)
    xx = st(raw[te])
    coef = np.column_stack([m.logistic(np.c_[x, observed], yy, penalty=80) for yy in b["outcome"][tr].T])
    zz = xx @ coef[: x.shape[1]]
    contact = zz[:, None, :] + terms[te] @ coef[x.shape[1] :]
    return m.expit(np.concatenate((contact, zz[:, None, :]), axis=1))


def fit(b, w, z, pooled, features, cv, wide):
    y = b["truth"]
    live = b["valid"]
    hit = b["hit"]
    truth = b["joint"]
    gate = np.zeros(len(y))
    assign = np.zeros_like(y)
    raw = np.zeros_like(b["outcome"])
    resources = np.zeros_like(raw)
    roselite = np.zeros((len(y), 11, 3))
    prices = np.zeros((len(y), 21, 3))
    direction = {}
    if wide:
        design, lab, legal, cols = direct_design(b, w, features["mixed"])
        direct = np.zeros_like(truth)
    for tr, te in zip(*cv, strict=True):
        if not te.any():
            continue
        data = tr & hit
        coeff = choice(w[data], y[data], live[data], 10)
        assign[te] = coeff(w[te], live[te])
        x, st = m.transform(z, tr)
        gate[te] = m.expit(st(z[te]) @ m.logistic(x, hit[tr], penalty=120))
        q, slot = np.where((y > 0) & tr[:, None])
        for key, feature in features.items():
            if not wide and key not in (
                "base",
                "broad",
                "narrow",
                "stale",
                "swap",
                "other",
                "mixed",
                "turn",
                "cycle",
                "delayed",
                "cross",
            ):
                continue
            a = feature[q, slot]
            x, st = m.transform(a, np.arange(len(q)))
            c = m.logistic(x, b["direction"][q, slot], penalty=120)
            tests = {key: feature}
            if key == "mixed":
                tests["fixed"] = features["cycle"]
            for name, v in tests.items():
                test = v[te].reshape(-1, feature.shape[2])
                direction.setdefault(name, np.zeros_like(y))[te] = m.expit(st(test) @ c).reshape(-1, 10)
        table = r.prices(b, tr, te)
        roselite[te] = table["candidate"]
        resources[te] = table["resources"]
        prices[te] = values(b, tr, te)
        xx, st = m.transform(pooled, tr)
        raw[te] = m.expit(
            st(pooled[te]) @ np.column_stack([m.logistic(xx, yy, penalty=120) for yy in b["outcome"][tr].T])
        )
        if wide:
            model = choice(design[tr], lab[tr], legal[tr], 60, z[tr])
            paired = model(design[te], legal[te], z[te])
            direct[np.flatnonzero(te)[:, None], cols[te]] = paired
            direct[te, -1] = 1 - paired.sum(1)
    np.testing.assert_allclose(assign.sum(1), 1)
    assert np.all((gate > 0) & (gate < 1))
    u = gate[:, None] * assign
    joint = {name: np.c_[u * h, u * (1 - h), 1 - gate] for name, h in direction.items()}
    if wide:
        joint["direct"] = direct
        direction["direct"] = direct[:, :10] / (direct[:, :10] + direct[:, 10:20]).clip(1e-30)
    for name, v in joint.items():
        np.testing.assert_allclose(v.sum(1), 1)
        assert (v >= 0).all() and (v <= 1).all()
        assert not v[:, :10][~live].any() and not v[:, 10:20][~live].any()
        h = direction[name]
        assert np.all((h[live] > 0) & (h[live] < 1))
    outcome = {name: (v[:, :, None] * prices).sum(1) for name, v in joint.items()}
    outcome["resources"] = resources
    outcome["roselite"] = (np.c_[1 - gate, u][:, :, None] * roselite).sum(1)
    outcome["raw"] = raw
    outcome["oracle"] = (truth[:, :, None] * prices).sum(1)
    return joint, direction, outcome


def categories(b, probs):
    take, give = probs[:, :10], probs[:, 10:20]
    return np.c_[take.sum(1), give.sum(1), (take * b["ally"]).sum(1), (give * b["ally"]).sum(1)]


def example(b, joint, label, i, top):
    row = b["frame"].iloc[i]
    slot = top[i]
    member = slot % 10

    def role(v):
        return ("take" if v < 10 else "give", g.slot(v % 10))

    print(
        "replay",
        label,
        row.series,
        row.demo,
        row["round"],
        b["t"][i],
        "shooter",
        g.slot(b["actor"][i]),
        "threat",
        g.slot(b["priority"][i]),
        "prediction",
        role(slot),
        "forecast",
        *[round(float(joint[v][i, slot]), 5) for v in ("base", "broad", "mixed")],
        "angles",
        np.round(-25 * np.log(b["angles"][i, member].clip(1e-6)), 2),
        "actual",
        [role(v) for v in np.flatnonzero(b["joint"][i, :20])],
        "first",
        b["lag"][i],
        "outcome",
        b["outcome"][i],
        flush=True,
    )


def alarms(rows, b, joint, name):
    v = joint[name][:, :20]
    ids = np.arange(len(v))
    ally = b["ally"]
    for scope, valid, cuts in (("all", b["valid"], (0.4, 0.6)), ("teammate", ally, (0.2, 0.4))):
        top = np.where(np.c_[valid, valid], v, -1).argmax(1)
        best = v[ids, top]
        credit = b["joint"][ids, top]
        for cut in cuts:
            idx = e.first_crossing(b, best, cut)
            if not len(idx):
                continue
            ok = credit[idx] > 0
            miss = ~b["hit"][idx]
            flipped = ~ok & (b["truth"][idx, top[idx] % 10] > 0)
            wrong = ~(miss | ok | flipped)
            rows.append(
                dict(
                    panel="alarm",
                    split="strict",
                    scope=scope,
                    design=name,
                    endpoint="member_direction",
                    n=len(idx),
                    threshold=cut,
                    one=best[idx].mean(),
                    two=credit[idx].mean(),
                    hits=ok.sum(),
                    other=wrong.sum(),
                    flipped=flipped.sum(),
                    no_hit=miss.sum(),
                    rounds=len(np.unique(b["r"])),
                    median_s=np.median(b["lag"][idx[ok]]) / 64 if ok.any() else np.nan,
                )
            )
            if name == "mixed" and cut == cuts[0]:
                ref = joint["base"][ids, top]
                for tag, sel in (("hit", ok), ("flipped", flipped), ("other", wrong), ("none", miss)):
                    q = idx[sel]
                    if len(q):
                        example(b, joint, scope + " " + tag, q[np.argmax(best[q] - ref[q])], top)


def report(rows, b, split, joint, direction, outcome):
    truth = b["joint"]
    y = b["truth"]
    ids = np.arange(len(y))
    hit = b["hit"]
    label = categories(b, truth)
    keys = ["take", "give", "teammate_take", "teammate_give"]
    targets = ["shooter_death", "rival_death", "win"]
    main = {}
    conditional = {}
    losses = {name: (v - b["outcome"]) ** 2 for name, v in outcome.items()}
    for name, v in joint.items():
        pred = categories(b, v)
        h = direction[name]
        top = v.argmax(1)
        main[name] = np.c_[((v - truth) ** 2).sum(1), 1 - truth[ids, top], (pred - label) ** 2]
        conditional[name] = np.c_[
            ((h - b["direction"]) ** 2 * y).sum(1), (np.abs((h > 0.5) - b["direction"]) * y).sum(1)
        ]
        if split != "strict" or name not in ("base", "broad", "mixed", "direct"):
            continue
        g.summarize(
            rows,
            b["frame"],
            "calibration",
            split,
            "all",
            name,
            [*keys, "top", *targets],
            np.c_[pred, v.max(1), outcome[name]],
            np.c_[label, truth[ids, top], b["outcome"]],
        )
        for scope, idx in (("exchange", hit), ("helper", b["pure"])):
            g.summarize(
                rows,
                b["frame"].iloc[idx],
                "calibration",
                split,
                scope,
                name,
                ["take"],
                (h * y).sum(1)[idx, None],
                label[idx, :1],
            )
        alarms(rows, b, joint, name)
    if split == "strict":
        largest = (-25 * np.log(b["angles"][ids, b["actor"]])).max(1)
        for scope, cond in (
            ("within_6", largest <= 6),
            ("6_to_25", (largest > 6) & (largest <= 25)),
            ("over_25", largest > 25),
        ):
            arms = [("base", "broad"), ("stale_view", "broad"), ("base", "mixed")]
            p.score(rows, b, split, scope, np.flatnonzero(cond), arms, main, ["joint", "error", *keys], "angular")
    scopes = dict(all=ids, first=e.first(b, ids), other_available=np.flatnonzero(b["other_available"]))
    if split == "strict":
        scopes.update(
            untied=np.flatnonzero(~b["tied"]),
            early=np.flatnonzero(b["delay"] <= 16),
            late=np.flatnonzero(b["delay"] > 16),
        )
    for scope, idx in scopes.items():
        arms = [
            ("base", "broad"),
            ("narrow", "broad"),
            ("stale", "broad"),
            ("swap", "broad"),
            ("other", "broad"),
            ("base", "mixed"),
            ("broad", "mixed"),
            ("cross", "mixed"),
            ("cycle", "mixed"),
            ("delayed", "mixed"),
        ]
        if scope in ("all", "first"):
            arms += [
                ("stale_view", "broad"),
                ("stale_position", "broad"),
                ("rival", "broad"),
                ("member", "broad"),
                ("broad", "turn"),
                ("turn", "mixed"),
                ("no_move", "mixed"),
                ("no_history", "mixed"),
                ("damage", "mixed"),
                ("report", "mixed"),
                ("direct", "mixed"),
                ("fixed", "mixed"),
            ]
        p.score(rows, b, split, scope, idx, arms, main, ["joint", "error", *keys], "all_clocks")
        p.score(rows, b, split, scope, idx[hit[idx]], arms, conditional, ["brier", "error"], "conditional")
        if scope in ("all", "first"):
            p.score(rows, b, split, scope, idx[b["pure"][idx]], arms, conditional, ["brier", "error"], "helper")
        compare = [(name, "mixed") for name in ("raw", "resources", "roselite", "oracle")]
        p.score(rows, b, split, scope, idx, arms + compare, losses, targets, "consequence")
        if split == "strict":
            rows.append(
                dict(
                    panel="cohort",
                    scope=scope,
                    split=split,
                    design="observed",
                    endpoint="exchange",
                    n=len(idx),
                    hits=hit[idx].sum(),
                    ties=b["tied"][idx].sum(),
                    pure=b["pure"][idx].sum(),
                    **dict(zip(keys, label[idx].sum(0), strict=True)),
                    **dict(zip(targets, b["outcome"][idx].sum(0), strict=True)),
                )
            )


def main():
    d = development()[0]
    base = p.sample(d)
    data = dataset(base)
    b = data[0]
    i = b["ix"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        pred = fit(*data, (cv[0][:, i], cv[1][:, i]), split == "strict")
        report(rows, b, split, *pred)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "linaritecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
