"""Erythrite. Does equipment or firing rhythm tilt an opening?

Spectator development only. Use Linarite's clocks at a living shooter's
first eligible miss 1..16 ticks after a kill. Select the highest-pressure
rival projected to have a smoke-adjusted ray toward the shooter. Require
a living teammate. Forecast the first opposing firearm damage between
that rival and the shooter's side over the next 64 ticks or until round
end. Take means the rival hits a member, Give the reverse. Split ties
across members, then directions. Keep no damage. No assumptions about
perception, intent, weapon readiness or causal effects.

Mixed is Linarite's exchange probability, conditional member choice and
direction given member. All tactical comparisons retain this geometry,
aim, pair history, equipment value and motion. Add Enstatite's latest
earlier weapon family record within 64 ticks, including separate AK, M4,
other rifles, scoped rifles, SMGs and pistols. Gear denotes family,
cadence and scoped interactions. The scoped family is AWP, SSG 08,
SCAR-20 and G3SG1. Unrecognized or missing items give all zeros.
The selected item can be stale. Cadence uses recorded shots
through the tick, last-shot age and recent gap categories, stability
and projected next gap when age <=15 and last gap <=16 ticks. Scope
adds scoped-family interactions with report ages up to 16, 32, 64 and
96 ticks. Sectors add opposing angular errors over 25, 60 and 100
degrees, measured in both directions. These cut points are exploratory.

Full adds both parties' family, cadence, scoped interactions and sectors
to the conditional direction model. Other and Swap replace the new
rival and member terms respectively, including sectors, cycling over
living players when possible. Wrong_kit changes just the rival's family
and its interactions. Older uses a family snapshot ending 32 ticks
earlier. Delayed shifts all new shot histories back by 32 ticks. Stale
uses preceding stride angles. All are refits. Fixed reassigns the new
rival terms at test under the Full fit. Gear excludes sectors. No_pulse
omits cadence and scoped interactions. No_family removes family and its
interactions. Named tests Jadeite's ten item indicators independently.
Rival and Member use only that party's family. Kit and Pulse include
both parties without interactions. Known uses family availability alone.

Ready also adds rival gear to the exchange gate. Pooled adds gear of
the shooter, living teammates and living side, using maxima for groups.
Staged also adds member gear to the conditional member choice. Direct
is a single competing choice among members crossed with direction plus
no exchange using Staged's features. Score all directed outcomes plus
none. Conditional scores direction using actual first members, averaging
ties. Helper restricts to teammate-first exchanges without shooter tie
when at least two teammates were present.

Integrate each distribution through shared training-only branch prices
for shooter death, rival death within the horizon and shooter-side round
win. Resources omits future branch inputs. Raw fits these outcomes from
the pooled features. Oracle supplies true future branches at test for
hindsight diagnosis. Strict excludes teams, event and map. Teams allows
same map. Maps excludes only map. First selects earliest eligible miss
per round before outcome filters. Different requires mismatched rival
and substitute family codes. Matched also requires both have a known
family. Changed compares current and earlier codes and can reflect
missing records. History requires known rival family at both readings.
Off_axis means the larger shooter-rival alignment error exceeds
25 degrees. Positive Brier gains favor the second model. Resample
series 10,000 times with fixed forecasts, unadjusted.
Calibration and alarms give predicted and observed credit. First alert
per round at cutoff with highest probability on ties. Any positive
credit counts as a hit for alerts. Lead in seconds at 64 Hz on hits.
Examples chosen after scoring.
"""

import linaritecue16 as l
import numpy as np
import pandas as pd
from enstatitecue16 import equipment
from jadeitecue16 import NAMES
from linaritecue16 import cat, categories, choice, development, e, g, m, p, r, slots


def weapons(b, delay):
    q = dict(r=np.repeat(b["r"], 10), actor=np.tile(np.arange(10), len(b["r"])), now=np.repeat(b["t"] - delay, 10))
    raw, names, age = equipment(q)
    assert np.all((age[names != ""] > 0) & (age[names != ""] <= 64))
    return raw.reshape(-1, 10, 6), names.reshape(-1, 10), age.reshape(-1, 10)


def cadence(b, events, delay):
    lane = 100 * b["r"][:, None] + np.arange(10)[None, :]
    at = lane * 10**7 + b["t"][:, None] - delay
    ix = np.searchsorted(events, at, side="right") - 1

    def previous(k):
        i = ix - k
        val = events[i.clip(0)]
        return np.where((i >= 0) & (val // 10**7 == lane), val, -1)

    last, second, third = map(previous, range(3))
    age = np.where(last >= 0, at - last, 999).clip(0, 999)
    gap = np.where(second >= 0, last - second, 999).clip(0, 999)
    prior = np.where(third >= 0, second - third, 999).clip(0, 999)
    warm = (age <= 15) & (gap <= 16)
    regular = (abs(prior - gap) <= 1) & warm
    early = (gap - age).clip(0, 16)
    pulse = np.stack(
        [
            warm,
            regular,
            gap <= 6,
            gap == 7,
            gap >= 8,
            warm & (early <= 3),
            warm & (early >= 5),
            age == 0,
            age <= 5,
            age <= 10,
        ],
        2,
    )
    windows = np.stack([age <= 16, age <= 32, age <= 64, age <= 96], 2)
    return pulse, windows, age, gap


def gear(kit, pulse, windows):
    return cat(kit, pulse, kit[:, :, [3]] * windows)


def dataset(base):
    b, w, z, pooled, features = l.dataset(base)
    mixed = features["mixed"]
    ids = np.arange(len(w))
    actor = b["actor"]
    rival = b["priority"]
    kit, names, age = weapons(b, 0)
    old = weapons(b, 32)[0]
    item = np.stack([names == nm for nm in NAMES], 2)
    events = r.f.k.events()["shot"]
    pulse, windows, shot, gap = cadence(b, events, 0)
    stale_pulse, stale_window, *_ = cadence(b, events, 32)
    assert not shot[ids, actor].any()
    use = gear(kit, pulse, windows)
    delayed = gear(kit, stale_pulse, stale_window)
    older = gear(old, pulse, windows)
    member = l.rotate(b["valid"])
    x, x0, enemy, _ = r.poses(base)
    ix = b["ix"]
    other = l.rotate(enemy[ix])[ids, rival]
    np.testing.assert_array_equal(other != rival, b["other_available"])
    now, past = l.bearings(x[ix]), l.bearings(x0[ix])

    def sectors(q, v):
        degrees = np.stack([q[ids, v], q[ids, :, v]], 2)
        return cat(degrees > 25, degrees > 60, degrees > 100)

    current = sectors(now, rival)
    alt = sectors(now, other)
    swap = sectors(past, rival)

    def them(v, target=rival):
        return slots(v[ids, target])

    def both(v):
        return cat(v, them(v))

    def joint(u, angles=current):
        return cat(both(u), angles)

    replacement = gear(kit[ids, other, None], pulse[ids, rival, None], windows[ids, rival, None])
    alternate = cat(use, them(use, other), alt)
    shifted = cat(use[ids[:, None], member], them(use), current[ids[:, None], member])
    extra = dict(
        kit=both(kit),
        rival=them(kit),
        member=kit,
        named=both(item),
        known=both(kit.any(2, keepdims=True)),
        pulse=both(pulse),
        sectors=current,
        gear=both(use),
        full=joint(use),
        no_pulse=joint(kit),
        no_family=joint(pulse),
        no_scope=joint(cat(kit, pulse)),
        other=alternate,
        swap=shifted,
        older=joint(older),
        delayed=joint(delayed),
        wrong_kit=cat(use, slots(replacement[:, 0]), current),
        stale=joint(use, swap),
    )
    features = {key: cat(mixed, v) for key, v in extra.items()}
    features["mixed"] = mixed
    np.testing.assert_allclose(extra["full"][other == rival], alternate[other == rival])
    np.testing.assert_allclose(extra["full"][:, :, :20].sum(1), shifted[:, :, :20].sum(1))
    whole = (use * b["valid"][:, :, None]).max(1)
    teammates = (use * b["ally"][:, :, None]).max(1)
    ready = np.c_[z, use[ids, rival]]
    added = np.c_[use[ids, rival], use[ids, actor], whole, teammates]
    pool = np.c_[z, added]
    raw = np.c_[pooled, added, current[ids, actor], (current * b["ally"][:, :, None]).max(1)]
    gates = dict(base=z, ready=ready, pooled=pool)
    choices = dict(base=w, staged=cat(w, use))
    a = ids, rival
    b.update(
        names=names,
        item_age=age,
        shot=shot,
        gap=gap,
        rival_kit=kit[a],
        actor_kit=kit[ids, actor],
        changed=(kit[a] != old[a]).any(1),
        different=(kit[a] != kit[ids, other]).any(1),
    )
    b["matched"] = b["different"] & kit[a].any(1) & kit[ids, other].any(1)
    b["history"] = kit[a].any(1) & old[a].any(1)
    print(
        "kit by actor, rival",
        b["actor_kit"].sum(0),
        b["rival_kit"].sum(0),
        "different",
        b["different"].sum(),
        "changed",
        b["changed"].sum(),
        flush=True,
    )
    return b, gates, choices, features, raw


def model(b, gates, choices, features, raw, cv, wide):
    y = b["truth"]
    live = b["valid"]
    hit = b["hit"]
    truth = b["joint"]
    p_event = {key: np.zeros(len(y)) for key in gates}
    p_slot = {key: np.zeros_like(y) for key in choices}
    p_take = {}
    binary = np.zeros_like(b["outcome"])
    resources = np.zeros_like(binary)
    prices = np.zeros((len(y), 21, 3))
    if wide:
        design, lab, legal, cols = l.direct_design(b, choices["staged"], features["full"])
        direct = np.zeros_like(truth)
    for tr, te in zip(*cv, strict=True):
        if not te.any():
            continue
        data = tr & hit
        for key, w in choices.items():
            coeff = choice(w[data], y[data], live[data], 10)
            p_slot[key][te] = coeff(w[te], live[te])
        for key, z in gates.items():
            x, st = m.transform(z, tr)
            p_event[key][te] = m.expit(st(z[te]) @ m.logistic(x, hit[tr], penalty=120))
        q, slot = np.where((y > 0) & tr[:, None])
        for key, feature in features.items():
            if not wide and key not in (
                "mixed",
                "kit",
                "rival",
                "pulse",
                "sectors",
                "gear",
                "full",
                "other",
                "swap",
                "older",
                "wrong_kit",
                "delayed",
                "stale",
                "no_pulse",
                "no_family",
            ):
                continue
            a = feature[q, slot]
            x, st = m.transform(a, np.arange(len(q)))
            c = m.logistic(x, b["direction"][q, slot], penalty=120)
            tests = {key: feature}
            if key == "full":
                tests["fixed"] = features["other"]
            for name, v in tests.items():
                test = v[te].reshape(-1, feature.shape[2])
                p_take.setdefault(name, np.zeros_like(y))[te] = m.expit(st(test) @ c).reshape(-1, 10)
        prices[te] = l.values(b, tr, te)
        for a, dst, penalty in ((b["core"], resources, 80), (raw, binary, 120)):
            xx, st = m.transform(a, tr)
            dst[te] = m.expit(
                st(a[te]) @ np.column_stack([m.logistic(xx, yy, penalty=penalty) for yy in b["outcome"][tr].T])
            )
        if wide:
            z = gates["pooled"]
            single = choice(design[tr], lab[tr], legal[tr], 60, z[tr])
            paired = single(design[te], legal[te], z[te])
            direct[np.flatnonzero(te)[:, None], cols[te]] = paired
            direct[te, -1] = 1 - paired.sum(1)

    def joint_probs(h, key="base", slot="base"):
        prob = p_event[key]
        weights = p_slot[slot]
        np.testing.assert_allclose(weights.sum(1), 1)
        assert np.all((prob > 0) & (prob < 1))
        u = prob[:, None] * weights
        return np.c_[u * h, u * (1 - h), 1 - prob]

    joint = {name: joint_probs(h) for name, h in p_take.items()}
    for name, gate, slot in (("ready", "ready", "base"), ("pooled", "pooled", "base"), ("staged", "pooled", "staged")):
        joint[name] = joint_probs(p_take["full"], gate, slot)
    if wide:
        joint["direct"] = direct
        p_take["direct"] = direct[:, :10] / (direct[:, :10] + direct[:, 10:20]).clip(1e-30)
    for name, v in joint.items():
        np.testing.assert_allclose(v.sum(1), 1)
        assert (v >= 0).all() and (v <= 1).all()
        assert not v[:, :10][~live].any() and not v[:, 10:20][~live].any()
        h = p_take.get(name, p_take["full"])
        assert np.all((h[live] > 0) & (h[live] < 1))
    outcome = {name: (v[:, :, None] * prices).sum(1) for name, v in joint.items()}
    outcome["resources"] = resources
    outcome["raw"] = binary
    outcome["oracle"] = (truth[:, :, None] * prices).sum(1)
    return joint, p_take, outcome


def example(b, joint, label, i, top):
    row = b["frame"].iloc[i]
    slot = top[i]
    member = slot % 10

    def role(v):
        return ("take" if v < 10 else "give", g.slot(v % 10))

    def info(q):
        return (g.slot(q), str(b["names"][i, q]), int(b["item_age"][i, q]), int(b["shot"][i, q]), int(b["gap"][i, q]))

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
        info(b["priority"][i]),
        "member",
        info(member),
        "prediction",
        role(slot),
        "forecast",
        *[round(float(joint[v][i, slot]), 5) for v in ("mixed", "kit", "full", "ready")],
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
            if name == "full" and cut == cuts[0]:
                ref = joint["mixed"][ids, top]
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
        top = v.argmax(1)
        main[name] = np.c_[
            ((v - truth) ** 2).sum(1), 1 - truth[ids, top], (pred - label) ** 2, (1 - v[:, -1] - hit) ** 2
        ]
        if name in direction:
            h = direction[name]
            conditional[name] = np.c_[
                ((h - b["direction"]) ** 2 * y).sum(1), (np.abs((h > 0.5) - b["direction"]) * y).sum(1)
            ]
        if split != "strict" or name not in ("mixed", "kit", "full", "ready", "pooled", "staged", "direct"):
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
        if name in direction:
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
        family = b["rival_kit"]
        names = ["ak", "m4", "other_rifle", "scoped", "smg", "pistol", "unknown_or_other"]
        masks = np.c_[family, ~family.any(1)]
        assert np.all(masks.sum(1) == 1)
        for name, mask in zip(names, masks.T, strict=True):
            idx = np.flatnonzero(mask)
            p.score(
                rows,
                b,
                split,
                name,
                idx,
                [("mixed", "kit"), ("mixed", "full"), ("mixed", "ready")],
                main,
                ["joint", "error", *keys, "gate"],
                "rival_family",
            )
            for key in ("mixed", "full"):
                pred = categories(b, joint[key])
                rows.append(
                    dict(
                        panel="family_rate",
                        scope=name,
                        split=split,
                        design=key,
                        endpoint="take",
                        n=len(idx),
                        one=pred[idx, 0].mean(),
                        two=label[idx, 0].mean(),
                        hits=hit[idx].sum(),
                    )
                )
    scopes = dict(all=ids, first=e.first(b, ids), different=np.flatnonzero(b["different"]))
    if split == "strict":
        largest = (-25 * np.log(b["angles"][ids, b["actor"]])).max(1)
        scopes.update(
            history=np.flatnonzero(b["history"]),
            matched=np.flatnonzero(b["matched"]),
            untied=np.flatnonzero(~b["tied"]),
            changed=np.flatnonzero(b["changed"]),
            off_axis=np.flatnonzero(largest > 25),
            on_axis=np.flatnonzero(largest <= 25),
        )
    for scope, idx in scopes.items():
        arms = [
            ("mixed", "kit"),
            ("mixed", "full"),
            ("mixed", "ready"),
            ("mixed", "staged"),
            ("other", "full"),
            ("wrong_kit", "full"),
            ("older", "full"),
            ("delayed", "full"),
            ("stale", "full"),
        ]
        if scope in ("all", "first"):
            arms += [
                ("mixed", "pooled"),
                ("mixed", "pulse"),
                ("mixed", "sectors"),
                ("mixed", "rival"),
                ("swap", "full"),
                ("gear", "full"),
                ("no_family", "full"),
                ("no_pulse", "full"),
                ("full", "ready"),
                ("full", "staged"),
                ("direct", "full"),
                ("direct", "ready"),
                ("direct", "staged"),
            ]
        if scope == "all":
            arms += [
                ("mixed", "member"),
                ("known", "kit"),
                ("named", "kit"),
                ("rival", "kit"),
                ("kit", "full"),
                ("no_scope", "full"),
                ("fixed", "full"),
                ("ready", "pooled"),
                ("pooled", "staged"),
            ]
        if scope == "matched":
            arms = [("mixed", "kit"), ("wrong_kit", "full"), ("other", "full")]
        if scope == "history":
            arms = [("mixed", "kit"), ("older", "full"), ("mixed", "full")]
        p.score(rows, b, split, scope, idx, arms, main, ["joint", "error", *keys, "gate"], "all_clocks")
        p.score(rows, b, split, scope, idx[hit[idx]], arms, conditional, ["brier", "error"], "conditional")
        if scope in ("all", "first"):
            p.score(rows, b, split, scope, idx[b["pure"][idx]], arms, conditional, ["brier", "error"], "helper")
        compare = [(name, second) for name in ("raw", "resources", "oracle") for second in ("full", "staged")]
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
        pred = model(*data, (cv[0][:, i], cv[1][:, i]), split == "strict")
        report(rows, b, split, *pred)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "erythritecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
