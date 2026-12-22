"""Adamite. Does the rival have ammunition and time to fire?

Development spectator study at Erythrite's first eligible miss by a
living shooter 1..16 ticks after a kill. Require a living teammate and
a projected open line to the shooter from at least one rival. Choose
the highest projected pressure rival. Predict that rival's first
firearm damage exchange with the shooter's side within 64 ticks or
to round end. Take means the rival hits a member, Give the reverse.
Keep no exchange. Split ties across members then directions.

Read only development snapshots strictly before the miss tick and at
most 64 ticks old. Use final snapshots from Riebeckite Kit and Estuary
Gun at their own clocks. Never index their earlier offsets using a later
event. Require exact agreement with Erythrite item names. Approximate
remaining ammo by subtracting subsequent gun reports through the miss
and clipping to zero. Empty, <=1, <=3 and a scalar capped at 40 encode
supply. For time remaining use Estuary's larger of primary and equip
timer offsets minus snapshot age. Use indicators above 0, 5 and 16 ticks,
positive equip time and snapshot reload flag. Zero unavailable features.
These are demo proxies. Switches, reload completion, new cooldowns and
non-gun items can invalidate them. No claims of perception or causality.

Base is Erythrite Ready. All forecasts retain its motion, geometry,
aim, weapons, report history, timing and angular sectors. Full adds
rival supply and timer features to the exchange logit and both parties'
features to the conditional direction logit. Retain the conditional
member model. Multiply probabilities and score 20 directed branches and
no exchange. Direction and Gate apply these changes separately. Gun zeros the new
features for unknown families and non-guns on both sides. Direct
fits a single competing choice using the same inputs. Conditional scores
direction for the first member observed, averaging ties. Helper restricts
that diagnostic to teammate-first contacts without a shooter tie and
at least two possible teammates.

Supply and Timer isolate feature groups. Snapshot omits shot subtraction.
Frozen leaves both ammo and timers as at the snapshot. Reports gives just
the number of intervening gun reports. Age uses only snapshot availability
and recency. Older reads snapshots as of 32 ticks earlier and also rolls
them forward through the miss. Shift uses reports just before instead of
after the snapshot for the same length of time. Wrong substitutes another
living rival for all new signals where possible. Matched rotates within
the rival's family when possible. Swap cycles member additions. Fixed
uses Full fits on Wrong inputs at test. Other comparisons are refits.

Price shooter and rival death by the same deadline and eventual round win
by integrating common training-only branch prices. Raw directly fits the
outcomes from the pooled inputs. Resources omits future branch features.
Oracle observes the true branch as a hindsight diagnostic only.

Strict excludes teams, event and map. Teams permits same map. Maps excludes
only map. First selects earliest clock per round before filtering on
outcomes. Firearm requires a known Erythrite rival weapon family. Recent
also limits snapshot age to 8 ticks. Peer requires another living rival
in that same known family. Restricted means an estimated <=3 rounds,
a positive timer or a reload among Firearm cases. Error is one minus
top credit. Positive Brier differences favor the second design. Resample
whole series 10,000 times with fixed forecasts and no correction for
multiple comparisons. Calibration and alerts give forecast and observed
credit. Alerts use first crossing per round then highest probability.
Any positive credit counts as a hit. Lead in seconds at 64 Hz on hits.
Examples selected after scoring. The timer diagnostic counts the rival's
next shot within the same 64 ticks. Early indicates a shot more than
one tick before the projected wait expires. Clean requires a known
family and no new gun reports since the snapshot. Median time to next
shot in seconds among subsequent shooters only.
"""

import os
from pathlib import Path

import erythritecue16 as er
import numpy as np
import pandas as pd
from erythritecue16 import cat, categories, choice, development, e, g, l, m, p, r, slots


def records():
    root = Path(os.environ.get("BRAUNITE_CACHE", m.OUT / "riebeckite_local"))
    with np.load(root / "riebeckitekit-prefix-local.npz") as z:
        stamp = z["r"] * 10**7 + z["tick"]
        xx = z["x"][:, 1]
        names = z["names"][z["code"][:, 1]]
    with np.load(m.OUT / "estuarygun-local.npz") as f:
        stamp = np.r_[stamp, f["r"] * 10**7 + f["tick"]]
        xx = np.vstack((xx, f["x"][:, -1, :, :13]))
        names = np.vstack((names, f["items"]))
    key, index = np.unique(stamp, return_index=True)
    return key, xx[index], names[index]


def observed(b, bank, events, delay=0):
    key, x, names = bank
    ref = b["r"] * 10**7 + b["t"]
    ix = np.searchsorted(key, ref - delay) - 1
    lag = ref - key[ix.clip(0)]
    known = (ix >= 0) & (lag <= 64 + delay)
    assert (lag[known] > delay).all()
    np.testing.assert_array_equal(key[ix[known]] // 10**7, b["r"][known])
    if not delay:
        np.testing.assert_array_equal(np.where(known[:, None], names[ix.clip(0)], ""), b["names"])
    u = np.nan_to_num(x[ix.clip(0)])
    u[~known] = 0
    age = np.where(known, lag, 0)[:, None]
    primary = u[:, :, 3] / 2 - u[:, :, 0] * 64
    equip = (u[:, :, 4] - u[:, :, 0]) * 64
    ammo = u[:, :, 8]
    reload = u[:, :, 9] > 0
    at = (100 * b["r"][:, None] + np.arange(10)[None, :]) * 10**7 + b["t"][:, None]

    def count(t):
        return np.searchsorted(events, t, side="right")

    spent = count(at) - count(at - age)
    earlier = count(at - age) - count(at - 2 * age)
    assert (spent >= 0).all() and (earlier >= 0).all()

    def stack(*v):
        return np.stack(v, axis=2).astype(float) * known[:, None, None]

    def supply(val):
        return stack(val <= 0, val <= 1, val <= 3, val.clip(0, 40) / 40)

    def busy(elapsed):
        wait = (np.maximum(primary, equip) - elapsed).clip(0, 128)
        return stack(wait > 0, wait > 5, wait > 16, equip > elapsed, reload)

    left = (ammo - spent).clip(0)
    remaining = supply(left)
    timer = busy(age)
    shared = np.broadcast_to(age, ammo.shape)
    designs = dict(
        full=cat(remaining, timer),
        supply=remaining,
        timer=timer,
        snapshot=cat(supply(ammo), timer),
        frozen=cat(supply(ammo), busy(0)),
        reports=stack(spent, spent > 0, spent >= 2),
        age=stack(shared <= 8, shared <= 16, shared / 64),
        shift=cat(supply((ammo - earlier).clip(0)), timer),
    )
    if not delay:
        b.update(
            known=known,
            ammo=ammo,
            spent=spent,
            left=left,
            timer=timer,
            wait=(np.maximum(primary, equip) - age).clip(0, 128),
        )
    return designs


def dataset(base):
    b, gates, choices, features, raw = er.dataset(base)
    ids = np.arange(len(b["r"]))
    rival = b["priority"]
    target = ids, rival
    bank = records()
    events = r.f.k.events()["shot"]
    signals = observed(b, bank, events)
    signals["older"] = observed(b, bank, events, 32)["full"]
    enemy = r.poses(base)[2][b["ix"]]
    other = l.rotate(enemy)[target]
    member = l.rotate(b["valid"])
    w = choices["base"]
    kit = choices["staged"][:, :, w.shape[2] : w.shape[2] + 6]
    np.testing.assert_array_equal(kit[target], b["rival_kit"])
    firearm = kit[target].any(1)
    same = enemy & (kit == kit[target][:, None]).all(2) & firearm[:, None]
    peer = l.rotate(same)[target]
    assert np.all((peer == rival) | (enemy[ids, peer] & firearm))
    full = signals["full"]
    restricted = firearm & ((b["left"][target] <= 3) | b["timer"][target].any(1))
    b.update(firearm=firearm, peer=peer != rival, restricted=restricted, recent=firearm & (b["item_age"][target] <= 8))
    print(
        "known",
        b["known"].sum(),
        "gun",
        firearm.sum(),
        "recent",
        b["recent"].sum(),
        "peer",
        b["peer"].sum(),
        "restricted",
        restricted.sum(),
        "wait",
        (b["wait"][target] > 0).sum(),
        flush=True,
    )
    gate = gates["ready"]
    direction = features["full"]
    arms = {"base": (gate, direction)}

    def add(name, u, v):
        arms[name] = (np.c_[gate, v], cat(direction, u, slots(v)))

    for name, u in signals.items():
        add(name, u, u[target])
    gun = full * kit.any(2, keepdims=True)
    add("gun", gun, gun[target])
    add("wrong", full, full[ids, other])
    add("matched", full, full[ids, peer])
    add("swap", full[ids[:, None], member], full[target])
    arms["rival"] = (arms["full"][0], cat(direction, slots(full[target])))
    arms["member"] = (gate, cat(direction, full))
    np.testing.assert_array_equal(arms["matched"][0][peer == rival], arms["full"][0][peer == rival])
    pooled = np.c_[raw, full[target], full[ids, b["actor"]], (full * b["ally"][:, :, None]).max(1)]
    return b, arms, w, pooled


def model(b, arms, w, raw, cv, wide):
    y = b["truth"]
    live = b["valid"]
    hit = b["hit"]
    truth = b["joint"]
    assign = np.zeros_like(y)
    gates = {}
    directions = {}
    binary = np.zeros_like(b["outcome"])
    resources = np.zeros_like(binary)
    prices = np.zeros((len(y), 21, 3))
    if wide:
        design, lab, legal, cols = l.direct_design(b, w, arms["full"][1])
        direct = np.zeros_like(truth)
    for tr, te in zip(*cv, strict=True):
        if not te.any():
            continue
        data = tr & hit
        coeff = choice(w[data], y[data], live[data], 10)
        assign[te] = coeff(w[te], live[te])
        q, slot = np.where((y > 0) & tr[:, None])
        for key, (gate, feature) in arms.items():
            if not wide and key in ("reports", "age", "frozen", "member", "rival", "shift"):
                continue
            if key not in ("member", "swap", "rival"):
                x, st = m.transform(gate, tr)
                c = m.logistic(x, hit[tr], penalty=120)
                gates.setdefault(key, np.zeros(len(y)))[te] = m.expit(st(gate[te]) @ c)
                if key == "full":
                    gates.setdefault("fixed", np.zeros(len(y)))[te] = m.expit(st(arms["wrong"][0][te]) @ c)
            a = feature[q, slot]
            x, st = m.transform(a, np.arange(len(q)))
            c = m.logistic(x, b["direction"][q, slot], penalty=120)
            tests = {key: feature}
            if key == "full":
                tests["fixed"] = arms["wrong"][1]
            for name, v in tests.items():
                test = v[te].reshape(-1, feature.shape[2])
                directions.setdefault(name, np.zeros_like(y))[te] = m.expit(st(test) @ c).reshape(-1, 10)
        prices[te] = l.values(b, tr, te)
        for a, dst, penalty in ((b["core"], resources, 80), (raw, binary, 120)):
            xx, st = m.transform(a, tr)
            dst[te] = m.expit(
                st(a[te]) @ np.column_stack([m.logistic(xx, yy, penalty=penalty) for yy in b["outcome"][tr].T])
            )
        if wide:
            z = arms["full"][0]
            single = choice(design[tr], lab[tr], legal[tr], 60, z[tr])
            paired = single(design[te], legal[te], z[te])
            direct[np.flatnonzero(te)[:, None], cols[te]] = paired
            direct[te, -1] = 1 - paired.sum(1)
    np.testing.assert_allclose(assign.sum(1), 1)

    def probs(prob, h):
        assert np.all((prob > 0) & (prob < 1))
        u = prob[:, None] * assign
        return np.c_[u * h, u * (1 - h), 1 - prob]

    gates.update(swap=gates["full"], rival=gates["full"], member=gates["base"])
    joint = {name: probs(gates[name], h) for name, h in directions.items()}
    joint["direction"] = probs(gates["base"], directions["full"])
    joint["gate"] = probs(gates["full"], directions["base"])
    if wide:
        joint["direct"] = direct
        directions["direct"] = direct[:, :10] / (direct[:, :10] + direct[:, 10:20]).clip(1e-30)
    for v in joint.values():
        np.testing.assert_allclose(v.sum(1), 1)
        assert (v >= 0).all() and (v <= 1).all()
        assert not v[:, :10][~live].any() and not v[:, 10:20][~live].any()
    for h in directions.values():
        assert np.all((h[live] > 0) & (h[live] < 1))
    outcome = {name: (v[:, :, None] * prices).sum(1) for name, v in joint.items()}
    outcome["resources"] = resources
    outcome["raw"] = binary
    outcome["oracle"] = (truth[:, :, None] * prices).sum(1)
    return joint, directions, outcome


def example(b, joint, label, i, top):
    row = b["frame"].iloc[i]
    slot = top[i]
    member = slot % 10

    def role(v):
        return ("take" if v < 10 else "give", g.slot(v % 10))

    def info(q):
        return (
            g.slot(q),
            str(b["names"][i, q]),
            int(b["item_age"][i, q]),
            int(b["ammo"][i, q]),
            int(b["spent"][i, q]),
            round(float(b["wait"][i, q]), 1),
        )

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
        *[round(float(joint[v][i, slot]), 5) for v in ("base", "supply", "timer", "full")],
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
                ref = joint["base"][ids, top]
                for tag, sel in (("hit", ok), ("flipped", flipped), ("other", wrong), ("none", miss)):
                    q = idx[sel]
                    if len(q):
                        example(b, joint, scope + " " + tag, q[np.argmax(best[q] - ref[q])], top)


def death_alerts(rows, b, outcome, name):
    pred = outcome[name][:, 0]
    for cut in (0.35, 0.55):
        idx = e.first_crossing(b, pred, cut)
        if not len(idx):
            continue
        positive = b["outcome"][idx, 0] > 0
        lead = b["death"][idx[positive]]
        rows.append(
            dict(
                panel="alarm",
                split="strict",
                scope="round",
                design=name,
                endpoint="shooter_death",
                n=len(idx),
                threshold=cut,
                one=pred[idx].mean(),
                two=positive.mean(),
                hits=positive.sum(),
                rounds=len(np.unique(b["r"])),
                median_s=np.median(lead) / 64 if len(lead) else np.nan,
            )
        )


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
        if split != "strict" or name not in ("base", "supply", "timer", "full", "direct"):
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
        death_alerts(rows, b, outcome, name)
    scopes = dict(all=ids, first=e.first(b, ids), firearm=np.flatnonzero(b["firearm"]))
    if split == "strict":
        scopes.update(
            untied=np.flatnonzero(~b["tied"]),
            recent=np.flatnonzero(b["recent"]),
            peer=np.flatnonzero(b["peer"]),
            other_available=np.flatnonzero(b["other_available"]),
            restricted=np.flatnonzero(b["restricted"]),
            free=np.flatnonzero(b["firearm"] & ~b["restricted"]),
        )
    for scope, idx in scopes.items():
        arms = [
            ("base", "full"),
            ("base", "supply"),
            ("base", "timer"),
            ("wrong", "full"),
            ("snapshot", "full"),
            ("older", "full"),
            ("swap", "full"),
            ("supply", "full"),
            ("timer", "full"),
        ]
        if scope in ("all", "first"):
            arms += [
                ("matched", "full"),
                ("frozen", "full"),
                ("shift", "full"),
                ("reports", "full"),
                ("age", "full"),
                ("member", "full"),
                ("rival", "full"),
                ("fixed", "full"),
                ("gate", "full"),
                ("direction", "full"),
                ("direct", "full"),
                ("base", "gun"),
                ("gun", "full"),
            ]
        if scope == "firearm":
            arms += [("base", "gun"), ("gun", "full")]
        if scope == "peer":
            arms = [("base", "full"), ("matched", "full"), ("wrong", "full")]
        if scope == "other_available":
            arms = [("base", "full"), ("wrong", "full"), ("fixed", "full")]
        p.score(rows, b, split, scope, idx, arms, main, ["joint", "error", *keys, "gate"], "all_clocks")
        p.score(rows, b, split, scope, idx[hit[idx]], arms, conditional, ["brier", "error"], "conditional")
        if scope in ("all", "first"):
            p.score(rows, b, split, scope, idx[b["pure"][idx]], arms, conditional, ["brier", "error"], "helper")
        compare = [(name, "full") for name in ("raw", "resources", "oracle")]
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
            if scope in ("restricted", "free"):
                for name in ("base", "full"):
                    pred = categories(b, joint[name])
                    g.summarize(
                        rows,
                        b["frame"].iloc[idx],
                        "calibration",
                        split,
                        scope,
                        name,
                        [*keys, *targets],
                        np.c_[pred, outcome[name]][idx],
                        np.c_[label, b["outcome"]][idx],
                    )


def diagnostic(rows, b):
    rival = b["priority"]
    at = np.arange(len(rival)), rival
    later = p.forward(r.f.k.events(), (100 * b["r"] + rival) * 10**7 + b["t"], "shot")
    report = later <= 64
    wait = b["wait"][at]
    clean = b["firearm"] & (b["spent"][at] == 0)
    masks = dict(
        clean_zero=clean & (wait == 0),
        clean_short=clean & (wait > 0) & (wait <= 5),
        clean_medium=clean & (wait > 5) & (wait <= 16),
        clean_long=clean & (wait > 16),
        clean_pending=clean & (wait > 1),
        restricted=b["restricted"],
        free=b["firearm"] & ~b["restricted"],
        empty=b["firearm"] & (b["left"][at] == 0),
        low=b["firearm"] & (b["left"][at] <= 3),
        unknown_or_other=~b["firearm"],
    )
    for key, mask in masks.items():
        idx = mask & report
        if not mask.any():
            continue
        rows.append(
            dict(
                panel="timers",
                split="strict",
                scope=key,
                design="observed",
                endpoint="next_shot",
                n=mask.sum(),
                hits=idx.sum(),
                early=(idx & (later < wait - 1)).sum(),
                within_8=(idx & (later <= 8)).sum(),
                median_s=np.median(later[idx]) / 64 if idx.any() else np.nan,
            )
        )


def main():
    d = development()[0]
    base = p.sample(d)
    data = dataset(base)
    b = data[0]
    i = b["ix"]
    b["death"] = base["events"][i, 3]
    np.testing.assert_array_equal(b["death"] <= 64, b["outcome"][:, 0] > 0)
    rows = []
    diagnostic(rows, b)
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        pred = model(*data, (cv[0][:, i], cv[1][:, i]), split == "strict")
        report(rows, b, split, *pred)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "adamitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
