"""Almandine, a second look after a teammate's or opponent's injury.

Build the initial Zeolite timing forecast at 32 ticks after a fresh
nonlethal preplant gun injury for every quiet third player on either side.
At +64 keep all of those still alive and quiet through that tick with a
living enemy. No future round duration or later action selects this set.
Neither clock is a forecast of the injury itself. Earlier actions disqualify
a delayed hit via a null label even if the right opponent is hit later.

Primary defined before scoring. Strict six-way Brier for the actor's first
unique opposing firearm HP exchange through impact+192, with no personal
gunfire or opposing HP in either direction through +95. Label the rival,
or null. Stale and Update both retrain on the same +64 risk set and use
the same live roster and same baseline Zeolite inputs. Stale uses the
+32 poses, projections and steps/fire through +32, Update the +64 poses,
projections and steps/fire during ticks 33..64. Both know whom the initial
injury involved. Velocities are based on 16 ticks, geometry on both head
and torso endpoints with static smoke proxies. Neither the lines nor the
emission flags imply any actual perception or communication.

All further contrasts exploratory. Original retains the actual frozen
+32 probabilities without removing dead candidates. Split keeps Original
on all original actors for comparison and sets the +64 update to null on
expired forecasts. Keep Original when the entire +64 tick is missing
before round end and no action has ruled out the label. Exclude missing
ticks from the common risk set. For live players with missing +48 poses, set displacement to zero.
This uses intervening action so it isolates easier
cases than the primary. Reprice uses fresh opponent probabilities with
Stale's conditional timing. Legacy keeps the new geometry but restores
+32 emission flags on the same players. Rotated refits on the new geometry
with new cue flags rotated across live enemies. Displace rotates the
updated probabilities instead, keeping the player's total hazard intact.
Direction prices who inflicts first damage, Safe prices killing the named
rival and staying alive in the two seconds from first HP or to round end.
Fall is dying to the named rival in that interval. Trade requires the
actor's teammate to kill that rival strictly after Fall by the same limit.
Cause of deaths is unrestricted, as in Zeolite. Fresh roles are also
compared with retaining the earlier role price for each live opponent.

Conditional_role scores how accurately the model can price a particular
role given a realized delayed link. It is a diagnostic, never an alert.
Blend discounts a quarter of every revision toward the retrained older
probabilities. For these comparisons the final score is always Update.
Silence is an additional exploratory comparison after inspecting high
false alarm rates. Fit the chance of no early action on every training
actor, then the chance of a unique contact only on those that remained
quiet. Multiply the two held predictions and allocate by the same
opponent model as First. Mix averages Silence and Update. Comparisons
use Update as the final column and these alternatives as the reference.
Long requires a full second after +64 before this actor's first personal
gunshot or opposing HP. Late has a half second after +64 and a full second
after +32. Top error is conditional on actual events and ignores null.
Six-way scores include null. Higher gain means lower loss. Statistics
weight each eligible actor once. Intervals resample whole series at fixed
predictions. Strict withholds maps, teams and event, other development
refits overlap. No simulation or in-game advice.

Calls pick the highest named probability per injury at the first qualifying
injury per round. Budget is a retrospective coverage control. Revisions
track exact original round, injury, actor and rival. No alerts chosen on
a later action. Leads in alerts are seconds after +64 or +32 for Original.
Examples print one-based T and CT slots, all event offsets from +64.
"""

import numpy as np
import pandas as pd
from history16 import OUT
from peonycue16 import slot
from quincecue16 import odds
from redbudcue16 import identity
from teakcue16 import stats
from zeolitecue16 import cohort, conditional, features, follow, probes


def refresh(g, z):
    with np.load(OUT / "refugegrid-local.npz") as f:
        np.testing.assert_array_equal(f["off"][[5, 10, 11, 12, 13]], [0, 40, 48, 56, 64])
        x = f["x"][:, :14]
        n = np.arange(len(x))
        keep = (x[n, 5, f["i"], 5] > 0) & (x[n, 5, f["j"], 5] > 0)
        for key in ["tick", "r", "i", "j"]:
            np.testing.assert_array_equal(g[key], f[key][keep])
        poses = x[keep, 10:14]
    q, i, j = z["q"], z["i"], z["j"]
    live = poses[:, 3, :, 5] > 0
    allowed = live[q[:, None], j]
    valid = live[q, i] & (z["lead"] > 64) & allowed.any(1) & (g["remaining"][q] >= 64)
    assert np.all(~allowed | z["ok"])
    missing = (~live[q].any(1)) & (g["remaining"][q] >= 64) & (z["lead"] > 64)
    assert np.all(~z["yes"] | valid | missing)
    print("unobserved", missing.sum(), "late", z["yes"][missing].sum(), flush=True)
    z["missing"] = missing
    gap = (poses[:, 1, :, 5] <= 0) & live
    poses[:, 1][gap] = poses[:, 3][gap]
    assert np.all(allowed[np.arange(len(q)), z["outcome"]][valid & z["first"]])
    print(
        "active",
        valid.sum(),
        "events",
        len(np.unique(q[valid])),
        "late",
        z["yes"].sum(),
        "long",
        (z["yes"] & (z["lead"] >= 128)).sum(),
        flush=True,
    )
    updated = {k: v[valid] for k, v in z.items() if isinstance(v, np.ndarray)}
    frame = z["allframes"].copy()
    frame["seconds"] += 0.5
    updated.update(
        ok=allowed[valid],
        tick=z["tick"][valid] + 32,
        allframes=frame,
        frame=frame.iloc[q[valid]].reset_index(drop=True),
    )
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    rates = np.zeros_like(g["rates"])
    for k, (r, t) in enumerate(zip(g["r"], g["tick"], strict=True)):
        lo, hi = np.searchsorted(events[:, 0], [r, r + 1])
        _, tick, a, _, gun, kind, _ = events[lo:hi].T
        for idx, m in enumerate([(kind == 2) & (gun == 1), kind == 3]):
            inside = m & (tick > t + 32) & (tick <= t + 64) & (a >= 0)
            np.add.at(rates[k, :, idx], a[inside], 1)
    new = g | dict(future=poses, rates=rates)
    return valid, new, updated


def inputs():
    g, z = cohort()
    follow(g, z)
    eligible, new, w = refresh(g, z)
    paths = probes(g, z)
    x = features(g, z, paths)
    alt = w.copy()
    y = features(new, w, probes(new, w))
    old = features(g, alt, paths[eligible] * w["ok"][:, :, None, None])
    old["event"][:, 4] = y["event"][:, 4]
    old["price"][:, :, 29] = y["actor"][:, None, 4]
    print("updated", len(w["q"]), flush=True)
    return g, z, eligible, w, x, old, y


def refit(g, z, x, split, roster=None, variants=()):
    tr, te = g["folds"][split]
    q = z["q"]
    n = len(q)
    selected = te[:, q].any(0)
    assert selected.sum() == te[:, q].sum()
    original = roster is None
    first = z["first"]
    late = z["yes"]
    view = z | {"yes": first}
    roles = [] if original else ["give", "safe", "fall", "traded"]
    keys = ["first", "late", "long", *roles] + (["silence"] if variants else [])
    out = {k: np.zeros((n, 5)) for k in keys}
    out.update({k: np.zeros((n, 5)) for k, _ in variants})
    for fold, (a, b) in enumerate(zip(tr, te, strict=True)):
        a, b = a[q], b[q]
        if not b.any():
            continue
        assert not np.any(a & b)
        p = odds(x["event"], a, b, first)[:, None]
        names = identity(x["route"], a, b, view)
        mass = p * names
        if variants:
            quiet = z["lead"] >= 96
            survive = odds(x["event"], a, b, quiet)
            contact = odds(x["event"], a & quiet, b, first)
            out["silence"][b] = names * (survive * contact)[:, None]
        out["first"][b] = mass
        out["late"][b] = mass * conditional(x["price"], z, a, b, first, late)
        out["long"][b] = mass * conditional(x["price"], z, a, b, first, z["lead"] >= 128)
        for key in roles:
            out[key][b] = conditional(x["price"], z, a, b, late, z[key])
        for name, other in variants:
            names = identity(other["route"], a, b, view)
            out[name][b] = p * names * conditional(other["price"], z, a, b, first, late)
        if split == "strict" and fold % 40 == 0:
            print("fold", fold, flush=True)
    return selected, out


def replace(x, cue):
    changed = {}
    for name in ("price", "route"):
        a = x[name].copy()
        a[:, :, 10:12] = cue
        changed[name] = a
    return changed


def score(z, used, split, target, name, ref, p, base, records, scope="all"):
    row = np.arange(len(used))
    label = np.where(target, z["outcome"], 5)

    def loss(m):
        assert np.all(np.isfinite(m)) and np.all(m >= 0) and np.all(m.sum(1) < 1.000001)
        vec = np.c_[m, 1 - m.sum(1)]
        correct = vec[row, label]
        return dict(
            brier=(vec**2).sum(1) + 1 - 2 * correct,
            nll=-np.log(correct.clip(min=1e-12)),
            marginal=(m.sum(1) - target) ** 2,
            error=(m.argmax(1) != label) * 1.0,
        )

    actual, previous = loss(p), loss(base)
    for metric, b in actual.items():
        if scope != "all" and metric != "brier":
            continue
        use = used & target if metric == "error" else used
        gain = previous[metric][use] - b[use]
        rec = dict(
            split=split,
            task=name,
            metric=metric,
            scope=scope,
            ref=ref,
            n=use.sum(),
            events=target[use].sum(),
            old=previous[metric][use].mean(),
            updated=b[use].mean(),
            gain=gain.mean(),
            predicted=p[use].sum(),
            prior=base[use].sum(),
            correct=(p[use].argmax(1) == label[use]).sum(),
            previous=(base[use].argmax(1) == label[use]).sum(),
            **stats(z["frame"].loc[use], gain),
        )
        records.append(rec)
        if metric == "brier" and scope == "all":
            print(
                "score",
                split,
                name,
                ref,
                rec["n"],
                rec["events"],
                rec["previous"],
                rec["correct"],
                *[round(rec[k], 7) for k in ("old", "updated", "gain", "series_low", "series_high")],
                flush=True,
            )


def evaluate(g, z, e, w, x, old, y, split, records):
    initial, orig = refit(g, z, x, split)
    mask, stale = refit(g, w, old, split, True)
    index = np.arange(len(e.nonzero()[0]))
    cue = y["route"][:, :, 10:12]
    control = replace(y, old["route"][:, :, 10:12])
    rotate = replace(y, cue[index[:, None], w["peer"]])
    variants = [("legacy", control)]
    if split == "strict":
        variants.append(("rotated", rotate))
    keep, fresh = refit(g, w, y, split, True, variants)
    assert (keep == mask).all() and (initial[e] == mask).all()
    splitpred = np.zeros_like(orig["late"])
    splitpred[e] = fresh["late"]
    splitpred[z["missing"]] = orig["late"][z["missing"]]
    score(z, initial, split, z["yes"], "split", "original", splitpred, orig["late"], records)
    for key, target in [("first", w["first"]), ("late", w["yes"]), ("long", w["yes"] & (w["lead"] >= 128))]:
        score(w, mask, split, target, key, "stale", fresh[key], stale[key], records)
        if key != "first":
            score(w, mask, split, target, key, "blend", fresh[key], 0.75 * fresh[key] + 0.25 * stale[key], records)
            score(w, mask, split, target, key, "original", fresh[key], orig[key][e], records)
    controls = {k: fresh[k] for k, _ in variants}
    fresh["mix"] = 0.5 * (fresh["late"] + fresh["silence"])
    controls["mix"] = fresh["mix"]
    controls["silence"] = fresh["silence"]
    controls["displace"] = fresh["late"][index[:, None], w["peer"]]
    controls["reprice"] = fresh["first"] * np.divide(
        stale["late"], stale["first"], out=np.zeros_like(stale["first"]), where=stale["first"] > 0
    )
    for key, p in controls.items():
        score(w, mask, split, w["yes"], "late", key, fresh["late"], p, records)
    if split == "strict":
        for label, m in dict(
            unchanged=(w["ok"] == z["ok"][e]).all(1),
            new_line=~z["clear"][e].any(1) & w["clear"].any(1),
            fresh_projected=~w["clear"].any(1) & w["opening"].any(1),
            turning=np.abs(y["actor"][:, 8]) >= 20,
            quiet_front=~(cue > 0).any((1, 2)),
            emissions=(cue > 0).any((1, 2)),
        ).items():
            score(w, mask & m, split, w["yes"], "late", "stale", fresh["late"], stale["late"], records, label)
    for role in ("give", "safe", "fall", "traded"):
        target = w["yes"] & w[role]
        chosen = np.where(mask & w["yes"])[0]
        which = w["outcome"][chosen]
        action = w[role][chosen]
        base = stale[role][chosen, which]
        now = fresh[role][chosen, which]
        gain = (base - action) ** 2 - (now - action) ** 2
        records.append(
            dict(
                split=split,
                task=role,
                scope="conditional_role",
                metric="binary",
                ref="stale",
                n=len(action),
                events=action.sum(),
                previous=((base > 0.5) == action).sum(),
                correct=((now > 0.5) == action).sum(),
                old=((base - action) ** 2).mean(),
                updated=((now - action) ** 2).mean(),
                prior=base.sum(),
                predicted=now.sum(),
                gain=gain.mean(),
                **stats(w["frame"].iloc[chosen], gain),
            )
        )
        new = fresh["late"] * fresh[role]
        score(w, mask, split, target, role, "stale", new, stale["late"] * stale[role], records)
        score(w, mask, split, target, role, "old_role", new, fresh["late"] * stale[role], records)
        if split == "strict":
            score(
                w,
                mask,
                split,
                target,
                role,
                "wrong_role",
                new,
                fresh["late"] * fresh[role][index[:, None], w["peer"]],
                records,
            )
    if split == "strict":
        p = fresh["late"].sum(1)
        for cut in [0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5]:
            m = mask & (p >= cut)
            if m.any():
                records.append(
                    dict(
                        split=split,
                        task="late",
                        metric="at_least",
                        scope="any_opponent",
                        threshold=cut,
                        n=m.sum(),
                        events=w["yes"][m].sum(),
                        predicted=p[m].sum(),
                        prior=stale["late"][m].sum(),
                    )
                )
    alerts(g, z, e, w, split, initial, mask, orig, stale, fresh, records)


def selection(z, mask, p, threshold):
    idx = np.where(mask)[0]
    r, t = z["r"], z["tick"]
    prob = p.max(1)
    if threshold is None:
        high = np.zeros(r.max() + 1)
        np.maximum.at(high, r[idx], prob[idx])
        threshold = np.sort(high)[-100]
    active = idx[prob[idx] >= threshold]
    seq = active[np.lexsort((z["i"][active], -prob[active], t[active], r[active]))]
    return seq[np.unique(r[seq], return_index=True)[1]], threshold


def calls(z, actor, split, name, ref, ids, threshold, p, metric, target, origin, records):
    if not len(ids):
        return
    top = p.argmax(1)
    pred = top[ids]
    correct = (pred == z["outcome"][ids]) & target[ids]
    hits = ids[correct]
    early = z["lead"][ids] < (128 if name == "long" else 96)
    assigned = z["first"][ids] & (z["outcome"][ids] == pred)
    lead = (z["lead"][hits] - origin) / 64
    hp = (z["hp"][hits] - origin) / 64
    record = dict(
        split=split,
        task=name,
        scope=actor,
        metric=metric,
        ref=ref,
        n=len(ids),
        threshold=threshold,
        events=len(hits),
        predicted=p[ids, pred].sum(),
        early=early.sum(),
        premature=(assigned & early).sum(),
        wrong=(~early & ~assigned & z["first"][ids]).sum(),
        absent=(~early & ~z["first"][ids]).sum(),
        safe=z["safe"][hits].sum(),
        fall=z["fall"][hits].sum(),
        traded=z["traded"][hits].sum(),
        give=z["give"][hits].sum(),
        long=(z["lead"][hits] >= 128).sum(),
        action=lead.mean() if len(hits) else np.nan,
        damage=hp.mean() if len(hits) else np.nan,
    )
    records.append(record)
    if split == "strict" and (metric == "budget" or (metric == "call" and threshold == 0.2)):
        print(
            "call",
            metric,
            name,
            ref,
            len(ids),
            len(hits),
            round(record["predicted"], 1),
            record["early"],
            record["wrong"],
            record["absent"],
            record["safe"],
            flush=True,
        )


def report_examples(g, w, mask, p0, fresh):
    p = fresh["late"]
    new = p.argmax(1)
    old = p0.argmax(1)
    actual = w["yes"]
    right = actual & (w["outcome"] == new)
    was_right = actual & (w["outcome"] == old)
    change = old != new
    row = np.arange(len(p))
    both = w["ok"][row, old]
    oldp = p0.max(1)
    newp = p.max(1)
    gain = newp - oldp
    for reason, eligible, score in [
        ("changed", right & change & both & (oldp >= 0.10), newp),
        ("costly", was_right & change & both, newp),
        ("trade", right & w["traded"], newp),
        ("safe", right & w["safe"] & (w["lead"] >= 128), gain),
        ("false_alarm", ~w["first"] & (w["lead"] > 192), newp),
        ("cancelled", ~actual & both, -gain),
        ("premature", w["first"] & (w["lead"] < 96) & (w["outcome"] == new), newp),
    ]:
        ids = np.where(mask & eligible)[0]
        if len(ids) == 0:
            continue
        k = ids[score[ids].argmax()]
        h = w["frame"].iloc[k]
        q = w["q"][k]
        j = w["j"][k, new[k]]
        print(
            "story",
            reason,
            h.demo,
            h["round"],
            h.seconds,
            w["r"][k],
            w["tick"][k],
            slot(g["i"][q]),
            slot(g["j"][q]),
            "actor",
            slot(w["i"][k]),
            "old",
            slot(w["j"][k, old[k]]),
            round(oldp[k], 4),
            "new",
            slot(j),
            round(newp[k], 4),
            "retained",
            round(p[k, old[k]], 4),
            "give_safe",
            round(fresh["give"][k, new[k]], 3),
            round(fresh["safe"][k, new[k]], 3),
            "actual",
            slot(w["who"][k]) if w["first"][k] else "none",
            *[w[key][k] - 64 for key in ("lead", "hp", "own_end", "their_end")],
            "give",
            w["give"][k],
            flush=True,
        )


def alerts(g, z, e, w, split, initial, mask, orig, stale, fresh, records):
    # Common actor risk set. Compare the exact +32 forecast too.
    for task, target in [("late", w["yes"]), ("long", w["yes"] & (w["lead"] >= 128))]:
        options = [("original", orig[task][e]), ("stale", stale[task]), ("update", fresh[task])]
        if task == "late":
            options.extend([(name, fresh[name]) for name in ("silence", "mix")])
        for name, p in options:
            for cut in [None, 0.1, 0.15, 0.20, 0.25, 0.30, 0.40]:
                ids, level = selection(w, mask, p, cut)
                calls(
                    w,
                    "common",
                    split,
                    task,
                    name,
                    ids,
                    level,
                    p,
                    "budget" if cut is None else "call",
                    target,
                    32 if name == "original" else 64,
                    records,
                )
    p0 = orig["late"]
    p = fresh["late"]
    inverse = np.full(len(e), -1)
    inverse[e] = np.arange(len(w["q"]))
    for cut in [None, 0.10, 0.15, 0.20, 0.25, 0.30]:
        ids, level = selection(z, initial, p0, cut)
        calls(
            z,
            "all",
            split,
            "late",
            "original",
            ids,
            level,
            p0,
            "budget" if cut is None else "call",
            z["yes"],
            32,
            records,
        )
        active = ids[e[ids]]
        expired = ids[~e[ids]]
        source = p0[active].argmax(1)
        matches = inverse[active]
        current = p[matches].argmax(1)
        held = source == current
        correctly_named = w["yes"][matches]
        before = correctly_named & (source == w["outcome"][matches])
        after = correctly_named & (current == w["outcome"][matches])
        confidence = p[matches, source]
        survive = w["ok"][matches, source]
        for sub, m in {
            "active": survive | ~survive,
            "alive": survive,
            "changed": ~held & survive,
            "held": held,
            "keep": held & (confidence >= level),
            "withdraw": (~held | (confidence < level)) & survive,
            "new": ~held & (p[matches, current] >= level) & survive,
        }.items():
            if not m.any():
                continue
            k = matches[m]
            records.append(
                dict(
                    split=split,
                    task="late",
                    scope=sub,
                    metric="revision",
                    ref="original",
                    threshold=level,
                    n=len(k),
                    total=len(ids),
                    expired=len(expired),
                    early=(z["lead"][expired] <= 64).sum(),
                    previous=before[m].sum(),
                    correct=after[m].sum(),
                    events=correctly_named[m].sum(),
                    predicted=p[k, current[m]].sum(),
                    prior=p0[active[m], source[m]].sum(),
                    retained=confidence[m].sum(),
                    safe=w["safe"][matches[after & m]].sum(),
                )
            )
    # Effect of revising identities holding the actor and the former candidate alive.
    row = np.arange(len(p))
    old = p0[e].argmax(1)
    top = p.argmax(1)
    current = w["ok"][row, old]
    same = w["ok"][row, stale["late"].argmax(1)]
    comparison = w["yes"] & (top == w["outcome"])
    for name, old_p, condition in (("original", p0[e], current), ("stale", stale["late"], same)):
        prior = old_p.argmax(1)
        was = w["yes"] & (prior == w["outcome"])
        for scope, keep in (
            ("all", mask & condition),
            ("changed", mask & condition & (prior != top)),
            ("changed_above_10", mask & condition & (prior != top) & (p.max(1) >= 0.1)),
        ):
            if keep.sum() < 5:
                continue
            gain = comparison[keep] * 1.0 - was[keep]
            records.append(
                dict(
                    split=split,
                    task="late",
                    scope=scope,
                    metric="rename",
                    ref=name,
                    n=keep.sum(),
                    events=w["yes"][keep].sum(),
                    correct=comparison[keep].sum(),
                    previous=was[keep].sum(),
                    gain=gain.mean(),
                    **stats(w["frame"].loc[keep], gain),
                )
            )
    if split == "strict":
        report_examples(g, w, mask, p0[e], fresh)


def main():
    raw = inputs()
    rows = []
    for key in raw[0]["folds"]:
        evaluate(*raw, key, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "almandinecue.csv", index=False, float_format="%.11g")


if __name__ == "__main__":
    main()
