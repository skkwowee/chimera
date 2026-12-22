"""Magnolia. A named safe return at least one second after a gun kill.

Development only. Retain every Iris opposing gun kill with continuing
round, killer and at least two living victim teammates. Collapse ties
by initial killer and tick. A candidate must shoot that killer dead
64..128 ticks later, and remain alive through +128 or the round end.
Earlier trades, short rounds, other deaths and subsequent losses count
as misses. Five slots on the victim team plus null. At the origin
no forecasts see future duration, poses, participation or events.

Primary strict sum-of-classes Brier on the safe name. Compare Fan to
Route. Both use current inventory, readiness, counts, location, motion,
reciprocal sight, flash, recent emission and damage records and the same
Dahlia two-body navigation probes. Fan adds 16 horizontal directions of
travel for each live candidate. Test at ~62.5 to 250 units, stopping on
collision at head or torso. Check for a ray to the stationary killer's
head or torso with smoke approximated by current ellipsoids. Discount
distances and consider alignment, recent movement toward candidate
openings and the killer's aim back. Neither audibility, awareness,
legal movement, intention nor a causal effect is established.

Strict excludes held map, teams and event. Other panels overlap. Fit
ridge 80 logistic occurrence and a conditional softmax over live names.
Scale only on training folds. Score each clock once even if a player
could return multiple earlier kills. First selects the earliest eligible
origin per round. Hidden excludes all currently clear fan rays, regardless
of aim. Ready also needs at least one probed path to reveal the killer.
Series intervals resample whole series with held forecasts fixed.

Static drops navigation and Fan. Reverse changes only the direction
weight in Fan. Open adds wall-only visibility and alignment with fewer
terms. Swap rotates the added Fan terms across living candidates before
a refit. Wrong rotates final name probabilities. No_survival uses late
occurrence without conditioning on the returner's subsequent survival.
Hazard first estimates the chance of the killer living to the threshold
and the round still being open there. Then multiply by the chance of a
safe late response given that opportunity. Timing multiplies any safe
trade by its conditional chance of being late. All_names uses Timing
but assigns names learned on all safe trades, including earlier ones.

Update at +32 repeats the forecasts among still eligible clocks with
the original deadline, now requiring a trade in +96..128. Do not
directly compare scores between clocks. Update refreshes aim, motion,
sight, emitted gunfire and steps, recorded damage and the travel probes.
Both keep original Dahlia routes. Stale freezes only added Fan terms.
Action adds observed progress in the first half-second after the kill
along the shortest probed opening at origin, with ties toward the
killer. Include only previously hidden candidates with some opening.
Launch requires >35 units toward it after previously traveling <=12
signed units along it in the same span. Inactive is everyone else with
that prior displacement.
Availability keeps only eligibility for the response.
Blocked means a travel above 35 units with no current physical ray.
Emerging requires a current ray. Quiet rules out candidate firearm discharges
and damage received from that killer after origin. Passive reflects
the axis, and Peer rotates the additional terms among live names.
Movement rows summarize these observed groups over eligible candidates.
A residual subtracts the held Fan estimate at +32. A difference in
rates cannot isolate reactions from established travel or fight timing.

Calls take one earliest qualifying forecast per round, preferring larger
scores and then smaller killer slots at a tied tick. Budget100 uses the
held round maxima for retrospective volume only. Lead measures seconds
to the trade on correct calls. Early includes all earlier responses.
Lost means a trade within the correct delay and a returner subsequently
killed. Wrong means a different player made the safe return. Absent
means no qualifying gun trade of any kind by the deadline. Reliability
bins report observed frequency minus predicted probability for the top
name, with the stated threshold indicating each lower bin edge. All
secondary comparisons and development results remain exploratory.

After observing overconfidence at the top of Direct, use a separate
nested sensitivity calibration. Split training series by alternating
size, obtain inner held probabilities for each clock, and adjust each
outer probability by its inner bin's observed-to-expected ratio, with
80 pseudo-examples centered on the inner forecasts. Bins split at
.025, .05, .10, .15 and .20 on safe occurrence, keeping names fixed.
Use the outer training data only. This development choice was made
after inspecting alerts, and needs independent evaluation.

"""

import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from iriscue16 import OUT, data, sight_frames, stats
from jasminecue16 import history, shifted
from quincecue16 import odds
from redbudcue16 import identity
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured


def aim(x):
    yaw, pitch = np.deg2rad(x[..., 3]), np.deg2rad(x[..., 4])
    return np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)


def dot(x, y):
    return np.sum(x * y, axis=-1)


def unit(vec):
    return vec / np.linalg.norm(vec, axis=-1, keepdims=True).clip(min=1)


def forecast_data(z, t):
    h = t["h"]
    n = len(h)
    t["age"] = 0
    t["frame"] = z["frame"].iloc[h].assign(seconds=z["seconds"][h]).reset_index(drop=True)
    t["origin"] = z["tick"][h]
    t["r"] = z["r"][h]
    hero = t["hero"]
    row = np.arange(n)
    peer = 5 * (1 - hero // 5)[:, None] + np.arange(5)
    t["peer"] = peer
    ok = t["mates"][row[:, None], peer]
    t["ok"] = ok
    t["x"] = z["grid"][h, 3]
    t["prior"] = z["grid"][h, 1]
    trader = t["trader"]
    finish = t["target"]["trade"]
    late = (finish >= 64) & (finish <= 128)
    y = late & (t["death"][row, trader] > 128)
    t["yes"] = y
    t["outcome"] = trader % 5
    t["late"] = late
    t["alive"] = (z["remaining"][h] >= 64) & (t["death"][row, hero] >= 64)
    assert ok[row[y], t["outcome"][y]].all() and np.all(t["alive"][y])
    assert len(y) == 8454 and y.sum() == 572
    t["pos"] = np.arange(len(h))
    t["clock"] = t["origin"].copy()
    t["finish"] = finish
    t["any_safe"] = (finish < 999) & (t["death"][row, trader] > 128)
    print("target", n, y.sum(), late.sum(), t["alive"].sum(), flush=True)


def update(z, t):
    h = t["h"]
    x = z["grid"][h, 7]
    row = np.arange(len(h))
    live = x[:, :, 5] > 0
    ok = live[row[:, None], t["peer"]] & t["ok"]
    active = (z["remaining"][h] > 32) & live[row, t["hero"]] & (ok.sum(1) >= 2)
    idx = np.flatnonzero(active)
    row = np.arange(len(idx))
    u = {
        key: t[key][idx]
        for key in ("r", "h", "origin", "hero", "peer", "outcome", "death", "trader", "finish", "any_safe")
    }
    u["events"] = history(z, t, 32)[idx]
    u["frame"] = t["frame"].iloc[idx].reset_index(drop=True)
    u["frame"]["seconds"] += 0.5
    u["x"] = x[idx]
    u["prior"] = z["grid"][u["h"], 5]
    u["age"] = 32
    u["pos"] = idx
    u["clock"] = u["origin"] + 32
    u["ok"] = ok[idx]
    u["mates"] = (live & t["mates"])[idx]
    u["alive"] = (z["remaining"][u["h"]] >= 96) & (u["death"][row, u["hero"]] >= 96)
    u["late"] = (u["finish"] >= 96) & (u["finish"] <= 128)
    u["yes"] = u["late"] & u["any_safe"]
    y = u["yes"]
    assert np.all(u["ok"][row[y], u["outcome"][y]]) and np.all(u["alive"][y])
    assert not (u["finish"] <= 32).any()
    print("update", len(y), y.sum(), flush=True)
    return u


def paths(t):
    n = len(t["hero"])
    rad = np.arange(16) * np.pi / 8
    axes = np.array([np.cos(rad), np.sin(rad), np.zeros(16)], dtype="f").T
    smoke = clouds(t["frame"])
    x = t["x"]
    eye = x[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    chest = x[:, :, :3].copy()
    chest[:, :, 2] += 45 - 14 * x[:, :, 11]
    move = x[:, :, :3] - t["prior"][:, :, :3]
    move[:, :, 2] = 0
    move /= np.linalg.norm(move, axis=-1, keepdims=True).clip(min=62.5)
    look = aim(x)
    raw = np.zeros((n, 5, 16, 7), "f")
    available = np.zeros((n, 5, 16), bool)
    initial = np.zeros((n, 5), bool)
    for name, sub in t["frame"].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        ii, slot = np.where(t["ok"][sub])
        r = sub[ii]
        candidate = t["peer"][r, slot]
        who = t["hero"][r]
        a = eye[r, candidate]
        b = chest[r, candidate]
        head = eye[r, who]
        body = chest[r, who]
        fwd = look[r, candidate]
        back = look[r, who]
        momentum = move[r, candidate] @ axes.T
        initial[r, slot] = (clear(scene, a, head) | clear(scene, a, body)) & ~obscured(smoke, r, a, body)
        idx = np.repeat(np.arange(len(r)), 16)
        direction = np.tile(np.arange(16), len(r))
        for step in range(1, 5):
            v = axes[direction] * 62.5
            start = a[idx] + (step - 1) * v
            mid = b[idx] + (step - 1) * v
            valid = clear(scene, start, start + v) & clear(scene, mid, mid + v)
            idx = idx[valid]
            direction = direction[valid]
            if not len(idx):
                break
            p = start[valid] + v[valid]
            wall = clear(scene, p, head[idx]) | clear(scene, p, body[idx])
            s, di = idx[wall], direction[wall]
            shot = p[wall]
            ok = ~obscured(smoke, r[s], shot, body[s])
            q = r[s], slot[s], di
            cost = np.exp(-step / 3)
            ray = unit(body[s] - shot)
            angle = np.exp(-np.rad2deg(np.arccos(dot(fwd[s], ray).clip(-1, 1))) / 16)
            reverse = np.exp(-np.rad2deg(np.arccos(dot(back[s], -ray).clip(-1, 1))) / 16)
            progress = momentum[s, di]
            base = cost * ok
            values = np.column_stack(
                [
                    base,
                    base * angle,
                    base * np.exp(progress - 1),
                    base * np.exp(-progress - 1),
                    base * angle * (1 - reverse),
                    np.full(len(s), cost),
                    cost * angle,
                ]
            )
            raw[q] = np.maximum(raw[q], values)
            available[q] |= ok
        del mesh, scene, tri
    ray = raw[:, :, :, 0]
    r = np.arange(n)[:, None]
    pe = t["peer"]
    v = t["x"][r, t["hero"][:, None], :3] - x[r, pe, :3]
    score = ray + 0.001 * (unit(v) @ axes.T)
    t["direction"] = axes[score.argmax(2)] * available.any(2)[:, :, None]
    t["initial"] = initial
    t["possible"] = available.any(2)
    peak = raw.max(2)

    def subset(turn):
        return np.stack([peak[:, :, 0], peak[:, :, 1], peak[:, :, turn], peak[:, :, 4], available.mean(2)], 2)

    return dict(
        fan=subset(2),
        reverse=subset(3),
        open=np.stack([peak[:, :, 5], peak[:, :, 6], (raw[:, :, :, 5] > 0).mean(2)], 2),
    )


def features(z, t, left, right, probes):
    hero = t["hero"]
    row = np.arange(len(hero))
    ix = row[:, None]
    peer = t["peer"]
    ok = t["ok"]
    h = t["h"]
    x = t["x"]
    e = x[row, hero]
    prior = t["prior"]
    c = x[ix, peer]
    signal = t["events"]
    sig = signal[ix, peer]
    current = left[t["pos"][:, None], t["age"] // 8, peer]
    back = right[t["pos"][:, None], t["age"] // 8, peer]
    motion = x[:, :, :3] - prior[:, :, :3]
    toward = unit(e[:, None, :3] - c[:, :, :3])
    approach = dot(motion[ix, peer], toward).clip(-64, 64)
    step = np.linalg.norm(motion[ix, peer], axis=2).clip(max=64)
    facing = dot(motion[row, hero, None], -toward).clip(-64, 64)
    ready = (c[:, :, 8] > 0) & (c[:, :, 9] == 0) & (c[:, :, 14] <= 0)
    other = (x[:, :, 5] > 0) & ~t["mates"] & (np.arange(10) != hero[:, None])
    if t["age"]:
        with np.load(OUT / "foxglovecue-lines-local.npz") as f:
            np.testing.assert_array_equal(f["kills"], z["kills"])
            g = f["g"][h]
    else:
        g = z["geom"][h, 1]
    threat = (g[:, :, :, 6] * other[:, :, None]).max(1)[ix, peer]
    nav = z["paths"][h[:, None], peer * 5 + hero[:, None] % 5, 0]
    # Live candidates have stable absolute slots. No player names used.
    base = np.stack(
        [
            c[:, :, 5],
            c[:, :, 7],
            ready,
            step,
            approach,
            facing,
            current[:, :, 0],
            current[:, :, 1],
            current[:, :, 2],
            current[:, :, 3],
            current[:, :, 4],
            current[:, :, 6],
            back[:, :, 3],
            back[:, :, 4],
            back[:, :, 6],
            threat,
            sig[:, :, 0],
            sig[:, :, 1],
            sig[:, :, 4],
            sig[:, :, 5],
        ],
        axis=2,
    )
    actor = np.c_[
        t["frame"].seconds,
        hero < 5,
        ok.sum(1),
        other.sum(1),
        e[:, [5, 7, 8, 9, 10, 13, 14]],
        signal[row, hero, :4],
        np.linalg.norm(motion[row, hero], axis=1).clip(max=64),
    ]
    route = nav[:, :, [1, 2, 5, 7, 11, 12]]

    def pool(q):
        return np.where(ok[:, :, None], q, -1e6).max(1)

    def combine(values):
        q = np.concatenate(values, 2)
        return np.ascontiguousarray(np.c_[actor, pool(q)], float), np.ascontiguousarray(q, float)

    out = dict(
        static=combine([base]),
        route=combine([base, route]),
        **{name: combine([base, route, probe]) for name, probe in probes.items()},
    )
    # Check whether yaw, activity and shot opportunities have to belong
    # to the same candidate. Refit with only the added fan reassigned.
    keys = np.sort(np.where(ok, np.arange(5), 5), 1)
    alt = keys[ix, ok.cumsum(1) % ok.sum(1, keepdims=True)]
    out["swap"] = combine([base, route, probes["fan"][ix, alt]])
    return out


def calibrate(x, series, tr, te, y, p):
    ids, n = np.unique(series[tr], return_counts=True)
    half = np.isin(series, ids[np.argsort(-n, kind="stable")[::2]])
    ins = np.zeros(len(y))
    for pick in (half, ~half):
        train = tr & ~pick
        valid = tr & pick
        assert not (te & train).any() and not (te & valid).any()
        ins[valid] = odds(x, train, valid, y)
    bins = [0.025, 0.05, 0.1, 0.15, 0.2]
    idx = np.searchsorted(bins, ins[tr])
    count = np.bincount(idx, minlength=6)
    obs = np.bincount(idx, y[tr].astype(float), minlength=6)
    expected = np.bincount(idx, ins[tr], minlength=6)
    factor = (obs * count / expected.clip(min=1e-12) + 80) / (count + 80)
    return np.minimum(0.999, p * factor[np.searchsorted(bins, p)])


def fits(z, t, fields, split):
    h = t["h"]
    safe = t["yes"]
    live = t["alive"]
    test = z["test"][split][:, h]
    train = z["train"][split][:, h]
    held = test.any(0)
    assert test.sum(0).max() == 1 and not (train & test).any()
    names = list(fields) if split == "strict" else ["route", "fan"]
    bank = {}
    start = time.time()
    for key in names:
        tx, px = fields[key]
        prob = np.zeros_like(t["ok"], dtype=float)
        direct = np.zeros_like(prob)
        kill = np.zeros_like(prob)
        either = np.zeros_like(prob)
        wide = np.zeros_like(prob)
        adjusted = np.zeros_like(prob)
        for fit, te in zip(train, test, strict=True):
            if not te.any():
                continue
            namescore = identity(px, fit, te, t)
            p = odds(tx, fit, te, safe)
            prob[te] = p[:, None] * namescore
            if key in ("fan", "route"):
                avoid = odds(tx, fit, te, live)
                cond = odds(tx, fit & live, te, safe)
                direct[te] = (avoid * cond)[:, None] * namescore
                event = t["any_safe"]
                probability = odds(tx, fit, te, event)
                timing = odds(tx, fit & event, te, safe)
                either[te] = (probability * timing)[:, None] * namescore
                if key == "fan" and split == "strict":
                    adjusted[te] = calibrate(tx, t["frame"].series.to_numpy(), fit, te, safe, p)[:, None] * namescore
                    pl = odds(tx, fit, te, t["late"])
                    kill[te] = pl[:, None] * namescore
                    q = identity(px, fit, te, dict(t, yes=event))
                    wide[te] = (probability * timing)[:, None] * q
        bank[key] = prob
        if key in ("fan", "route"):
            bank["hazard_" + key] = direct
            bank["timing_" + key] = either
        if key == "fan" and split == "strict":
            bank["nested"] = adjusted
            bank["no_survival"] = kill
            bank["all_names"] = wide
        print("fit", split, key, round(time.time() - start, 1), flush=True)
    if split == "strict":
        bank["wrong"] = shifted(bank["fan"], t["ok"])
        bank["uniform"] = bank["fan"].sum(1, keepdims=True) * t["ok"] / t["ok"].sum(1, keepdims=True)
    for v in bank.values():
        assert np.all((v >= 0) & (v <= 1)) and np.all(v.sum(1) <= 1.00001) and not v[~t["ok"]].any()
    return held, bank


def ece(p, y):
    idx = np.searchsorted([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5], p)
    return np.abs(np.bincount(idx, weights=p - y)).sum() / len(y)


def scores(t, split, held, bank, rows):
    truth = t["yes"][:, None] & (np.arange(5) == t["outcome"][:, None])
    checks = [("fan", key) for key in bank if key not in ("fan", "hazard_route", "timing_route")]
    checks += [
        ("hazard_fan", "hazard_route"),
        ("timing_fan", "timing_route"),
        ("hazard_fan", "fan"),
        ("timing_fan", "fan"),
        ("hazard_route", "route"),
    ]
    if "all_names" in bank:
        checks += [("all_names", "timing_fan"), ("nested", "fan")]
    if "action" in bank:
        checks += [("action", "fan"), ("action", "passive"), ("action", "peer"), ("action", "availability")]
    scope = {"all": held}
    if split == "strict":
        _, k = np.unique(t["r"], return_index=True)
        scope.update(
            first=np.isin(np.arange(len(held)), k) & held,
            hidden=held & ~t["initial"].any(1),
            ready=held & t["possible"].any(1) & ~t["initial"].any(1),
        )
    for label in ("named", "occurrence"):
        scores = {}
        for name, val in bank.items():
            p = val.sum(1)
            y = t["yes"]
            loss = (p - y) ** 2
            chance = p
            if label == "named":
                loss += ((val - truth) ** 2).sum(1)
                chance = (val * truth).sum(1)
            scores[name] = loss, -np.log(np.where(y, chance, 1 - p).clip(min=1e-12))
        for key, ref in checks:
            if label == "occurrence" and ref in ("wrong", "uniform", "swap"):
                continue
            for mode, sel in scope.items():
                if mode != "all" and (ref != "route" or key != "fan"):
                    continue
                q = bank[key][sel]
                p = q.sum(1)
                y = t["yes"][sel]
                correct = truth[sel][np.arange(len(y)), q.argmax(1)]
                gain = scores[ref][0][sel] - scores[key][0][sel]
                rows.append(
                    dict(
                        task=label,
                        age=t["age"],
                        split=split,
                        scope=mode,
                        model=key,
                        ref=ref,
                        n=len(y),
                        positives=y.sum(),
                        named=correct.sum(),
                        forecast=p.mean(),
                        rate=y.mean(),
                        top=q.max(1).mean(),
                        ece=ece(p, y),
                        top_ece=ece(q.max(1), correct),
                        prior_score=scores[ref][0][sel].mean(),
                        score=scores[key][0][sel].mean(),
                        log_gain=(scores[ref][1][sel] - scores[key][1][sel]).mean(),
                        gain=gain.mean(),
                        **stats(t["frame"].iloc[sel], gain),
                    )
                )
                if label == "named" and mode == "all" and (ref == "route" or split == "strict"):
                    print(
                        "score",
                        split,
                        t["age"],
                        key,
                        ref,
                        len(y),
                        y.sum(),
                        correct.sum(),
                        np.round(
                            [rows[-1][k] for k in ("prior_score", "score", "gain", "series_low", "series_high")], 6
                        ),
                        flush=True,
                    )


def alerts(t, bank, rows):
    n = len(t["r"])
    row = np.arange(n)
    for name in ("fan", "route", "hazard_fan", "timing_fan", "nested"):
        p = bank[name]
        top = p.max(1)
        who = p.argmax(1)
        yes = t["yes"]
        correct = yes & (who == t["outcome"])
        bins = [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.01]
        for low, high in pairwise(bins):
            keep = (top >= low) & (top < high)
            if keep.sum():
                diff = correct[keep] - top[keep]
                rows.append(
                    dict(
                        task="reliability",
                        age=t["age"],
                        model=name,
                        threshold=low,
                        n=keep.sum(),
                        named=correct[keep].sum(),
                        forecast=top[keep].mean(),
                        rate=correct[keep].mean(),
                        gain=diff.mean(),
                        **stats(t["frame"].iloc[keep], diff),
                    )
                )
        _, ix = np.unique(t["r"][np.argsort(-top)], return_index=True)
        peaks = top[np.argsort(-top)[ix]]
        for label, low in [("fixed", v) for v in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)] + [
            ("budget100", np.sort(peaks)[-100])
        ]:
            keep = np.flatnonzero(top >= low)
            if not len(keep):
                continue
            order = np.lexsort((t["hero"][keep], -top[keep], t["clock"][keep], t["r"][keep]))
            keep = keep[order]
            keep = keep[np.r_[True, np.diff(t["r"][keep]) != 0]]
            hits = keep[correct[keep]]
            delay = (t["finish"][hits] - t["age"]) / 64
            early = t["finish"][keep] < 64 + t["age"]
            gone = t["late"][keep] & ~yes[keep]
            absent = t["finish"][keep] == 999
            wrong = yes[keep] & ~correct[keep]
            assert len(keep) == len(hits) + sum(q.sum() for q in (early, gone, absent, wrong))
            residual = correct[keep] - top[keep]
            rows.append(
                dict(
                    task="calls",
                    age=t["age"],
                    scope=label,
                    model=name,
                    threshold=low,
                    n=len(keep),
                    positives=yes[keep].sum(),
                    named=len(hits),
                    rate=len(hits) / len(keep),
                    forecast=top[keep].mean(),
                    early=early.sum(),
                    lost=gone.sum(),
                    absent=absent.sum(),
                    wrong=wrong.sum(),
                    lead=np.median(delay) if len(hits) else np.nan,
                    gain=residual.mean(),
                    **stats(t["frame"].iloc[keep], residual),
                )
            )
            if low == 0.15 or label == "budget100":
                print(
                    "calls",
                    name,
                    t["age"],
                    label,
                    round(low, 3),
                    len(keep),
                    len(hits),
                    round(top[keep].mean(), 3),
                    rows[-1]["lead"],
                )
        if name != "fan":
            continue
        for mode, sel in dict(
            good=correct,
            hidden=correct & ~t["initial"][row, who],
            early=t["finish"] < 64 + t["age"],
            lost=t["late"] & ~yes,
            absent=t["finish"] == 999,
        ).items():
            ids = np.flatnonzero(sel)
            for k in ids[np.argsort(-top[ids])[:1]]:
                meta = t["frame"].iloc[k]
                print(
                    "case",
                    mode,
                    t["age"],
                    meta.demo,
                    meta["round"],
                    t["r"][k],
                    t["clock"][k],
                    t["hero"][k],
                    t["peer"][k, who[k]],
                    round(top[k], 3),
                    t["finish"][k],
                    t["trader"][k],
                    t["death"][k, t["peer"][k, who[k]]],
                    flush=True,
                )


def response(z, t, u, fields):
    ids = u["pos"]
    h = u["h"]
    peer = u["peer"]
    ix = np.arange(len(h))[:, None]
    eligible = (t["possible"] & ~t["initial"])[ids] & u["ok"]
    heading = t["direction"][ids]
    raw = z["grid"][h]
    at = raw[ix, 3, peer, :3]
    after = raw[ix, 7, peer, :3] - at
    before = at - raw[ix, 0, peer, :3]
    signal = u["events"][ix, peer]
    quiet = (signal[:, :, 0] == 0) & (signal[:, :, 5] == 0)
    old = dot(before, heading)
    cur = dot(after, heading)
    pre = (old <= 12) & eligible
    moving = cur > 35
    u["groups"] = dict(
        available=eligible,
        emerging=eligible & moving & u["initial"],
        blocked=eligible & moving & ~u["initial"],
        launch=pre & moving,
        ongoing=eligible & ~pre & moving,
        inactive=pre & ~moving,
        quiet_launch=pre & moving & quiet,
        quiet_inactive=pre & ~moving & quiet,
        stopped=eligible & ~pre & ~moving,
    )
    base, q = fields["fan"]

    def add(direction):
        delta = dot(after, direction)
        previous = dot(before, direction)
        arrival = (delta > 35) & eligible
        launch = (previous <= 12) & arrival
        quality = np.maximum(delta, 0) / 125
        return np.stack([eligible, arrival, launch, launch & quiet, arrival & u["initial"], quality * eligible], axis=2)

    alt = np.sort(np.where(u["ok"], np.arange(5), 5), 1)[ix, u["ok"].cumsum(1) % u["ok"].sum(1, keepdims=True)]
    info = add(heading)
    for name, value in dict(
        action=info, passive=add(-heading), peer=info[ix, alt], availability=info[:, :, :1]
    ).items():
        terms = np.where(u["ok"][:, :, None], value, 0)
        fields[name] = np.c_[base, terms.max(1)], np.concatenate([q, terms], 2)


def reaction_summary(t, bank, rows):
    row = np.arange(len(t["ok"]))[:, None]
    yes = t["yes"][:, None] & (np.arange(5) == t["outcome"][:, None])
    late = t["late"][:, None] & (np.arange(5) == t["outcome"][:, None])
    early = (t["finish"] < 96)[:, None] & (np.arange(5) == t["outcome"][:, None])
    loss = t["death"][row, t["peer"]] <= 128
    for tag, mask in t["groups"].items():
        i, j = np.where(mask)
        p = bank["fan"][i, j]
        y = yes[i, j]
        diff = y - p
        rows.append(
            dict(
                task="response",
                age=32,
                scope=tag,
                n=len(y),
                positives=y.sum(),
                named=late[i, j].sum(),
                early=early[i, j].sum(),
                lost=loss[i, j].sum(),
                rate=y.mean(),
                forecast=p.mean(),
                gain=diff.mean(),
                **stats(t["frame"].iloc[i], diff),
            )
        )
        print(
            "action",
            tag,
            len(y),
            y.sum(),
            early[i, j].sum(),
            round(p.mean(), 4),
            round(y.mean(), 4),
            round(diff.mean(), 4),
        )
    for yes_tag, no_tag in (
        ("blocked", "emerging"),
        ("launch", "inactive"),
        ("quiet_launch", "quiet_inactive"),
        ("ongoing", "stopped"),
    ):
        a, b = t["groups"][yes_tag], t["groups"][no_tag]
        series, ix = np.unique(t["frame"].series, return_inverse=True)
        n = len(series)
        draw = np.random.default_rng(809).multinomial(n, np.ones(n) / n, size=3000)
        for key, raw in dict(actual=yes, residual=yes - bank["fan"], loss=loss).items():

            def resample(select, raw=raw, draw=draw, ix=ix):
                num = draw @ np.bincount(ix, (raw * select).sum(1))
                den = draw @ np.bincount(ix, select.sum(1))
                return num / np.where(den > 0, den, np.nan)

            diff = resample(a) - resample(b)
            ci = np.nanpercentile(diff, [2.5, 97.5])
            rows.append(
                dict(
                    task="movement",
                    age=32,
                    scope=key,
                    model=yes_tag,
                    ref=no_tag,
                    n=a.sum() + b.sum(),
                    rate=raw[a].mean(),
                    prior=raw[b].mean(),
                    gain=raw[a].mean() - raw[b].mean(),
                    series_n=n,
                    series_low=ci[0],
                    series_high=ci[1],
                )
            )
    keep = t["groups"]["launch"] & yes
    i, j = np.where(keep)
    for p in np.argsort(-bank["fan"][i, j])[:3]:
        k = i[p]
        m = t["frame"].iloc[k]
        print(
            "launch",
            m.demo,
            m["round"],
            t["r"][k],
            t["clock"][k],
            t["hero"][k],
            t["peer"][k, j[p]],
            t["finish"][k],
            t["groups"]["quiet_launch"][k, j[p]],
            bank["fan"][k, j[p]],
            flush=True,
        )


def main():
    z, t = data()
    forecast_data(z, t)
    left, right = sight_frames(z, t)
    probes = paths(t)
    fields = features(z, t, left, right, probes)
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        held, bank = fits(z, t, fields, split)
        scores(t, split, held, bank, rows)
        if split == "strict":
            assert held.all()
            alerts(t, bank, rows)
    u = update(z, t)
    recent = paths(u)
    recent["stale"] = probes["fan"][u["pos"]]
    fresh = features(z, u, left, right, recent)
    response(z, t, u, fresh)
    for split in ("strict", "maps", "teams", "extra"):
        held, bank = fits(z, u, fresh, split)
        scores(u, split, held, bank, rows)
        if split == "strict":
            assert held.all()
            alerts(u, bank, rows)
            reaction_summary(u, bank, rows)
    pd.DataFrame(rows).to_csv(OUT / "magnoliacue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
