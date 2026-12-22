"""Camellia. Predict a delayed trade versus a repeat after a firearm kill.

Primary fixed before scoring. On the same Aster development opportunities
as Bayberry at kill +0, predict the first subsequent opposing gun death
involving the killer through +128. A unique event in 64..128 names the
other player and whether that player kills the killer (trade) or dies to
the killer (repeat). Earlier, absent and tied events are null. Keep all
clocks with the round ongoing, killer alive and a surviving opponent.

Primary compares Strength to Route on the strict summed 21-state Brier.
Reuse Bayberry's exact Route occurrence and name estimates. Replace the
conditional role with one trained on ALL eligible opposing gun deaths in
the development training demos for that fold. The role model trains only
on events 64..128 ticks later, with their true participant as supervision.
Apply it to every possible opposing participant at test time. Compare late
direction conditional on actual participant only as a separate diagnostic.

Active weapon, clip, armor, helmet, health, reload and recent fire reflect
combat readiness. Model these as differences in current resources, aim,
approach, competing pressure and access to the opposing firing lane.
All navigation uses Bayberry's 81 joint locations including smoke. The
same opening eligibility and weapon model apply before and after plant.
Only current and historical observations through the tick are inputs.

Core removes movement and gun terms. Gear removes movement terms. Old
uses pre-kill weapon state from 16 ticks earlier. Flip swaps weapon terms
at inference only. Selected trains on the narrow Aster anchors only.
Outside excludes Aster anchors from training. Pooled includes earlier
outcomes. Constant uses the training trade fraction. Direct, Route, Average
and Pooled_role use Bayberry. All refits both timing hazards and name law
on the expanded training set. Assignment and Timing replace only one of
those components. Half averages All and Strength. Prior_role keeps this
mixture but restores Route direction. Commentaries at 10% for a named
role and 20% for an undirected pair use the same first Route alert for
all models (Matched) or its own clock (Own). Gain on commentary
rows is improved accuracy versus Route on those same clocks.
Logistic and softmax
penalties match Bayberry, 60 for direction and 80 for timing and name.

Given_role accuracy forecasts the more likely direction after being given
the correct participant and event. Top predicts one name and direction
without any such knowledge and retains misses. Alerts stop at the first
threshold crossing per round with ties broken on score then slots.
Volume cutoffs are retrospective on test maxima, others fixed. Lead is
median seconds on hits. Clean counts hits with no subsequent gun damage
involving killer before +64. Early_same counts otherwise correct calls
under one second. Positive gains lower loss. Fixed forecasts use a series
bootstrap. Clocks within rounds overlap and panels share data, including
strict, which excludes event, map and teams. Observational associations
cannot establish perception, help, intention or causal contribution.

Build anonymous local archives in four bounded calls with arguments
0 1, 1 2, 2 3, 3 4. Run with no arguments to score. Local geometry
cache is derived only from those episodes and the same demo smoke data.
"""

import sys
from itertools import pairwise

import numpy as np
import pandas as pd
from astercue16 import labels, opportunity
from bayberrycue16 import data, opening, routes
from bayberrycue16 import fit as bay_fit
from costhurt16 import ALIASES
from fireclock16 import GUNS
from gaplivecache16 import FIELDS, DemoParser, sources
from history16 import OUT, development
from quincecue16 import odds
from redbudcue16 import identity
from salalbank16 import geometry
from teakcue16 import stats


def all_kills():
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    r, tick, i, j, gun, kind, hp = ev.T
    use = (gun == 1) & (kind == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    return ev[use, :4]


def extract(path, events, frame):
    link = OUT / "smokecenters_local" / (str(frame.series.iloc[0]) + "_" + frame.demo.iloc[0] + ".npz")
    bounds = np.load(link)["rounds"]
    start, end = bounds[frame["round"].to_numpy() - 1].T
    tick = events[:, 1]
    assert ((tick >= start) & (tick <= end)).all()
    times = np.stack((np.maximum(start, tick - 16), tick), 1)
    rows = DemoParser(str(path)).parse_ticks(
        ["team_num", "active_weapon_name", "has_helmet", *FIELDS], ticks=np.unique(np.r_[times.ravel(), start]).tolist()
    )
    rows = rows[rows.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert rows.index.is_unique
    roster = {}
    for t in np.unique(start):
        f = rows.loc[t]
        sides = [sorted(f.index[(f.team_num == s) & (f.health > 0)]) for s in (2, 3)]
        assert list(map(len, sides)) == [5, 5]
        roster[t] = sides[0] + sides[1]
    ids = np.array([roster[t] for t in start], np.uint64)
    index = pd.MultiIndex.from_arrays(
        [np.repeat(times.ravel(), 10), np.broadcast_to(ids[:, None], (*times.shape, 10)).ravel()]
    )
    table = rows.reindex(index)
    x = table[FIELDS].fillna(0).to_numpy("f").reshape(len(ids), 2, 10, -1)
    active = table.active_weapon_name.fillna("").str.lower().str.replace("[^a-z0-9]", "", regex=True).replace(ALIASES)
    weapon = active.where(active.isin(GUNS), "").to_numpy("U16").reshape(len(ids), 2, 10)
    helmet = table.has_helmet.eq(True).to_numpy(bool).reshape(len(ids), 2, 10)
    return dict(x=x, weapon=weapon, helmet=helmet, seconds=(tick - start) / 64, remaining=end - tick)


def file(k):
    return OUT / f"camelliacue-{k}-local.npz"


def cache(begin, stop):
    kills = all_kills()
    d = development()[0].iloc[kills[:, 0]].reset_index(drop=True)
    groups = d.groupby(d.series.astype(str) + "/" + d.demo, sort=True).indices
    lookup = {key: path for path, key in sources() if key in groups}
    assert len(groups) == len(lookup)
    for k in range(begin, stop):
        if file(k).exists():
            continue
        records = []
        for key, ix in list(groups.items())[k::4]:
            a = extract(lookup[key], kills[ix], d.iloc[ix])
            records.append(dict(ix=ix, kills=kills[ix], **a))
            print(k, len(records), len(ix), flush=True)
        np.savez_compressed(file(k), **{f: np.concatenate([u[f] for u in records]) for f in records[0]})


def read():
    shards = []
    for part in range(4):
        with np.load(file(part)) as f:
            shards.append({k: f[k] for k in f.files})
    z = {k: np.concatenate([item[k] for item in shards]) for k in shards[0]}
    order = z["ix"].argsort()
    z = {k: v[order] for k, v in z.items()}
    np.testing.assert_array_equal(z["ix"], np.arange(len(order)))
    np.testing.assert_array_equal(z["kills"], all_kills())
    r, tick, i, j = z["kills"].T
    d = development()[0].iloc[r].reset_index(drop=True)
    z.update(r=r, tick=tick, i=i, j=j, frame=d, start=tick - (z["seconds"] * 64).astype(int))
    with np.load(OUT / "islegrid-local.npz") as f:
        idx = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][idx], r)
        z["train"] = {k: f[k + "_train"][:, idx] for k in ("strict", "maps", "teams", "extra")}
    labels(z)
    row = np.arange(len(i))
    live = z["x"][:, -1, :, 5] > 0
    hero = live[row, i]
    ok = live & (np.arange(10) // 5 != i[:, None] // 5)
    active = hero & ok.any(1) & (z["remaining"] > 0)
    late = (z["when"] >= 64) & (z["helper"] >= 0) & active
    assert ok[row[late], z["helper"][late]].all()
    z.update(ok=ok, active=active, yes=late, outcome=z["helper"], age=0)
    print("development", len(row), active.sum(), late.sum(), z["trade"][late].sum(), flush=True)
    return z


def ground(z):
    path = OUT / "camelliacue-grid-local.npz"
    if not path.exists():
        d = z["frame"]
        z["poses"] = z["x"][:, [0, 0, 1]]
        nav = routes(z, z)["route"]
        print("projected", nav.shape, flush=True)
        time = z["seconds"][:, None] + np.array([-0.25, 0])
        g = geometry(d, z["x"], np.arange(len(d)), time.clip(min=0))
        np.savez_compressed(path, kills=z["kills"], nav=nav, geom=g)
    with np.load(path) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        z.update(nav=f["nav"], geom=f["geom"])


def features(z):
    kill = z["i"]
    row = np.arange(len(kill))
    turn = row, kill
    x = z["x"][:, 1]
    old = z["x"][:, 0]
    moving = x[:, :, :3] - old[:, :, :3]
    speed = np.linalg.norm(moving, axis=2).clip(max=64)
    rel = x[turn][:, None, :3] - x[:, :, :3]
    dist = np.linalg.norm(rel, axis=2).clip(min=1)
    helper = (rel * moving).sum(2) / dist
    shooter = -(rel * moving[turn][:, None]).sum(2) / dist
    live = x[:, :, 5] > 0
    ok = z["ok"]
    mates = live & ~ok
    pulse = z["pulse"][:, 0]
    nav = z["nav"]
    g = z["geom"][:, 1]
    a = g[row, :, kill]
    b = g[turn]
    # Pick a different friendly opponent for the helper, excluding killer.
    other = mates & (np.arange(10) != kill[:, None])
    cross = (other[:, :, None] * g[:, :, :, 6]).max(1)
    risk = (other[:, None, :] * g[:, :, :, 6]).max(2)
    hnav = nav[:, :, 4]
    knav = nav[:, :, 3]
    pressure = nav[:, :, 0] * ok
    competing = (pressure.sum(1)[:, None] - pressure) * ok
    exposed = (a[:, :, 6] * ok).sum(1)[:, None] - a[:, :, 6]
    vulnerable = (g[row, :, kill, 3] * ok).sum(1)[:, None] - a[:, :, 3]

    def diff(m):
        v = m.astype(float)
        return v - v[turn][:, None]

    def gun_info(k):
        shot = z["weapon"][:, k]
        guns = z["x"][:, k]
        ammo = guns[:, :, 8]
        active = (shot != "") & (ammo > 0) & (guns[:, :, 9] == 0)
        rifle = np.isin(shot, ["ak47", "m4a1", "m4a1_silencer", "aug", "famas", "galilar", "sg556"])
        scope = np.isin(shot, ["awp", "ssg08", "scar20", "g3sg1"])
        sidearm = np.isin(
            shot,
            ["deagle", "revolver", "usp_silencer", "glock", "hkp2000", "p250", "elite", "fiveseven", "tec9", "cz75a"],
        )
        return np.stack(
            [
                active,
                rifle,
                scope,
                sidearm,
                (shot == "awp"),
                (shot == "deagle"),
                active & (ammo <= 4),
                np.minimum(ammo, 12),
                guns[:, :, 9],
                guns[:, :, 10],
                guns[:, :, 14] > 0,
            ],
            2,
        )

    gun = gun_info(1)
    stale = gun_info(0)
    hp = x[:, :, 5]
    protection = np.stack([np.log1p(hp), hp > 32, hp > 65, x[:, :, 6] > 0, z["helmet"][:, 1], x[:, :, 7] / 4000], 2)
    motion = np.stack(
        [
            diff(speed),
            helper - shooter,
            nav[:, :, 2] - nav[:, :, 1],
            hnav - knav,
            (hnav - knav) / (nav[:, :, 0] + 0.04),
            exposed - cross,
            vulnerable - risk,
            competing,
        ],
        2,
    )
    signal = np.stack(
        [
            diff(pulse[:, :, 0]),
            diff(pulse[:, :, 2]),
            diff(pulse[:, :, 3]),
            diff(pulse[:, :, 6]),
            pulse[:, :, 7] - pulse[:, :, 8],
        ],
        2,
    )
    aim = np.stack(
        [a[:, :, 3] - b[:, :, 3], a[:, :, 4] - b[:, :, 4], a[:, :, 5] - b[:, :, 5], a[:, :, 6] - b[:, :, 6]], 2
    )
    core = np.concatenate([diff(protection), aim, signal], 2)
    gear = np.concatenate([core, diff(gun)], 2)
    full = np.concatenate([gear, motion], 2)
    stale = np.concatenate([core, diff(stale), motion], 2)
    wrong = np.concatenate([core, -diff(gun), motion], 2)
    # Wrong swaps gear between the two at test only. No change to fit.
    variant = {"strength": full, "old": stale, "flip": wrong, "gear": gear, "core": core}
    actor = np.concatenate(
        [
            protection,
            gun[:, :, [0, 1, 2, 6, 7, 8]],
            pulse[:, :, [0, 2, 3, 6, 7, 8]],
            nav,
            np.stack([speed, helper, shooter, cross, risk], 2),
            a[:, :, [0, 1, 3, 4, 6]],
            b[:, :, [3, 4, 6]],
        ],
        2,
    )
    summary = np.c_[
        kill < 5,
        live.sum(1),
        ok.sum(1),
        z["seconds"],
        protection[turn],
        gun[turn],
        pulse[turn],
        speed[turn],
        (actor * ok[:, :, None]).max(1),
    ]
    return variant, actor, summary


def match(z, t, o):
    ix = pd.MultiIndex.from_arrays(z["kills"].T)
    assert ix.is_unique
    k = ix.get_indexer(pd.MultiIndex.from_arrays([t[j] for j in ("r", "tick", "i", "j")]))
    assert (k >= 0).all() and len(np.unique(k)) == len(k)
    np.testing.assert_array_equal(z["x"][k], t["poses"][:, 1:3])
    np.testing.assert_array_equal(z["active"][k], o["active"])
    np.testing.assert_array_equal(z["when"][k], t["when"])
    np.testing.assert_array_equal(z["helper"][k], t["helper"])
    np.testing.assert_array_equal(z["trade"][k], t["trade"])
    for split, train in z["train"].items():
        np.testing.assert_array_equal(train[:, k], t["folds"][split][0])
    return k


def factors(z, t, o, f, idx, split):
    """All broad-model training uses the same embargo as the selected test."""
    variant, actor, state = f
    broad = z["yes"]
    original = np.zeros(len(broad), bool)
    original[idx] = True
    candidate = np.zeros_like(original)
    outcome = z["helper"]
    use = z["active"]
    panel = z["train"][split]
    covered = np.zeros_like(broad)
    late = broad[idx]
    test, prior = bay_fit(t, o, split, late, t["when"] < 64, {"route": z["nav"][idx]}, False)
    allocated = prior["route"][:, :10] + prior["route"][:, 10:20]
    ticket = allocated.sum(1)
    scores = {key: np.zeros_like(z["ok"], float) for key in [*variant, "selected", "pooled", "outside", "constant"]}
    mass = np.zeros(len(use))
    names = np.zeros_like(scores["strength"])
    role_trials = []
    for tr, h in zip(panel, t["folds"][split][1], strict=True):
        candidate[:] = False
        candidate[idx] = h
        assert not (tr & candidate).any()
        testable = use & candidate
        assert not (testable & covered).any()
        covered |= testable
        if not testable.any():
            continue
        # Training identifiers matched at demo level, regardless of clock.
        # The held labels never choose an actor or change a forecast.
        u, w = np.where(testable[:, None] & z["ok"])
        selected = tr & broad & original
        train = tr & broad
        assert train.sum() > selected.sum()
        role_trials.append((train.sum(), selected.sum()))
        scores["constant"][u, w] = z["trade"][train].mean()
        for key in scores:
            if key == "constant":
                continue
            window = {"selected": selected, "pooled": tr & use & (outcome >= 0), "outside": train & ~original}.get(
                key, train
            )
            ref = key if key in ("gear", "core", "old") else "strength"
            features = variant[ref]
            compare = variant["flip"] if key == "flip" else features
            ix = np.flatnonzero(window)
            x = np.vstack([features[ix, outcome[ix]], compare[u, w]])
            y = np.r_[z["trade"][ix], np.zeros(len(u))]
            keep = np.arange(len(x)) < len(ix)
            scores[key][u, w] = odds(x, keep, ~keep, y, penalty=60)
        # Fit timing and participant law on the larger population too.
        early = z["when"] < 64
        base = tr & use
        survive = 1 - odds(state, base, testable, early)
        hazard = odds(state, base & ~early, testable, broad)
        mass[testable] = survive * hazard
        names[testable] = identity(actor, base, testable, z)
    np.testing.assert_array_equal(covered[idx], test)

    def pair(p, role):
        return np.c_[p * role, p * (1 - role), 1 - p.sum(1)]

    bank = {k: prior[k] for k in ("route", "direct", "pooled_role", "average")}
    for key, v in scores.items():
        bank[key] = pair(allocated, v[idx])
    source = scores["strength"][idx]
    bank["all"] = pair(mass[idx, None] * names[idx], source)
    bank["assignment"] = pair(ticket[:, None] * names[idx], source)
    bank["timing"] = pair(allocated / np.maximum(ticket[:, None], 1e-12) * mass[idx, None], source)
    bank["half"] = (bank["all"] + bank["strength"]) / 2
    combined = bank["half"][:, :10] + bank["half"][:, 10:20]
    original_role = prior["route"][:, :10] / allocated.clip(min=1e-16)
    bank["prior_role"] = pair(combined, original_role)
    for p in bank.values():
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-12)
        assert (p > -1e-10).all() and np.isfinite(p).all()
        np.testing.assert_allclose((p[:, :10] + p[:, 10:20])[~o["ok"]], 0)
    print("training", split, len(role_trials), np.min(role_trials, 0), np.max(role_trials, 0), flush=True)
    return test, bank


def evaluation(t, o, split, test, bank, rows):
    dt = t["when"]
    late = (dt >= 64) & o["yes"]
    target = t["helper"] + 10 * (~t["trade"])
    truth = np.eye(21)[np.where(late, target, 20)]
    row = np.arange(len(dt))

    def measures(p):
        who = p[:, :10] + p[:, 10:20]
        q = who[row, t["helper"]]
        role = p[row, t["helper"]] / q.clip(min=1e-16)
        top = p[:, :20].argmax(1)
        same = late & (top == target)
        return dict(
            named=((truth - p) ** 2).sum(1),
            nll=-(truth * np.log(p.clip(min=1e-16))).sum(1),
            given_role=(role - t["trade"]) ** 2,
            role_nll=-np.log(np.where(t["trade"], role, 1 - role).clip(min=1e-16)),
            trade=(p[:, :10].sum(1) - (late & t["trade"])) ** 2,
            repeat=(p[:, 10:20].sum(1) - (late & ~t["trade"])) ** 2,
            choice=(p[:, :20].max(1) - same) ** 2,
            event=(p[:, -1] - truth[:, -1]) ** 2,
        )

    metrics = {k: measures(v) for k, v in bank.items()}
    for key in ("strength", "all", "half"):
        for ref, base in metrics.items():
            if key == ref or (
                key != "strength"
                and ref not in ("strength", "route", "direct", "average", "assignment", "timing", "prior_role")
            ):
                continue
            for metric, a in base.items():
                if ref not in ("route", "direct", "strength") and metric not in ("given_role", "named"):
                    continue
                if key != "strength" and metric == "given_role":
                    continue
                valid = test & (late if metric in ("given_role", "role_nll") else True)
                b = metrics[key][metric]
                gain = a[valid] - b[valid]
                rows.append(
                    dict(
                        task=metric,
                        split=split,
                        scope="all",
                        model=key,
                        ref=ref,
                        n=valid.sum(),
                        observed=late[valid].sum(),
                        trades=(late & t["trade"])[valid].sum(),
                        score=b[valid].mean(),
                        base=a[valid].mean(),
                        gain=gain.mean(),
                        **stats(t["frame"].iloc[valid], gain),
                    )
                )
                if metric in ("given_role", "named") and (
                    ref in ("route", "strength") or (split == "strict" and key == "strength")
                ):
                    print(
                        "metric",
                        split,
                        metric,
                        key,
                        ref,
                        round(a[valid].mean(), 6),
                        round(b[valid].mean(), 6),
                        round(rows[-1]["series_low"], 6),
                        round(rows[-1]["series_high"], 6),
                        flush=True,
                    )


def alerts(t, o, split, test, bank, rows):
    dt = t["when"]
    late = (dt >= 64) & o["yes"]
    early = (dt < 64) & o["yes"]
    r = t["r"]
    row = np.arange(len(dt))
    first = t["open"]
    for key in ("route", "direct", "average", "strength", "all", "half", "pooled_role", "core", "selected", "flip"):
        p = bank[key]
        actor = p[:, :20].argmax(1) % 10
        trade = p[:, :20].argmax(1) < 10
        picked = t["helper"] == actor
        match = picked & (t["trade"] == trade)
        score = p[:, :20].max(1)
        correct = late & match
        mass = p[:, :10] + p[:, 10:20]
        direction = p[row, t["helper"]] / mass[row, t["helper"]].clip(min=1e-16)
        for kind, select, prob, truth in (
            ("given_role", test & late, direction, t["trade"]),
            ("top", test, score, correct),
        ):
            bins = (
                [0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.01]
                if kind == "given_role"
                else [0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 1.01]
            )
            for lo, hi in pairwise(bins):
                take = select & (prob >= lo) & (prob < hi)
                if take.any():
                    rows.append(
                        dict(
                            task="calibration",
                            scope=kind,
                            split=split,
                            model=key,
                            threshold=lo,
                            n=take.sum(),
                            forecast=prob[take].mean(),
                            rate=truth[take].mean(),
                            hits=truth[take].sum(),
                        )
                    )
            confidence = np.maximum(direction[select], 1 - direction[select]) if kind == "given_role" else prob[select]
            hits = ((direction[select] > 0.5) == t["trade"][select]) if kind == "given_role" else correct[select]
            rows.append(
                dict(
                    task="accuracy",
                    scope=kind,
                    split=split,
                    model=key,
                    n=select.sum(),
                    forecast=confidence.mean(),
                    rate=hits.mean(),
                    hits=hits.sum(),
                )
            )
        if key not in ("route", "direct", "average", "strength", "all", "half"):
            continue
        peaks = np.zeros(r.max() + 1)
        np.maximum.at(peaks, r[test], score[test])
        for cutoff, tag in [
            (0.10, "first"),
            (0.15, "first"),
            (0.20, "first"),
            (np.sort(peaks)[-250], "volume250"),
            (np.sort(peaks)[-100], "volume100"),
        ]:
            ix = np.flatnonzero(test & (score >= cutoff))
            if not ix.size:
                continue
            order = ix[np.lexsort((t["j"][ix], t["i"][ix], -score[ix], t["tick"][ix], r[ix]))]
            ix = order[np.unique(r[order], return_index=True)[1]]
            valid = ix[correct[ix]]
            lead = dt[valid] / 64
            assert (lead >= 1).all()
            rows.append(
                dict(
                    task="alerts",
                    model=key,
                    split=split,
                    scope=tag,
                    threshold=cutoff,
                    n=len(ix),
                    observed=late[ix].sum(),
                    hits=len(valid),
                    trades=trade[valid].sum(),
                    forecast=score[ix].mean(),
                    rate=correct[ix].mean(),
                    lead=np.median(lead) if len(lead) else np.nan,
                    clean=(first[valid] >= 64).sum(),
                    early=early[ix].sum(),
                    early_same=(early & match)[ix].sum(),
                    flipped=(late & picked & ~match)[ix].sum(),
                    wrong=(late & ~picked)[ix].sum(),
                    none=(~o["yes"])[ix].sum(),
                )
            )
            if tag == "volume250" and split == "strict":
                print(
                    "alerts",
                    key,
                    len(valid),
                    rows[-1]["flipped"],
                    rows[-1]["clean"],
                    round(score[ix].mean(), 4),
                    flush=True,
                )
                if key in ("all", "strength"):
                    route = bank["route"][:, :20].argmax(1)
                    fixed = (route % 10 == actor) & ((route < 10) != trade)
                    ranking = ix[np.argsort(-score[ix])]
                    for use in (correct & trade & fixed, correct & ~trade & fixed, late & picked & ~match & fixed):
                        for e in ranking[use[ranking]][:1]:
                            print(
                                "example",
                                key,
                                r[e],
                                t["tick"][e],
                                t["i"][e],
                                t["j"][e],
                                actor[e],
                                trade[e],
                                round(score[e], 5),
                                t["trade"][e],
                                first[e],
                                dt[e],
                                flush=True,
                            )


def commentary(t, o, test, bank, split, rows):
    """Make the first recommendation on the chosen clock, or on a common Route clock."""
    yes = o["yes"] & (t["when"] >= 64)
    target = t["helper"] + 10 * (~t["trade"])
    for mode in ("pair", "named"):
        threshold = 0.2 if mode == "pair" else 0.1

        def convert(p, mode=mode):
            return p[:, :10] + p[:, 10:20] if mode == "pair" else p[:, :20]

        expected = target % 10 if mode == "pair" else target
        reference = convert(bank["route"])
        old = reference.argmax(1)
        baseline = yes & (old == expected)
        for key in ("route", "strength", "half", "prior_role", "average", "all"):
            p = convert(bank[key])
            actor = p.argmax(1)
            correct = yes & (actor == expected)
            for tag, decision in [("matched", reference), ("own", p)]:
                if tag == "own" and mode == "named":
                    continue
                score = decision.max(1)
                q = np.flatnonzero(test & (score >= threshold))
                order = q[np.lexsort((t["j"][q], t["i"][q], -score[q], t["tick"][q], t["r"][q]))]
                ix = order[np.unique(t["r"][order], return_index=True)[1]]
                hit = ix[correct[ix]]
                now = correct[ix].astype(float)
                prev = baseline[ix].astype(float)
                early = o["yes"] & (t["when"] < 64)
                rows.append(
                    dict(
                        task="commentary",
                        scope=tag + "_" + mode,
                        split=split,
                        model=key,
                        ref="route",
                        threshold=threshold,
                        n=len(ix),
                        hits=len(hit),
                        observed=yes[ix].sum(),
                        forecast=p[ix].max(1).mean(),
                        rate=now.mean(),
                        lead=np.median(t["when"][hit]) / 64 if len(hit) else np.nan,
                        clean=(t["open"][hit] >= 64).sum(),
                        early=early[ix].sum(),
                        early_same=(early & (actor == expected))[ix].sum(),
                        none=(~o["yes"][ix]).sum(),
                        changed=(actor[ix] != old[ix]).sum(),
                        lost=((now - prev) < 0).sum(),
                        added=((now - prev) > 0).sum(),
                        gain=(now - prev).mean(),
                        **stats(t["frame"].iloc[ix], now - prev),
                    )
                )


def main():
    if len(sys.argv) > 1:
        cache(*map(int, sys.argv[1:]))
        return
    z = read()
    t = data()
    o = opportunity(t, 0)
    idx = match(z, t, o)
    ground(z)
    f = features(z)
    t["open"] = opening(t, 0)
    rows = []
    for split in t["folds"]:
        test, bank = factors(z, t, o, f, idx, split)
        if split == "strict":
            late = z["yes"][idx]
            target = t["helper"] + 10 * (~t["trade"])
            truth = np.eye(21)[np.where(late, target, 20)]
            metric = ((bank["route"][test] - truth[test]) ** 2).sum(1).mean()
            assert abs(metric - 0.205942) < 0.000001, metric
        evaluation(t, o, split, test, bank, rows)
        alerts(t, o, split, test, bank, rows)
        commentary(t, o, test, bank, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "camelliacue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
