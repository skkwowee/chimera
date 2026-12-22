"""Aragonite. Does a return kill make a CT site safe to leave?

Development only. On Anglesite's CT-wound sample, reconsider at impact
+2 s if still preplant and open. For each of the two public site footprints
take the living CT closest by route at that instant. This position-based
"anchor" can be far away or the same for both sites. Give each site equal
weight. Neither job assignment nor perception is known. Use only friendly
state, public counts/kill feed, earlier anonymous screen and estimated
coarse sound reports. As in Anglesite, source/listener interpolation ends
at the decision, masking same-channel friendly activity. No enemy identity
or exact opponent position enters the models.

Fall means that anchor dies by +4 s from injury. A trade requires an enemy
killer to die to another CT strictly later within 96 ticks of that death,
by round close, even if this extends past +4 s. Untraded includes any
other anchor death. Fit fall risk and conditional trade on training falls,
then integrate using predicted risk. Direct predicts untraded separately.
Scores for all and first per round average both sites. Issued uses only
the site named in the original Orpiment 40% alert, keeping the very first
crossing even if it settles by refresh. No replacement in closed rounds.

Primary test is strict two-second fall Brier, Fresh against Move. Feed
includes public numbers, anchor resources/health, injury role and spacing.
Reply adds friendly gunfire, HP lost and public kill and trade indicators.
Move adds recent travel and turns. Counts adds anonymous gun and step bins
over the preceding half second. Fresh adds alignment, motion and turns
relative to these and the preceding half-second bins. Prior shifts the
audio inputs back half a second. Wrong reallocates them among living CTs.
Swap rotates individual reply features. Step and gun use one channel.
Mirror reverses report bearings.
After inspecting the single channels, Mask adds the anchor's own steps
and nearby CT step bins to Move, Step_mask adds just estimated step
occupancy from both half seconds, Step_wrong reassigns those estimates
and re-applies listener suppression. Clean excludes any such friendly
mask on the current anchor over the second. Silent excludes recent
anchor shots over the last half second. Controls leave actual health and position
in place. Other scores and thresholds are exploratory.

For site and round forecasts use Anglesite's Feed or Fresh baseline and
fit the same models with two training-only untraded-loss indicators. At
inference average all four hypothetical outcomes by the predicted anchor
risks. When both sites have the same anchor, require identical outcomes.
Otherwise use independent losses. Plant refers to either site or no plant
by 20 s from injury. Win means CT win. Keep thresholds fixed and report
the number of true plants and near-term untraded losses among downgrades.
These are retractions of prior calls. Guard downgrades below 30%
site chance only when the predicted untraded probability is below cut.
Matched keeps the same number of calls as Guard, by site score alone.
It is a retrospective ranking check. Appended adds all personal Fresh
inputs directly to the Fresh site model. These controls follow inspection
of the initial development fits.
Near requires the anchor within 750 route units. Warnings use the
first threshold crossing per round, highest score then earlier row in
a tie. Lead is the median seconds to death on correct calls. The first
part of a paired model label is the site model, second the anchor model. No valid counterfactual follows.
Strict excludes both teams, event and map. Teams allows the same map,
Maps excludes only map. Repeated readings overlap. Series intervals fix
predictions. No live advice.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from anglesiteview16 import AGE, baseline, data, features, forecast, load, replies
from apatiteview16 import cosine
from camelliaview16 import first
from epidotecue16 import angle
from gapfresh16 import rotate
from history16 import OUT
from irokocue16 import logistic
from orpimentview16 import folds, signals
from radargrid16 import graph, routes, sites
from rotateroute16 import bootstrap
from scipy.special import expit

PANELS = ("strict", "teams", "maps")
OUTFILE = OUT / "aragoniteview.csv"


def cohort(ds):
    d = ds[0]
    t, y, forms = data(ds, 0)
    base = baseline(forms["full"])
    risk = forecast(d, t, y, base, ("strict",))["strict"][:, :2]
    r = t["r"]
    ix = first(np.repeat(r, 2), np.repeat(t["tick"], 2), risk.ravel(), risk.ravel() >= 0.4)
    t["issued"] = np.full(len(r), -1)
    t["issued"][ix // 2] = ix % 2
    eligible = (t["lead"] > AGE) & (t["end"] > AGE)
    closed = ix[~eligible[ix // 2]]
    print("original, settled, hits", len(ix), len(closed), y["plant"].ravel()[closed].sum())
    q = {k: v[eligible] for k, v in t.items() if isinstance(v, np.ndarray)}
    y = {k: v[eligible] for k, v in y.items()}
    forms = features(ds, q, tuple(a[eligible] for a in base))
    q["impact"] = risk[eligible]
    assert len(q["r"]) == 4319 and (q["issued"] >= 0).sum() == 648
    return q, y, forms


def nearby(d, q, x):
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    m = d.iloc[q["r"]]
    dist = np.zeros((len(m), 2, 5))
    for name, ix in m.groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        for j, g in enumerate(sites(name, tree.data, meta["de_" + name])):
            dist[ix, j] = routes(tree, adj, g, x[ix, :, :3])[0][..., 0]
    q["who"] = np.where(q["alive"][:, None], dist, np.inf).argmin(2)
    q["distance"] = np.take_along_axis(dist, q["who"][:, :, None], axis=2)[:, :, 0]
    assert q["alive"][np.arange(len(m))[:, None], q["who"]].all()
    return dist.min(1)


def labels(q, y, raw, fall):
    dead = raw[(raw[:, 5] == 1) & (raw[:, 3] >= 0)]
    who = np.full_like(fall, -1)
    who[dead[:, 0], dead[:, 3]] = dead[:, 2]
    r = q["r"][:, None]
    anchor = q["who"] + 5
    tick = q["tick"][:, None] + AGE
    when = fall[r, anchor]
    src = who[r, anchor]
    reply = who[r, src.clip(0)]
    revenge = fall[r, src.clip(0)]
    end = tick + q["end"][:, None] - AGE
    loss = (when <= tick + 128) & (when <= end)
    traded = (
        loss
        & (src >= 0)
        & (src < 5)
        & (reply >= 5)
        & (reply != anchor)
        & (revenge > when)
        & (revenge <= when + 96)
        & (revenge <= end)
    )
    q["lag"] = when - tick
    q["revenge"] = revenge - tick
    assert (q["lag"] > 0).all()
    y.update(fall=loss, trade=traded, untraded=loss & ~traded)
    print("anchors", loss.sum(), traded.sum(), (anchor[:, 0] == anchor[:, 1]).sum(), flush=True)


def friendly_steps(b, raw, q):
    """Replay only CT step events to audit the renderer's masking rule."""
    sound = raw[(raw[:, 5] == 3) & (raw[:, 2] >= 5)]
    keys = sound[:, 0] * 10**6 + sound[:, 1]
    read = q["r"] * 10**6 + q["tick"] + AGE
    lo, hi = np.searchsorted(keys, [read - 63, read + 1])
    n = np.repeat(np.arange(len(read)), hi - lo)
    ix = np.arange(len(n)) + (hi - (hi - lo).cumsum())[n]
    lag = read[n] - keys[ix]
    assert (lag >= 0).all() and (lag < 64).all()
    right = np.searchsorted(b["off"], AGE - lag)
    left = right - 1
    assert (b["off"][right] <= AGE).all()
    alpha = (AGE - lag - b["off"][left]) / (b["off"][right] - b["off"][left])
    x = b["x"]
    loc = (
        x[q["ids"][n], left, 5:, :3] * (1 - alpha[:, None, None]) + x[q["ids"][n], right, 5:, :3] * alpha[:, None, None]
    )
    sender = sound[ix, 2] - 5
    delta = loc[np.arange(len(n)), sender, None, :] - loc
    close = np.linalg.norm(delta, axis=2) <= 1100
    others = np.arange(5) != sender[:, None]
    a, k = np.where(close & others)
    mask = np.zeros((len(read), 5, 8), bool)
    own = np.zeros_like(mask)
    mask[n[a], k, lag[a] // 8] = True
    own[n, sender, lag // 8] = True
    return mask, own


def personal(ds, q):
    d, _, b, raw, _ = ds
    live = q["alive"]
    a = np.arange(len(live))[:, None]
    peers = rotate(np.c_[live, live])[:, :5]

    def at(t):
        k = np.searchsorted(b["off"], t)
        assert b["off"][k] == t
        return b["x"][q["ids"], k, 5:].astype(float)

    impact, prev, mid, current = map(at, [0, 96, 112, 128])
    near = nearby(d, q, current)
    fired, picked, traded = replies(raw, q)
    r, t = q["r"], q["tick"] + AGE
    shots = raw[(raw[:, 5] == 2) & (raw[:, 4] == 1) & (raw[:, 2] >= 5)]
    stamp = np.sort((shots[:, 0] * 10 + shots[:, 2]) * 10**7 + shots[:, 1])
    key = (r[:, None] * 10 + np.arange(5, 10)) * 10**7 + t[:, None]
    pos = np.searchsorted(stamp, key + 1)
    shot_age = (key - np.r_[-(10**9), stamp][pos]).clip(0, AGE)
    q["shot_age"] = shot_age
    opp = q["v"][:, None] - 5 == np.arange(5)
    delta = current[:, None, :, :3] - current[:, :, None, :3]
    aid = (~np.eye(5, dtype=bool)) & live[:, None, :]
    prox = np.exp(-np.linalg.norm(delta, axis=3) / 500) * aid
    hp = current[:, :, 5]
    ready = (current[:, :, 8] > 0) & (current[:, :, 9] == 0) & (current[:, :, 14] <= 0)

    def packed(*xs):
        return np.stack(np.broadcast_arrays(*xs), 2)[a, q["who"]].astype(float)

    feed = packed(
        live.sum(1)[:, None],
        q["gain"][:, None],
        q["death"][:, None],
        (ds[-1][r, :5] > t[:, None]).sum(1)[:, None],
        q["counter"][:, None],
        q["trade"][:, None],
        (t - b["start"][q["ids"]])[:, None] / 64,
        opp,
        q["screen"],
        hp / 100,
        hp <= 30,
        current[:, :, 7] / 5000,
        ready,
        current[:, :, 14] > 0,
        current[:, :, 10] > 0,
        np.exp(-near / 800),
        prox.max(2),
        prox.sum(2),
        (prox * ready[:, None]).sum(2),
    )
    quick = (129 - fired) / 128
    reply = np.stack(
        [
            quick,
            picked <= 128,
            traded,
            shot_age <= 8,
            shot_age <= 32,
            1 - shot_age / 128,
            (impact[:, :, 5] - hp) / 100,
            (prev[:, :, 5] - hp) / 100,
            (mid[:, :, 5] - hp) / 100,
        ],
        2,
    )
    help_fire = packed(
        (prox * quick[:, None]).max(2), (prox * (shot_age <= 32)[:, None]).sum(2), (prox * traded[:, None]).sum(2)
    )

    def travel(before, after):
        return np.linalg.norm(after[:, :, :2] - before[:, :, :2], axis=2)

    def align(before, after):
        return cosine(after[:, :, 3] - before[:, :, 3])

    movement = packed(
        travel(mid, current) / 64,
        travel(prev, mid) / 64,
        travel(impact, current) / 480,
        align(mid, current),
        align(prev, mid),
        align(impact, current),
        (prox * cosine(angle(delta) - current[:, :, None, 3])).sum(2),
        (prox * cosine(angle(-delta) - current[:, None, :, 3])).sum(2),
    )

    def cues(age):
        o = at(age)
        on, bearing = signals(b, raw, dict(q, valid=live), age, o[:, :, 3])
        return on.reshape(len(live), 5, 2, 4), bearing.reshape(len(live), 5, 2, 4)

    signal = {age: cues(age) for age in (64, 96, 128)}

    def sections(k):
        new = 96 if k == "prior" else 128
        active, bearing = signal[new]
        late, theta = signal[new - 32]
        if k == "wrong":
            active, bearing, late, theta = [z[a, peers] for z in (active, bearing, late, theta)]
        if k == "mirror":
            bearing = bearing + 180
            theta = theta + 180
        columns = []
        after = current[:, :, 3, None, None]
        before = prev[:, :, 3, None, None]
        motion = angle(current[:, :, :2] - prev[:, :, :2])[:, :, None, None]
        speed = travel(prev, current)[:, :, None, None] / 128
        for channel in [0] if k == "step" else [1] if k == "gun" else [0, 1]:
            values = [active[:, :, :, :1], active]

            def facing(x):
                return np.exp(6 * (cosine(x) - 1))

            if k != "counts":
                values += [
                    active * facing(bearing - after),
                    active * cosine(bearing - motion) * speed,
                    late,
                    late * facing(theta - before),
                    late * facing(theta - after),
                    late * (facing(theta - after) - facing(theta - before)),
                    late * speed * cosine(theta - motion),
                ]
            columns.extend(x[:, :, channel].mean(2) for x in values)
        return packed(*columns)

    def cat(*xs):
        return np.concatenate(xs, 2)

    fight = cat(feed, reply[a, q["who"]], help_fire)
    move = cat(fight, movement)
    swap = cat(feed, reply[a, peers[a, q["who"]]], help_fire, movement, sections("fresh"))
    designs = dict(feed=feed, reply=fight, move=move, swap=swap)
    for k in ("counts", "fresh", "wrong", "prior", "mirror", "step", "gun"):
        designs[k] = cat(move, sections(k))
    blocked, own = friendly_steps(b, raw, q)
    current_step = signal[128][0][:, :, 0]
    last_step = signal[96][0][:, :, 0]
    assert not (np.concatenate([current_step, last_step], 2) & blocked).any()
    q["masked"] = blocked.any(2)

    def volume(x):
        return packed(x[:, :, 0], x[:, :, :4].mean(2), x[:, :, 4:].mean(2))

    designs["mask"] = cat(move, volume(blocked), volume(own))
    steps = np.concatenate([current_step, last_step], 2)
    designs["step_mask"] = cat(designs["mask"], volume(steps))
    designs["step_wrong"] = cat(designs["mask"], volume(steps[a, peers] & ~blocked))
    for x in designs.values():
        same = q["who"][:, 0] == q["who"][:, 1]
        np.testing.assert_array_equal(x[same, 0], x[same, 1])
        assert np.isfinite(x).all()
    q["picked"] = picked
    q["traded"] = traded
    q["audio"] = signal[128][0].any(3)
    return designs


def anchors(x, y, group, cv, direct=False):
    # Two candidate anchors per wound. Same CT can cover both footprints.
    loss = y["fall"].ravel()
    trade = y["trade"].ravel()
    untraded = loss & ~trade
    x = x.reshape(len(loss), -1)
    result = np.full((len(x), 3 if direct else 2), np.nan)
    for a, b in cv:
        tr = np.repeat(a[group], 2)
        te = np.repeat(b[group], 2)
        assert not (tr & te).any()
        u = x[tr]
        z = np.c_[np.ones(len(x)), ((x - u.mean(0)) / u.std(0).clip(0.05)).clip(-5, 5)]
        result[te, 0] = expit(z[te] @ logistic(z[tr], loss[tr], penalty=100))
        keep = tr & loss
        result[te, 1] = expit(z[te] @ logistic(z[keep], trade[keep], penalty=100))
        if direct:
            result[te, 2] = expit(z[te] @ logistic(z[tr], untraded[tr], penalty=100))
    assert np.isfinite(result).all()
    p = result.reshape(-1, 2, result.shape[1])
    death = p[:, :, 0]
    paired = death * p[:, :, 1]
    out = dict(fall=death, trade=paired, untraded=death - paired)
    if direct:
        out["direct"] = p[:, :, 2]
    return out


CASES = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])


def shift(u):
    return np.c_[2 * u.sum(1), 3 * (u[:, 0] != u[:, 1])]


def conditional(form, y, q, group, cv):
    # Untraded loss is observed only in the training fold.
    state, side = form
    delta = side[:, 0] - side[:, 1]
    team = np.c_[state, side.mean(1), abs(delta)]
    loss = y["untraded"].astype(int)
    change = shift(loss)
    sign = 4 * (loss[:, 0] - loss[:, 1])
    land = y["plant"]
    any_plant = land.any(1)
    n = len(any_plant)
    out = np.full((n, 4, 3), np.nan)
    for a, b in cv:
        tr = a[group]
        te = b[group]
        u = team[tr]
        X = np.c_[np.ones(n), ((team - u.mean(0)) / u.std(0).clip(0.05)).clip(-5, 5)]
        train = np.c_[X[tr], change[tr]]
        labels = np.c_[any_plant, q["win"]]
        logits = np.stack([logistic(train, w, penalty=100) for w in labels[tr].T], 1)
        p = expit((X[te] @ logits[:-2])[:, None, :] + (shift(CASES) @ logits[-2:])[None])
        loc = tr & any_plant
        scaled = (delta / np.sqrt(np.mean(delta[loc] ** 2, 0)).clip(0.05)).clip(-5, 5)
        augmented = np.c_[scaled[loc], sign[loc]]
        fit = np.c_[np.ones(2 * loc.sum()), np.vstack([augmented, -augmented])]
        coef = logistic(fit, np.r_[land[loc, 0], ~land[loc, 0]], penalty=100)
        left = expit((scaled[te] @ coef[1:-1])[:, None] + (CASES[:, 0] - CASES[:, 1]) * 4 * coef[-1])
        out[te, :, 0] = p[:, :, 0] * left
        out[te, :, 1] = p[:, :, 0] * (1 - left)
        out[te, :, 2] = p[:, :, 1]
    assert np.isfinite(out).all()
    return out


def mix(q, branches, risk):
    a, b = risk.T
    shared = q["who"][:, 0] == q["who"][:, 1]
    np.testing.assert_allclose(a[shared], b[shared])
    joint = np.where(shared, a, a * b)
    w = np.c_[1 - a - b + joint, a - joint, b - joint, joint]
    assert w.min() >= -1e-10
    np.testing.assert_allclose(w.sum(1), 1.0)
    np.testing.assert_allclose(w @ CASES, risk)
    return (branches * w[:, :, None]).sum(1)


def fit(d, q, y, forms, design):
    group, panel = folds(d, q["r"])
    anchor = {s: {} for s in PANELS}
    site = {s: {} for s in PANELS}
    for k, x in design.items():
        use = PANELS if k in ("feed", "move", "fresh", "wrong") else ("strict",)
        for s in use:
            anchor[s][k] = anchors(x, y, group, panel[s], k == "fresh")
        p = anchor["strict"][k]
        print(
            k,
            "fall and untraded",
            [(a, round(((p[a] - y[a]) ** 2).mean(), 6)) for a in ("fall", "untraded")],
            flush=True,
        )
    for k in ("feed", "fresh"):
        ref = forecast(d, q, y, forms[k], PANELS)
        for s in PANELS:
            site[s][k] = ref[s]
            branch = conditional(forms[k], y, q, group, panel[s])
            for h in ("feed", "move", "fresh", "wrong"):
                site[s][k + "_" + h] = mix(q, branch, anchor[s][h]["untraded"])
    state, side = forms["fresh"]
    augmented = (state, np.concatenate([side, design["fresh"]], 2))
    site["strict"]["appended"] = forecast(d, q, y, augmented, ("strict",))["strict"]
    return anchor, site


def comparisons(rows, d, q, y, anchor, site):
    r = q["r"]
    n = len(r)
    idx = np.arange(n)
    earliest = first(r, q["tick"], np.zeros(n), r >= 0)
    slot = q["who"]
    quiet = q["shot_age"][idx[:, None], slot] > 32
    filters = dict(
        all=np.ones_like(slot, bool),
        first=np.isin(idx, earliest)[:, None] & np.ones_like(slot, bool),
        issued=(q["issued"][:, None] == np.arange(2)),
        reply=np.broadcast_to((q["counter"] | q["trade"])[:, None], slot.shape),
        near=q["distance"] <= 750,
        silent=quiet,
        clean=~q["masked"][idx[:, None], slot],
    )
    for s in PANELS:
        for scope, mask in filters.items():
            if s != "strict" and scope not in ("all", "first"):
                continue
            i, j = np.where(mask)
            ci = bootstrap(d, r[i])
            for target in ("fall", "untraded", "trade"):
                truth = y[target][i, j]
                pred = {k: v[target][i, j] for k, v in anchor[s].items()}
                if target == "untraded":
                    pred["direct"] = anchor[s]["fresh"]["direct"][i, j]
                ref = pred["fresh"]
                err = (truth - ref) ** 2
                for k, x in pred.items():
                    if k == "fresh":
                        continue
                    if scope in ("reply", "near", "silent", "clean") and (
                        target != "fall" or k not in ("move", "wrong", "counts")
                    ):
                        continue
                    e = (truth - x) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            scope=scope,
                            split=s,
                            target=target,
                            model="fresh",
                            ref=k,
                            n=len(i),
                            hits=truth.sum(),
                            brier=err.mean(),
                            base=e.mean(),
                            pred=ref.mean(),
                            rate=truth.mean(),
                            **ci(e - err),
                        )
                    )
            if s == "strict":
                truth = y["fall"][i, j]
                z = anchor[s]["step_mask"]["fall"][i, j]
                err = (z - truth) ** 2
                for k in ("move", "mask", "step_wrong", "fresh"):
                    e = (anchor[s][k]["fall"][i, j] - truth) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            scope=scope,
                            split=s,
                            target="fall",
                            model="step_mask",
                            ref=k,
                            n=len(i),
                            hits=truth.sum(),
                            brier=err.mean(),
                            base=e.mean(),
                            pred=z.mean(),
                            rate=truth.mean(),
                            **ci(e - err),
                        )
                    )
                if scope in ("all", "first", "clean", "silent"):
                    step = q["audio"][i, slot[i, j], 0]
                    for label, u in [("active", step), ("absent", ~step)]:
                        rows.append(
                            dict(
                                kind="step",
                                scope=scope,
                                split=s,
                                target="fall",
                                model=label,
                                n=u.sum(),
                                hits=truth[u].sum(),
                                rate=truth[u].mean(),
                                pred=z[u].mean(),
                            )
                        )
            if scope not in ("all", "first", "issued"):
                continue
            for target in ("plant", "win"):
                if scope == "issued":
                    truth = y[target][i, j]
                    col = j if target == "plant" else 2
                    pred = {k: v[i, col] for k, v in site[s].items()}
                    loss = {k: (p - truth) ** 2 for k, p in pred.items()}
                    m = len(i)
                else:
                    ix = earliest if scope == "first" else idx
                    ci = bootstrap(d, r[ix])
                    loss = {}
                    for k, v in site[s].items():
                        a = v[ix, :2] - y["plant"][ix]
                        loss[k] = (a**2).sum(1) + a.sum(1) ** 2 if target == "plant" else (v[ix, 2] - q["win"][ix]) ** 2
                    m = len(ix)
                for k in ("fresh", "feed"):
                    model = k + "_fresh"
                    err = loss[model]
                    for h in ["feed", "fresh", k + "_wrong", k + "_move", k + "_feed"] + (
                        ["appended"] if s == "strict" else []
                    ):
                        e = loss[h]
                        rows.append(
                            dict(
                                kind="brier",
                                scope=scope,
                                split=s,
                                target=target,
                                model=model,
                                ref=h,
                                n=m,
                                brier=err.mean(),
                                base=e.mean(),
                                **ci(e - err),
                            )
                        )


def warnings(rows, d, q, y, p):
    approach = q["distance"] <= 750
    for k in ("feed", "move", "fresh"):
        risks = p[k]["fall"]
        for scope, allowed in (("all", np.ones_like(risks, bool)), ("near", approach)):
            for cut in (0.20, 0.30, 0.40, 0.50):
                calls = first(
                    np.repeat(q["r"], 2), np.repeat(q["tick"], 2), risks.ravel(), (allowed & (risks >= cut)).ravel()
                )
                if not len(calls):
                    continue
                i, j = divmod(calls, 2)
                valid = y["fall"][i, j]
                lag = q["lag"][i, j][valid] / 64
                slot = q["who"][i, j]
                rows.append(
                    dict(
                        kind="warning",
                        scope=scope,
                        split="strict",
                        model=k,
                        target="fall",
                        n=len(i),
                        rounds=len(np.unique(q["r"])),
                        cut=cut,
                        hits=valid.sum(),
                        miss=(~valid).sum(),
                        pred=risks[i, j].mean(),
                        rate=valid.mean(),
                        lead=np.median(lag) if len(lag) else np.nan,
                        half=(lag >= 0.5).sum(),
                        one=(lag >= 1).sum(),
                        traded=y["trade"][i, j].sum(),
                        silent=(q["shot_age"][i, slot] > 32).sum(),
                        silent_hit=(valid & (q["shot_age"][i, slot] > 32)).sum(),
                    )
                )
                if k == "fresh" and cut == 0.30 and scope == "near":
                    examples(d, q, y, i, j, dict(alarm=valid, miss=~valid), anchor=risks, trade=p[k]["trade"])


def examples(d, q, y, i, j, groups, **risk):
    for tag, mask in groups.items():
        for h in np.flatnonzero(mask)[:3]:
            a, b = i[h], j[h]
            rec = d.iloc[q["r"][a]]
            slot = q["who"][a, b]
            print(
                tag,
                rec.demo,
                "R",
                rec["round"],
                "tick",
                q["tick"][a],
                "site",
                b + 1,
                "wounded",
                q["v"][a] - 4,
                "anchor",
                slot + 1,
                "dist",
                round(q["distance"][a, b]),
                "traded by CT",
                np.flatnonzero(q["traded"][a]) + 1,
                "fired age",
                q["shot_age"][a, slot],
                "picked",
                q["picked"][a, slot],
                "counter",
                q["counter_time"][a],
                "step/gun",
                q["audio"][a, slot],
                "impact",
                round(q["impact"][a, b], 4),
                *[(k, round(float(v[a, b]), 4)) for k, v in risk.items()],
                "loss",
                q["lag"][a, b] / 64 if y["fall"][a, b] else None,
                "trade",
                q["revenge"][a, b] / 64 if y["trade"][a, b] else None,
                "plant",
                q["lead"][a] / 64,
                "actual site",
                q["zone"][a] + 1,
                "CT won",
                int(q["win"][a]),
            )


def policy(rows, d, q, y, a, s):
    i = np.flatnonzero(q["issued"] >= 0)
    j = q["issued"][i]
    assert len(i) == 648
    hit = y["plant"][i, j]
    anchor = y["untraded"][i, j]
    pred = a["fresh"]["untraded"][i, j]
    named = s["fresh"][i, j]
    lead = (q["lead"][i] - AGE) / 64

    def summarize(k, cut, keep, score):
        for scope, v in (("retain", keep), ("downgrade", ~keep)):
            if not v.any():
                continue
            success = v & hit
            rows.append(
                dict(
                    kind="revision",
                    split="strict",
                    scope=scope,
                    model=k,
                    target="plant",
                    cut=cut,
                    n=v.sum(),
                    hits=success.sum(),
                    miss=(v & ~hit).sum(),
                    rate=hit[v].mean(),
                    pred=score[v].mean(),
                    anchor_pred=pred[v].mean(),
                    anchor_rate=anchor[v].mean(),
                    lost=(v & anchor).sum(),
                    both=(success & anchor).sum(),
                    ct_lost=(v & ~q["win"][i].astype(bool)).sum(),
                    lead=np.median(lead[success]) if success.any() else np.nan,
                    five=(success & (lead >= 5)).sum(),
                )
            )

    for k in ("feed", "fresh", "fresh_fresh", "feed_fresh"):
        risk = s[k][i, j]
        summarize(k, 0.30, risk >= 0.30, risk)
    for cut in (0.10, 0.15, 0.20, 0.25, 0.30):
        keep = (named >= 0.30) | (pred >= cut)
        summarize("guard", cut, keep, named)
        chosen = np.zeros_like(keep)
        chosen[np.argsort(-named, kind="stable")[: keep.sum()]] = True
        assert chosen.sum() == keep.sum()
        summarize("matched", cut, chosen, named)
    for l, h in zip([0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50], [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.01], strict=True):
        v = (pred >= l) & (pred < h)
        if v.any():
            rows.append(
                dict(
                    kind="calibration",
                    scope="issued",
                    split="strict",
                    model="fresh",
                    target="untraded",
                    n=v.sum(),
                    cut=l,
                    hits=anchor[v].sum(),
                    rate=anchor[v].mean(),
                    pred=pred[v].mean(),
                )
            )
    danger = (named < 0.30) & (pred >= 0.15)
    groups = dict(
        salvage=danger & hit,
        false_guard=danger & ~hit,
        missed_loss=(named < 0.30) & (pred < 0.15) & anchor,
        early_trade=q["trade"][i] & anchor,
        any_reply=q["counter"][i] & (named < 0.30) & anchor,
    )
    examples(d, q, y, i, j, groups, anchor=a["fresh"]["untraded"], fresh=s["fresh"], effect=s["fresh_fresh"])


def main():
    ds = load()
    d = ds[0]
    q, y, forms = cohort(ds)
    design = personal(ds, q)
    labels(q, y, *ds[-2:])
    anchor, site = fit(d, q, y, forms, design)
    rows = []
    comparisons(rows, d, q, y, anchor, site)
    warnings(rows, d, q, y, anchor["strict"])
    policy(rows, d, q, y, anchor["strict"], site["strict"])
    tab = pd.DataFrame(rows)
    tab.to_csv(OUTFILE, index=False, float_format="%.9f")
    print(
        tab.query("scope=='all' and target=='fall' and split=='strict' and kind=='brier'")[
            ["n", "ref", "brier", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )
    print(
        tab.query("kind=='revision' and scope=='downgrade'")[
            ["model", "cut", "n", "hits", "miss", "lost", "both"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
