"""Smithsonite. Can the nearest defender's reports help anticipate joint fire?

Development only. Deduplicate Phosgenite's active, preplant readings
two seconds after a CT gun wound. Each live CT with no gun shot in
the previous 32 ticks and a living teammate within 750 3D units is
an opportunity. Select the nearest living CT then, lowest slot on
ties. Mutual nearest quiet pairs can enter in both directions. Keep
all candidates, including short rounds and intervening plants.

Primary strict binary Brier for both firing a gun in the next two
seconds, Full versus Own. Fit logistic models per opportunity. Both
shots could be unrelated. Also assess common contact, each player
dealing or receiving gun HP against the same opponent by two seconds.
Opposing identities in this check are strictly labels. First means
all eligible quiet players on the first eligible reading per round.

The friendly model receives shared CT state, public survivor counts,
and anonymous screen and sound proxies. Phosgenite supplies the
walled, smoke, scope and reported flash screen estimates and nearest
site access. Use Orpiment's anonymous half-second reports, four 125 ms
bins per channel at 30 degree resolution, with estimated limits
1,100 units for steps and 2,000 for guns. Any nearby teammate activity
in that bin and channel suppresses the estimate. No actual opponent
pose, identity or damage dealt enters features. The demo cannot show
hearing, communication, coordination, intent or causal effects.

State includes both players' gear, health, readiness, sampled
screens, recent fire, step masking, facing, motion and proximity.
Own adds the quiet CT's current reports. Count adds the nearest
teammate's occupancy. Full adds the teammate's sector, motion and
whether the quiet CT could face points along that anonymous bearing.
Use fixed ranges for the probes. Switch
moves report bundles among that CT's live teammates without moving
the focal player's own reports. Prior shifts the teammate reports
back half a second, Mirror reverses only their bearings. Still and
No_screen remove the pair's motion and estimated screens. Step and
Gun add only that teammate channel. Other tests and cuts exploratory.

Sequence first predicts neighbor fire, then own fire given either
outcome, integrating before scoring. Independent multiplies the two
marginal predictions. Safe means both fired and the quiet CT survived
to two seconds or the earlier round end. Compare direct, chain and
direct joint fire followed by conditional survival. For CT win average
the pair forecasts per reading and compare direct with conditioning
on all four firing states. No actual held future in any estimate.
Delay means the quiet defender's first shot strictly follows
the nearest player's first shot within one second, both by two seconds.
Classify Delay conditionally on both firing then multiply by the chain
probability. No leading fire time is supplied in held readings. Role
uses Full's probability of neighbor fire, Own for response given that
fire, and Own's follow-up and survival factors. These order and role
tests follow inspection of primary results. Role controls tagged
role_X substitute X's neighbor estimate, keeping Own's conditional
response predictions fixed. Solo conditions both stages on Own.
Other controls retrain separately. All outcomes stop at round end.
Strict omits both teams, event and map. Teams allows map. Maps omits map alone.
Series intervals fix forecasts and resample whole series. Unique
deduplicates unordered pairs per clock, keeping the lower slot on
mutual ties. Clear excludes personal reports, estimated screens and
recent HP loss. Both_clear also excludes a neighbor screen or shot.
In paired contrasts, compare two groups of quiet players per clock
by whether their selected partners received reports, then weight
clocks equally. Calls keep the first threshold crossing per round,
highest estimate then lowest slot on ties. On hits, lead and
complete give median seconds to the earlier and later first shots.
Shared counts confirmed common contacts among hits. Overlapping
readings are correlated. Offline replay review only.
"""

import time

import numpy as np
import pandas as pd
from aragonitebank16 import window
from gapfresh16 import rotate
from phosgeniteview16 import (
    AGE,
    OUT,
    PANELS,
    bootstrap,
    clocks,
    cosine,
    expit,
    first,
    folds,
    friendly_steps,
    load,
    logistic,
    pose,
    signals,
    wrap,
)

FILE = OUT / "smithsoniteview.csv"


def norm(x):
    return np.linalg.norm(x, axis=-1)


def way(yaw):
    t = np.deg2rad(yaw)
    return np.stack([np.cos(t), np.sin(t)], -1)


def dot(x, y):
    return (x * y).sum(-1)


def unit(v):
    return v / norm(v)[..., None].clip(0.01)


def select(b, q):
    x = pose(b, q, AGE)
    u = q["u"]
    i = q["slot"]
    dist = norm(x[u, i, None, :3] - x[u, :, :3])
    dist[~q["valid"][u] | (np.arange(5) == i[:, None])] = np.inf
    j = dist.argmin(1)
    sel = dist.min(1) <= 750
    u, i, j = u[sel], i[sel], j[sel]
    other = q["valid"][u] & (np.arange(5) != i[:, None])
    wrong = rotate(np.c_[other, other])[np.arange(len(j)), j]
    assert (j != i).all() and (wrong != i).all() and q["valid"][u, wrong].all()
    np.testing.assert_array_equal(wrong == j, other.sum(1) == 1)
    return dict(u=u, i=i, j=j, r=q["r"][u], tick=q["tick"][u] + AGE, wrong=wrong, dist=dist[sel].min(1))


def design(ds, q, t):
    _, _, b, raw, _ = ds
    u, i, j = t["u"], t["i"], t["j"]
    prev, mid, x = [pose(b, q, a) for a in (96, 112, 128)]
    now_x = x[:, :, :2]
    travel = now_x - prev[:, :, :2]
    fwd = way(x[:, :, 3])
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    diff = prev[:, :, 5] - x[:, :, 5]
    live = q["valid"]
    last = q["last"]
    kit = q["kit"]
    mask, own = friendly_steps(b, raw, q)
    before, past = signals(b, raw, q, 96, prev[:, :, 3])
    pulse, theta = signals(b, raw, q, 128, x[:, :, 3])
    assert not (pulse[:, :, :4] & mask[:, :, :4]).any()
    power = x[:, :, 7] / 5000
    quantity = live.sum(1)
    score = q["n_t"]
    common = np.c_[
        quantity,
        score,
        quantity - score,
        (quantity - score) / (quantity + score),
        score == 1,
        quantity == 2,
        (live * power).sum(1),
        (live * x[:, :, 5]).sum(1) / 100,
        (q["near"] * live).sum(1),
        (ready & live).sum(1),
        q["sec"],
        np.exp((q["sec"] - 115) / 20),
    ][u]
    body = np.stack(
        [
            x[:, :, 5] / 100,
            x[:, :, 6] / 100,
            power,
            ready,
            x[:, :, 14] > 0,
            x[:, :, 10] > 0,
            x[:, :, 9] > 0,
            kit[:, :, 12] == 4,
            kit[:, :, 12] == 5,
            kit[:, :, 12] == 2,
            q["near"],
            diff > 0,
            last <= 64,
            q["counter"],
            mask[:, :, :4].sum(2),
            own[:, :, :4].sum(2),
        ],
        -1,
    )
    dr = now_x[u, j] - now_x[u, i]
    gap = unit(dr)
    facing = np.c_[dot(fwd[u, i], fwd[u, j]), dot(fwd[u, i], gap), dot(fwd[u, j], -gap)]
    core = np.c_[
        common, body[u, i], body[u, j], last[u, j] <= 32, last[u, j] <= 8, t["dist"], x[u, j, 2] - x[u, i, 2], facing
    ]
    seen = np.c_[q["screen"][u, i], q["screen"][u, j]]
    vel = np.stack(
        [
            norm(travel) / 120,
            norm(now_x - mid[:, :, :2]) / 60,
            abs(wrap(x[:, :, 3] - mid[:, :, 3])),
            abs(wrap(x[:, :, 3] - prev[:, :, 3])),
        ],
        -1,
    )
    move = np.c_[vel[u, i], vel[u, j], dot(travel[u, i], gap) / 120, dot(travel[u, j], gap) / 120]
    base = np.c_[core, seen, move]

    def channels(a):
        return a.reshape(len(a), 2, 4)

    def occupancy(on):
        h = channels(on)
        return np.c_[h[:, :, :2].sum(2), h[:, :, 2:].sum(2)]

    def personal(w, on, yaw, speed=True):
        face = cosine(yaw - x[u, w, 3, None])
        align = np.exp(4 * (face - 1))
        signed = np.sin(np.deg2rad(yaw - x[u, w, 3, None]))
        values = [face, align, signed]
        if speed:
            values.extend([face - cosine(yaw - prev[u, w, 3, None]), dot(way(yaw), travel[u, w, None]) / 120])
        return np.column_stack([channels(on * v).sum(2) for v in values])

    def other(on, yaw, speed=True):
        # Anonymous occupancy for both players in the same channel and bin.
        agree = channels(on * pulse[u, i] * cosine(yaw - theta[u, i])).sum(2)
        same = channels(on * pulse[u, i]).sum(2)
        values = [occupancy(on), personal(j, on, yaw, speed), same, agree]
        # Integrate across three fixed points on each teammate sector.
        ranges = np.array([[150.0, 500.0, 900.0], [300.0, 900.0, 1600.0]])
        delta = dr[:, None, None, None, :] + way(channels(yaw))[:, :, :, None, :] * ranges[None, :, None, :, None]
        d = unit(delta)
        align = np.exp(5 * (dot(d, fwd[u, i, None, None, None]) - 1))
        for a in [align, np.exp(-norm(delta) / 500) * align]:
            values.append((channels(on) * a.mean(3)).sum(2))
        if speed:
            toward = dot(d, travel[u, i, None, None, None]) / 120
            values.append((channels(on) * toward.mean(3)).sum(2))
        return np.column_stack(values)

    own_pulse = np.c_[occupancy(pulse[u, i]), personal(i, pulse[u, i], theta[u, i])]
    static = np.c_[occupancy(pulse[u, i]), personal(i, pulse[u, i], theta[u, i], False)]
    cue = pulse[u, j]
    yaw = theta[u, j]
    k = t["wrong"]
    wrong = pulse[u, k]
    arc = theta[u, k] + (x[u, j, 3] - x[u, k, 3])[:, None]
    alt = np.c_[base, own_pulse]
    focus = other(cue, yaw)
    self_clear = ~q["screen"][u, i].any(1) & (diff[u, i] <= 0)
    t.update(
        focal=pulse[u, i].any(1),
        nearby=cue.any(1),
        step=cue[:, :4].any(1),
        gun=cue[:, 4:].any(1),
        sight=q["screen"][u, j].any(1),
        clear=self_clear,
        active=last[u, j] < 32,
        own_step=pulse[u, i, :4].any(1),
        friendly=mask[u, i, :4].any(1) | own[u, i, :4].any(1),
        alignment=dot(fwd[u, i], fwd[u, j]),
        moving=norm(travel[u, i]) > 40,
        angle=wrap(x[u, i, 3] - prev[u, i, 3]),
    )
    return dict(
        state=base,
        own=alt,
        count=np.c_[alt, occupancy(cue)],
        full=np.c_[alt, focus],
        step=np.c_[alt, other(cue & (np.arange(8) < 4), yaw)],
        gun=np.c_[alt, other(cue & (np.arange(8) >= 4), yaw)],
        prior=np.c_[alt, other(before[u, j], past[u, j])],
        switch=np.c_[alt, other(wrong, arc)],
        mirror=np.c_[alt, other(cue, yaw + 180)],
        still=np.c_[core, seen, static, other(cue, yaw, False)],
        no_screen=np.c_[core, move, own_pulse, focus],
    )


def labels(ds, q, t):
    d, _, b, raw, fall = ds
    u, i, j = t["u"], t["i"], t["j"]
    r, tick = t["r"], t["tick"]
    row = np.arange(len(r))
    end = b["remaining"][q["ids"][u]] - AGE
    a, e = window(raw, r, tick, 128)
    _, when, src, dst, gun, kind, hp = e.T
    lag = when - tick[a]
    assert ((lag > 0) & (lag <= end[a])).all()
    fire = np.full((len(r), 5), 999)
    hit = np.zeros((len(r), 5, 5), bool)
    hurt = hit.copy()
    shots = (src >= 5) & (gun == 1) & (kind == 2)
    np.minimum.at(fire, (a[shots], src[shots] - 5), lag[shots])
    harm = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1) & (kind == 0) & (hp > 0)
    m = harm & (src >= 5)
    hit[a[m], src[m] - 5, dst[m]] = True
    m = harm & (dst >= 5)
    hurt[a[m], dst[m] - 5, src[m]] = True
    a, b_ = fire[row, i], fire[row, j]
    personal = a <= 128
    peer = b_ <= 128
    loss = fall[r, i + 5] - tick
    partner_loss = fall[r, j + 5] - tick
    assert (loss > 0).all() and (partner_loss > 0).all()
    assert ((a <= loss) & (a <= end) | ~personal).all() and ((b_ <= partner_loss) & (b_ <= end) | ~peer).all()
    duel = hit | hurt
    common = (duel[row, i] & duel[row, j]).any(1)
    both = personal & peer
    gone = (loss <= 128) & (loss <= end)
    t.update(mine=a, theirs=b_, loss=loss, partner_loss=partner_loss)
    delay = both & (a > b_) & (a - b_ <= 64)
    return dict(
        delay=delay,
        both=both,
        personal=personal,
        peer=peer,
        common=common,
        connected=common & both,
        safe=both & ~gone,
        loss=gone,
        win=~d.win.to_numpy()[r].astype(bool),
    )


def forecast(d, t, x, y):
    start = time.monotonic()
    group, panels = folds(d, t["r"])
    n = len(group)
    labels = 2 * y["peer"].astype(int) + y["personal"]
    encoding = 4 * np.eye(4)[:, 1:]
    result = {}
    for s in PANELS:
        folds_s = panels[s]
        fits = {}
        for k, data in x.items():
            if k not in ("own", "full", "count", "switch", "prior") and s != "strict":
                continue
            p = {}
            for a, b in folds_s:
                tr = a[group]
                te = b[group]
                assert not (tr & te).any()
                mu = data[tr].mean(0)
                sd = data[tr].std(0).clip(0.05)
                obs = np.c_[np.ones(n), ((data - mu) / sd).clip(-5, 5)]
                v = obs[tr]
                w = obs[te]

                def save(name, value, p=p, te=te):
                    p.setdefault(name, np.full(n, np.nan))[te] = value

                def direct(name, penalty=135, train=tr, v=v, w=w):
                    return expit(w @ logistic(v, y[name][train], penalty=penalty))

                both = direct("both")
                save("both", both)
                if k in ("own", "full", "switch", "count", "state", "step", "gun"):
                    focal = direct("personal")
                    save("personal", focal)
                if k in ("prior", "switch", "step", "gun", "count", "still", "no_screen", "mirror"):
                    save("peer", direct("peer"))
                if k not in ("own", "full"):
                    continue
                save("safe", direct("safe"))
                save("common", direct("common"))
                save("delay", direct("delay"))
                save("win", direct("win", 450))
                peer = direct("peer")
                save("peer", peer)
                save("independent", peer * focal)
                wgt = logistic(np.c_[v, 4 * y["peer"][tr]], y["personal"][tr], penalty=135)
                quiet = expit(w @ wgt[:-1])
                response = expit(w @ wgt[:-1] + 4 * wgt[-1])
                prob = np.c_[(1 - peer) * (1 - quiet), (1 - peer) * quiet, peer * (1 - response), peer * response]
                np.testing.assert_allclose(prob.sum(1), 1, atol=1e-9)
                save("sequence", prob[:, 3])
                save("branch_fire", prob[:, 3] + prob[:, 1])
                alive = ~y["loss"][tr]
                active = y["both"][tr]
                survive = expit(w @ logistic(v[active], alive[active], penalty=135))
                later = expit(w @ logistic(v[active], y["delay"][tr][active], penalty=135))
                save("both_safe", both * survive)
                save("sequence_delay", prob[:, 3] * later)
                save("sequence_safe", prob[:, 3] * survive)
                for name, ridge in [("win", 450), ("common", 135)]:
                    beta = logistic(np.c_[v, encoding[labels[tr]]], y[name][tr], penalty=ridge)
                    staged = expit((w @ beta[:-3])[:, None] + encoding @ beta[-3:])
                    save("branch_" + name, (prob * staged).sum(1))
            assert all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in p.values())
            print(
                s,
                k,
                round(time.monotonic() - start, 2),
                {tag: round(np.mean((p[tag] - y[tag]) ** 2), 7) for tag in p if tag in y},
                flush=True,
            )
            fits[k] = p
        swap = fits["full"]["peer"] / fits["own"]["peer"]
        fits["role"] = {k: fits["own"][k] * swap for k in ("sequence", "sequence_safe", "sequence_delay")}
        assert all(v.max() <= 1 for v in fits["role"].values())
        result[s] = fits
    return result


def masks(t):
    r = t["r"]
    early = first(r, t["tick"], np.zeros(len(r)), np.ones(len(r), bool))
    pair = np.minimum(t["i"], t["j"]) * 5 + np.maximum(t["i"], t["j"])
    _, unique_ix = np.unique(t["u"] * 25 + pair, return_index=True)
    unique = np.zeros(len(r), bool)
    unique[unique_ix] = True
    silent = t["clear"] & ~t["focal"]
    return dict(
        all=r >= 0,
        first=np.isin(t["u"], t["u"][early]),
        unique=unique,
        clear=silent,
        both_clear=silent & ~t["sight"] & ~t["active"],
        neighbor=t["nearby"],
        close=t["dist"] <= 350,
        far=t["dist"] > 350,
        active=t["active"],
        moving=t["moving"],
        aligned=t["alignment"] >= 0.5,
        other=t["wrong"] != t["j"],
    )


def compare(rows, scope, s, target, models, actual, idx, refs, ci, kind="brier"):
    cost = {k: (v[idx] - actual[idx]) ** 2 for k, v in models.items()}
    for name, ref in refs:
        if name not in cost or ref not in cost:
            continue
        rows.append(
            dict(
                kind=kind,
                split=s,
                scope=scope,
                target=target,
                model=name,
                ref=ref,
                n=idx.sum(),
                hits=actual[idx].sum(),
                pred=models[name][idx].mean(),
                observed=actual[idx].mean(),
                score=cost[name].mean(),
                base=cost[ref].mean(),
                **ci(cost[ref] - cost[name]),
            )
        )


def outputs(d, t, y, fits, rows):
    u = t["u"]
    r = t["r"]
    clocks, ix, ident = np.unique(u, return_index=True, return_inverse=True)
    count = np.bincount(ident)
    for name, sel in masks(t).items():
        ci = bootstrap(d, r[sel])
        main = name in ("all", "first")
        for s, f in fits.items():
            if not main and s != "strict":
                continue
            pair = {k: v["both"] for k, v in f.items() if "both" in v}
            pair.update(
                sequence=f["full"]["sequence"],
                solo=f["own"]["sequence"],
                independent=f["full"]["independent"],
                role=f["role"]["sequence"],
            )
            refs = [("full", k) for k in f if k != "full"] if main else [("full", "own"), ("full", "switch")]
            refs += [
                ("role", "solo"),
                ("role", "full"),
                ("role", "sequence"),
                ("sequence", "full"),
                ("sequence", "solo"),
                ("sequence", "independent"),
                ("sequence", "own"),
            ]
            if main:
                for control in ("count", "switch", "prior", "step", "gun", "still", "no_screen", "mirror"):
                    if control in f:
                        label = "role_" + control
                        pair[label] = pair["solo"] * f[control]["peer"] / f["own"]["peer"]
                        refs.append(("role", label))
            compare(rows, name, s, "both", pair, y["both"], sel, refs, ci)
            focus = {k: v["personal"] for k, v in f.items() if "personal" in v}
            focus.update(sequence=f["full"]["branch_fire"])
            compare(
                rows,
                name,
                s,
                "personal",
                focus,
                y["personal"],
                sel,
                [("full", "own"), ("sequence", "own"), ("full", "gun")],
                ci,
            )
            if not main:
                continue
            for key, extras in [
                ("peer", []),
                ("safe", ["sequence_safe", "both_safe"]),
                ("common", ["branch_common"]),
                ("delay", ["sequence_delay"]),
            ]:
                p = {k: v[key] for k, v in f.items() if key in v}
                p.update({k: f["full"][k] for k in extras})
                refs = [(k, "full") for k in extras] + [("full", "own")]
                if key in ("safe", "delay"):
                    p["role"] = f["role"]["sequence_" + key]
                    refs += [("role", "full"), ("role", "sequence_" + key)]
                if key == "peer":
                    refs = [("full", k) for k in p if k != "full"]
                compare(rows, name, s, key, p, y[key], sel, refs, ci)
            win = np.isin(clocks, u[sel])
            prices = dict(
                own=f["own"]["win"],
                full=f["full"]["win"],
                sequence=f["full"]["branch_win"],
                solo=f["own"]["branch_win"],
            )
            grouped = {k: np.bincount(ident, v) / count for k, v in prices.items()}
            compare(
                rows,
                name,
                s,
                "ct_win",
                grouped,
                y["win"][ix],
                win,
                [("full", "own"), ("sequence", "full"), ("sequence", "solo"), ("sequence", "own"), ("solo", "own")],
                bootstrap(d, r[ix][win]),
            )


def observations(d, t, y, p, rows):
    # Within each scope retain mutually exclusive neighbor report groups.
    # Contrast labels and residuals with quiet CT's own-report model.
    base = p["own"]
    for name, ok in masks(t).items():
        if name not in ("all", "clear", "both_clear", "active", "close"):
            continue
        for group, h in [("none", ~t["nearby"]), ("step", t["step"]), ("gun_only", ~t["step"] & t["gun"])]:
            sel = ok & h
            for target in ("both", "peer", "personal", "common", "delay"):
                rows.append(
                    dict(
                        kind="description",
                        scope=name,
                        split="strict",
                        target=target,
                        model=group,
                        n=sel.sum(),
                        observed=y[target][sel].mean(),
                        pred=base[target][sel].mean(),
                        hits=y[target][sel].sum(),
                    )
                )
    # Signed changes within readings containing at least two different
    # quiet players with different partner reports, controlling the clock.
    u = t["u"]
    clocks, ix, ident = np.unique(u, return_index=True, return_inverse=True)
    for name, sel in [("all", u >= 0), ("clear", ~t["focal"] & t["clear"])]:
        left = sel & t["nearby"]
        right = sel & ~t["nearby"]
        n, m = [np.bincount(ident[a], minlength=len(clocks)) for a in (left, right)]
        use = (n > 0) & (m > 0)
        if not use.any():
            continue
        ci = bootstrap(d, t["r"][ix[use]])
        for target in ("peer", "personal", "both"):
            for k, value in [("empirical", y[target]), ("minus_own", y[target] - base[target])]:
                high, low = [
                    np.bincount(ident[a], value[a], minlength=len(clocks))[use] / c[use]
                    for a, c in [(left, n), (right, m)]
                ]
                rows.append(
                    dict(
                        kind="paired",
                        split="strict",
                        scope=name,
                        target=target,
                        model=k,
                        n=use.sum(),
                        score=high.mean(),
                        base=low.mean(),
                        **ci(high - low),
                    )
                )


def calls(d, t, y, p, rows):
    r, tick = t["r"], t["tick"]
    first_shot = np.minimum(t["mine"], t["theirs"]) / 64
    last_shot = np.maximum(t["mine"], t["theirs"]) / 64
    for key, name, pred in [
        ("both", "sequence", p["full"]["sequence"]),
        ("both", "full", p["full"]["both"]),
        ("both", "role", p["role"]["sequence"]),
        ("safe", "sequence", p["full"]["sequence_safe"]),
        ("delay", "sequence", p["full"]["sequence_delay"]),
    ]:
        cuts = (0.05, 0.1, 0.15, 0.2) if key == "delay" else (0.10, 0.20, 0.30, 0.40)
        for cutoff in cuts:
            idx = first(r, tick, pred, pred >= cutoff)
            if len(idx) == 0:
                continue
            hits = idx[y[key][idx]]
            lead = first_shot[hits]
            rows.append(
                dict(
                    kind="call",
                    scope="all",
                    split="strict",
                    target=key,
                    model=name,
                    n=len(idx),
                    hits=len(hits),
                    miss=len(idx) - len(hits),
                    cut=cutoff,
                    rounds=len(np.unique(r)),
                    pred=pred[idx].mean(),
                    observed=len(hits) / len(idx),
                    lead=np.median(lead) if len(hits) else np.nan,
                    complete=np.median(last_shot[hits]) if len(hits) else np.nan,
                    half=(lead >= 0.5).sum(),
                    one=(lead >= 1).sum(),
                    shared=y["common"][hits].sum(),
                    safe=y["safe"][hits].sum(),
                    delay=y["delay"][hits].sum(),
                    ct_won=y["win"][hits].sum(),
                )
            )
            if key == "both" and name == "sequence" and cutoff == 0.20:
                for m in (y["both"] & y["common"], y["both"] & ~y["common"], ~y["both"]):
                    examples = idx[m[idx] & t["nearby"][idx]]
                    for a in examples[np.argsort(-first_shot[examples])][:3]:
                        row = d.iloc[r[a]]
                        print(
                            "example",
                            row.pair,
                            row["map"],
                            row["round"],
                            tick[a],
                            "slots",
                            t["i"][a] + 1,
                            t["j"][a] + 1,
                            "p",
                            round(pred[a], 3),
                            "fire",
                            t["mine"][a] / 64 if y["personal"][a] else None,
                            t["theirs"][a] / 64 if y["peer"][a] else None,
                            "common",
                            y["common"][a],
                            "safe",
                            y["safe"][a],
                            "ct",
                            y["win"][a],
                            "step",
                            t["step"][a],
                            "gun",
                            t["gun"][a],
                            "focal",
                            t["focal"][a],
                            "dist",
                            round(t["dist"][a]),
                            flush=True,
                        )
        for lo, hi in zip([0, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5], [0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01], strict=True):
            idx = (pred >= lo) & (pred < hi)
            if not idx.any():
                continue
            rows.append(
                dict(
                    kind="calibration",
                    split="strict",
                    scope="all",
                    target=key,
                    model=name,
                    n=idx.sum(),
                    hits=y[key][idx].sum(),
                    pred=pred[idx].mean(),
                    observed=y[key][idx].mean(),
                    cut=lo,
                )
            )


def main():
    ds = load()
    d = ds[0]
    q = clocks(ds)
    t = select(ds[2], q)
    x = design(ds, q, t)
    y = labels(ds, q, t)
    assert all(np.isfinite(v).all() for v in x.values())
    print(
        "eligible opportunities, clocks, rounds",
        len(t["u"]),
        len(np.unique(t["u"])),
        len(np.unique(t["r"])),
        flush=True,
    )
    p = forecast(d, t, x, y)
    rows = []
    outputs(d, t, y, p, rows)
    observations(d, t, y, p["strict"], rows)
    calls(d, t, y, p["strict"], rows)
    df = pd.DataFrame(rows)
    df.to_csv(FILE, index=False, float_format="%.9f")
    print(
        df.query("split=='strict' and scope=='all' and kind=='brier' and ref in ['own','full','solo']")[
            ["target", "model", "ref", "n", "score", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
