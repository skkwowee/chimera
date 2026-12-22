"""Scorodite. Do quiet helpers settle on the side of a reported shot?

Garnet's development wounds, both sides. Positive opposing gun HP after
a second without such injury to that player, preplant, victim, shooter and
at least one ally alive. At +16 and +32 require the round still running
and no deaths since injury. No selection on later continuation. Primary
+32. Refit at each age. Use shared friendly history and roster counts,
estimated anonymous sights (smoke, flash and FOV), and coarse estimated
audible sectors. No unseen opponent poses, IDs or damage credit as inputs.

Gun and step reports are the most recent occupied 125ms bins in the half
second ending at the wound. Use reported player_sound and weapon_fire,
interpolated source and listener positions, 1100 and 2000 unit limits,
suppress bins containing another friendly within that channel's limit.
Exclude self. Average remaining unit vectors then quantize to 30 degrees
relative to the listener at the wound. Zero if absent. Keep this bearing
frozen on the map while the listener moves. Base includes both players'
poses and movement, estimated screens, friendly gear, fire, HP and recent
channel activity through the read, baseline cue alignment and current
angular and translational speed. Aim adds current alignment to the frozen
sectors. Settle adds their interaction with braking, movement and angular
stability in the last eighth second. Mirror reverses the turn. Wrong takes
a teammate's turn if available. Prior substitutes a turn over the equal
duration ending at the wound. Controls retain the observed speed terms.
Gun and step each add one alignment channel. Recent substitutes reports
from the half second ending at the read. The data cannot identify actual
hearing, communication, intent or a causal effect of taking the angle.

Every other living ally is a candidate. Reply means first unique helper
gun damage to the original shooter in ticks 1..128 from the read. Save
adds original victim alive at deadline, Before means ahead of their death,
After strictly later. Trade requires the helper to kill the shooter by gun
after shooter kills victim, and stay alive through deadline. Fire is that
helper's next gun discharge by deadline. Survival is the victim's, Win the
wounded side. Short rounds are terminal. Quiet is helper with no gun shot
or HP loss in previous 32 ticks and no potential screen at sampled reads
0, 16, 32 through decision. Quiet_here additionally requires a report.
Primary held per-helper binary Brier for Reply on quiet candidates, Aim
versus Base. Other tests exploratory. Scores give each opportunity equal
weight including repeated team outcomes. Role fixes the total probability
of any reply to Base and redistributes it in proportion to Aim scores.
Fire_chain factors reply through a future discharge with conversion fitted
only on training firing rows. No future discharge used as a predictor.
Fire_only updates just the discharge probability with Aim. Main fits
are clipped ridge (25), with named mass capped at one for each label.
Logistic refits at +32 use the strict folds and identical features and
penalty. Log_chain multiplies logistic discharge and reply given discharge.
Close reduces the absolute gun or step angle by >=25 degrees and ends
within 25. Away increases it by >=25. Held starts within 25 with at
most ten degrees yaw change. Settled adds under five degrees yaw change
and under 12.8 units of horizontal displacement in the final 8 ticks.
Conflict has step and gun bearings separated by >=60 degrees.

Wound rows count each injury once across all helpers. Fit direct and
conditional ridge prices from a common maximum over the Aim features of
all candidates. Prices add shared shifts for first reply and original
victim alive, first reply and dead, or no reply. Mix predictions using
the named helper probabilities, with save clipped at that helper's reply.
Prices are soft fits even on survival. Oracle uses actual future branches
as a hindsight diagnostic. These forecasts see shared team information.

Series intervals resample held predictions with fits fixed. Strict omits
both teams, event and map. Teams allows map. Maps holds out map alone.
Calls are first threshold crossing per round, highest score then slot in
ties. Lead is median seconds to reply on hits, early counts hits with a
full second to both helper shot and hit. Hits by the helper do not show
that a different action would have changed the outcome.
"""

import numpy as np
import pandas as pd
from apatiteview16 import cosine, wrap
from camelliaview16 import first
from cedarview16 import events
from dahliaview16 import forecast, norm
from exactbridge16 import partners
from foxgloveview16 import matrix
from history16 import OUT, development
from irokocue16 import logistic
from peonycue16 import slot
from refugegrid16 import read
from rotateroute16 import bootstrap
from scipy.special import expit
from varisciteview16 import ridge


def load():
    d = development()[0]
    b = read()
    raw, fall, _, _ = events(d, b)
    with np.load(OUT / "garnetbank-local.npz") as f:
        z = {k: f[k] for k in ("r", "tick", "v", "side", "win", "lag", "code", "age", "live", "peer", "team", "actor")}
    with np.load(OUT / "garnetsense-local.npz") as f:
        for k in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(z[k], f[k])
        z["screen"] = f["screen"]
        z["notes"] = f["notes"]
    keys = pd.MultiIndex.from_arrays([b["r"], b["tick"], b["j"]])
    ids = keys.get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"], z["v"]]))
    assert ids.min() >= 0
    z["ids"] = ids
    return d, z, b, raw, fall


def listen(b, raw, idx, age):
    # Only the estimated direction, time and occupancy leave this renderer.
    sound = raw[(raw[:, 2] >= 0) & ((raw[:, 5] == 3) | ((raw[:, 5] == 2) & (raw[:, 4] == 1)))]
    row = sound[:, 0] * 1000000 + sound[:, 1]
    assert (np.diff(row) >= 0).all()
    key = b["r"][idx] * 1000000 + b["tick"][idx] + age
    lo, hi = np.searchsorted(row, [key - 31, key + 1])
    n = np.repeat(np.arange(len(idx)), hi - lo)
    seq = np.arange(len(n)) + (lo - (hi - lo).cumsum() + hi - lo)[n]
    lag = key[n] - row[seq]
    assert np.all((lag >= 0) & (lag < 32))
    offset = age - lag
    right = np.searchsorted(b["off"], offset)
    left = right - 1
    assert np.all(left >= 0)
    alpha = (offset - b["off"][left]) / (b["off"][right] - b["off"][left])
    x = b["x"]
    loc = x[idx[n], left, :, :3] * (1 - alpha[:, None, None]) + x[idx[n], right, :, :3] * alpha[:, None, None]
    sender = sound[seq, 2]
    ear = np.arange(5) + 5 * (b["j"][idx[n], None] // 5)
    p = np.arange(len(seq))
    delta = loc[p, sender, None, :] - loc[p[:, None], ear]
    gun = sound[seq, 5] == 2
    valid = (norm(delta) <= np.where(gun, 2000, 1100)[:, None]) & (sender[:, None] != ear)
    a, k = np.where(valid)
    code = n[a], k, gun[a].astype(int), lag[a] // 8
    mask = np.zeros((len(idx), 5, 2, 4), bool)
    np.logical_or.at(mask, code, sender[a] // 5 == ear[a, k] // 5)
    vector = np.zeros((*mask.shape, 2))
    shift = delta[a, k, :2]
    np.add.at(vector, code, shift / norm(shift).clip(min=0.01)[:, None])
    return vector * (~mask)[..., None]


def features(d, z, b, raw, fall, age):
    sel = z["age"] == age
    t = {k: x[sel] for k, x in z.items()}
    idx = t["ids"]
    n = len(idx)
    g, h = np.where(t["live"])
    j = t["v"]
    mate = h + 5 * t["side"][g]
    now = t["tick"] + age
    person = t["peer"][g, h] + 5 * t["side"][g]
    wound = idx[g]
    shots = raw[(raw[:, 5] == 2) & (raw[:, 4] == 1) & (raw[:, 2] >= 0)]
    lookup = np.sort((shots[:, 0] * 10 + shots[:, 2]) * 1000000 + shots[:, 1])
    mark = (t["r"][g] * 10 + mate) * 1000000 + now[g]
    shot = np.minimum(999, np.r_[lookup, 10**15][np.searchsorted(lookup, mark + 1)] - mark)
    reply = t["code"][g] // 18 == h
    assert np.all(np.bincount(g, reply) == (t["code"] < 90))
    death = fall[t["r"], j] - now
    assert np.all(death > 0)
    survive = death[g] > 128
    y = dict(
        fire=shot <= 128,
        reply=reply,
        save=reply & survive,
        before=reply & (t["lag"][g] < death[g]),
        after=reply & (t["lag"][g] > death[g]),
        trade=reply & (t["code"][g] % 6 == 4),
        survive=survive,
        win=t["win"][g].astype(bool),
    )
    pos = b["x"]

    def at(who, time):
        return pos[wound, np.searchsorted(b["off"], time), who]

    curr = at(mate, age)
    origin = at(mate, 0)
    earlier = at(mate, -age)
    mid = at(mate, age - 8)
    prev = at(mate, age - 16)
    turn = wrap(curr[:, 3] - origin[:, 3])
    wrong = wrap(at(person, age)[:, 3] - at(person, 0)[:, 3])
    past = wrap(origin[:, 3] - earlier[:, 3])
    latest = wrap(curr[:, 3] - mid[:, 3])
    speed = norm(curr[:, :2] - mid[:, :2]) / 32
    oldspeed = norm(mid[:, :2] - prev[:, :2]) / 32
    braking = np.maximum(0, oldspeed - speed)
    steadiness = np.exp(-abs(latest) / 6)
    stable = (abs(latest) < 5) & (speed < 0.4)
    stop = np.c_[speed, oldspeed, braking, steadiness, stable, abs(latest) / 45, abs(turn) / 90, abs(past) / 90]
    flags = []
    for offset in range(0, age + 1, 16):
        match = z["age"] == offset
        ref = pd.Index(z["ids"][match]).get_indexer(idx)
        assert ref.min() >= 0
        m = z["screen"][match][ref]
        flags.extend([m[g, h], m[g, j[g] % 5], m.sum(1)[g]])
    view = np.column_stack(flags)
    quiet = (
        (view[:, ::3].sum(1) == 0)
        & (np.searchsorted(lookup, mark + 1) == np.searchsorted(lookup, mark - 31))
        & (at(mate, age - 32)[:, 5] == curr[:, 5])
    )
    x = listen(b, raw, idx, 0)[g, h]
    recent = listen(b, raw, idx, age)[g, h]
    base = t["notes"][g, h].any(-1)

    def bearings(x):
        occ = norm(x) > 1e-5
        has = occ.any(2)
        v = np.take_along_axis(x, occ.argmax(2)[:, :, None, None], axis=2)[:, :, 0]
        azi = np.rad2deg(np.arctan2(v[..., 1], v[..., 0]))
        a = 30 * np.rint(wrap(azi - origin[:, 3, None]) / 30)
        return has, a, np.c_[has, occ.argmax(2) / 4, occ.sum(2) / 4]

    active, a, count = bearings(x)
    newer, theta, volume = bearings(recent)

    def direction(delta, channel=None, update=False):
        use, angle = (newer, theta) if update else (active, a)
        if channel is not None:
            use = use & (np.arange(2) == channel)
        residual = wrap(angle - delta[:, None])
        face = np.exp(-abs(residual) / 25) * use
        return np.c_[
            cosine(residual) * use,
            face,
            (abs(residual) <= 20) & use,
            face * (t["actor"][g, h, 21, None]),
            face * view[:, -3, None],
        ]

    aim = direction(turn)
    settle = np.c_[*[aim[:, 2:4] * q[:, None] for q in [stable, braking, steadiness, speed]]]
    blocks = dict(
        state=np.c_[t["team"][g], t["actor"][g, h], view, stop, base.reshape(len(g), -1), count, volume],
        prior=direction(past),
        mirror=direction(-turn),
        wrong=direction(wrong),
        ear=direction(0 * turn),
        aim=aim,
        gun=direction(turn, 1),
        step=direction(turn, 0),
        settle=settle,
        recent=direction(turn, update=True),
    )
    common = "state ear"
    forms = {k: common + " " + k for k in ["aim", "gun", "step", "prior", "mirror", "wrong", "recent"]}
    forms.update(state="state", base=common, settle=common + " aim settle")
    m, forms = matrix(blocks, forms)
    assert np.all(m[:, 0] == 1)
    assert (curr[:, 5] > 0).all()
    assert np.all(mate != j[g])
    assert np.all(t["live"][g, person % 5])
    t.update(g=g, h=h, actor=mate, shot=shot, quiet=quiet, active=active, a=a, turn=turn, past=past, stable=stable)
    print("risk", age, n, len(g), quiet.sum(), {k: v.sum() for k, v in y.items()}, flush=True)
    return t, m, forms, y


def branch(t, d, m, forms, y):
    r = t["r"][t["g"]]
    ids = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, group = np.unique(ids, return_index=True, return_inverse=True)
    maps = d["map"].to_numpy()[r[ix]]
    folds = dict(
        strict=list(partners(d, r[ix], 0, "both", True)),
        teams=list(partners(d, r[ix], 0, "both", False)),
        maps=[(maps != a, maps == a) for a in np.unique(maps)],
    )
    for lst in folds.values():
        np.testing.assert_array_equal(sum(te.astype(int) for _, te in lst), np.ones(len(ix)))
    assert not (y["reply"] & ~y["fire"]).any()
    labels = ["reply", "before", "after", "save", "trade"]
    target = np.column_stack([y[label] for label in labels]).astype(float)
    cond = {}
    for key in ("base", "aim"):
        op = ridge(m[:, forms[key]], target, y["fire"], group, folds, 25, True)
        cond[key] = {split: dict(zip(labels, val.T.clip(0, 1), strict=True)) for split, val in op.items()}
    if np.all(t["age"] == 32):
        rows = len(r)
        log = {k: np.zeros(rows) for k in ("log_base", "log_aim", "log_chain", "log_ear")}
        for tr, te in folds["strict"]:
            a, b = tr[group], te[group]
            for suffix in ["base", "aim"]:
                x = m[:, forms[suffix]]
                train = x[a]
                log["log_" + suffix][b] = expit(x[b] @ logistic(train, y["reply"][a], penalty=25))
                fire = expit(x[b] @ logistic(train, y["fire"][a], penalty=25))
                keep = a & y["fire"]
                conversion = expit(x[b] @ logistic(x[keep], y["reply"][keep], penalty=25))
                log["log_chain" if suffix == "aim" else "log_ear"][b] = fire * conversion
        assert all((z > 0).all() for z in log.values())
        cond["log"] = {k: dict(reply=v) for k, v in log.items()}
    return cond


def prices(d, t, m, forms, y):
    # Scored once per wound, including cases with no quiet helper.
    r = t["r"]
    g = t["g"]
    idx = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    np.testing.assert_array_equal(g[idx], np.arange(len(r)))
    ids = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, group = np.unique(ids, return_index=True, return_inverse=True)
    maps = d["map"].to_numpy()[r[ix]]
    folds = dict(
        strict=list(partners(d, r[ix], 0, "both", True)),
        teams=list(partners(d, r[ix], 0, "both", False)),
        maps=[(maps != a, maps == a) for a in np.unique(maps)],
    )
    # Pool per-wound peaks on exactly the same information shared by
    # the direct and scenario models. First 52 features already repeated.
    x = np.asarray(m[:, forms["aim"]])
    v = np.maximum.reduceat(x, idx, axis=0)
    actual = np.column_stack([y["win"][idx], y["survive"][idx]]).astype(float)
    reply = np.bincount(g, y["reply"])
    save = np.bincount(g, y["save"])
    truth = np.c_[1 - reply, save, reply - save]
    assert (truth >= 0).all()
    train = np.c_[v, truth[:, 1:]]
    # Ridge for class shifts, recovering per-fold coefficients alongside
    # a direct control. No held label participates in conditionals.
    demo = [np.flatnonzero(group == u) for u in range(len(ix))]
    xx = np.stack([train[q].T @ train[q] for q in demo])
    xy = np.stack([train[q].T @ actual[q] for q in demo])
    penalty = np.eye(train.shape[1]) * 25
    penalty[0, 0] = 0
    result = {}
    for name, parts in folds.items():
        direct = np.zeros_like(actual)
        price = np.zeros((len(r), 3, 2))
        coverage = np.zeros(len(r))
        for a, b in parts:
            z = xx[a].sum(0) + penalty
            rhs = xy[a].sum(0)
            held = b[group]
            coverage[held] += 1
            direct[held] = v[held] @ np.linalg.solve(z[:-2, :-2], rhs[:-2])
            coef = np.linalg.solve(z, rhs)
            price[held] = (v[held] @ coef[:-2])[:, None, :]
            price[held, 1:] += coef[None, -2:]
        assert (coverage == 1).all()
        result[name] = direct.clip(0, 1), price.clip(0, 1)
    return actual, truth, result


def issue(t, d, age, method, split, rows, p):
    actual, truth, result = method
    direct, price = result[split]
    g = t["g"]
    scores = {"direct": direct, "oracle": (price * truth[..., None]).sum(1)}
    for k in ("base", "aim", "base_chain", "fire_chain", "fire_only"):
        reply = np.bincount(g, p[k]["reply"]).clip(0, 1)
        save = np.bincount(g, np.minimum(p[k]["save"], p[k]["reply"])).clip(0, reply)
        joint = np.c_[1 - reply, save, reply - save]
        assert (joint >= 0).all()
        scores[k] = (joint[..., None] * price).sum(1)
    ci = bootstrap(d, t["r"])
    for j, label in enumerate(["win", "survive"]):
        for model, ref in [
            ("aim", "direct"),
            ("fire_chain", "direct"),
            ("fire_chain", "aim"),
            ("fire_chain", "base_chain"),
            ("fire_chain", "fire_only"),
            ("oracle", "fire_chain"),
        ]:
            v = actual[:, j]
            q = scores[model][:, j]
            loss = (v - q) ** 2
            base = (v - scores[ref][:, j]) ** 2
            rows.append(
                dict(
                    age=age,
                    scope="wound",
                    label=label,
                    model=model,
                    ref=ref,
                    split=split,
                    n=len(q),
                    hits=v.sum(),
                    estimate=q.mean(),
                    rate=v.mean(),
                    base=base.mean(),
                    brier=loss.mean(),
                    **ci(base - loss),
                )
            )


def assess(age, t, d, y, p, split, rows, method):
    g = t["g"]
    r = t["r"][g]
    all_rows = r >= 0
    quiet = t["quiet"]
    for key in p:
        for label in ("reply", "before", "after", "save", "trade"):
            if label not in p[key]:
                continue
            h = p[key][label]
            p[key][label] = h / np.bincount(g, h)[g].clip(min=1)
    issue(t, d, age, method, split, rows, p)
    role = {}
    for label in ("reply", "before", "after", "save", "trade"):
        mass = np.bincount(g, p["base"][label])[g]
        weight = p["aim"][label]
        total = np.bincount(g, weight)[g]
        role[label] = np.where(total > 0, weight * mass / total.clip(min=1e-8), p["base"][label])
        np.testing.assert_allclose(np.bincount(g, p["base"][label]), np.bincount(g, role[label]), atol=1.0e-7)
    p["role"] = role
    scopes = {"all": all_rows, "quiet": quiet}
    if split == "strict":
        scopes.update(
            quiet_here=quiet & t["active"].any(1), open=~quiet, ct=quiet & (t["actor"] >= 5), t=quiet & (t["actor"] < 5)
        )
    for scope, mask in scopes.items():
        ci = bootstrap(d, r[mask])
        for label, truth in y.items():
            if scope not in ("all", "quiet") and label not in ("reply", "save", "fire"):
                continue
            pairs = [("aim", "base"), ("settle", "aim")]
            if scope in ("all", "quiet") and split == "strict":
                pairs += [
                    ("base", "state"),
                    ("aim", "wrong"),
                    ("aim", "mirror"),
                    ("aim", "prior"),
                    ("aim", "recent"),
                    ("aim", "gun"),
                    ("aim", "step"),
                    ("gun", "base"),
                    ("step", "base"),
                ]
            if label in role:
                pairs += [
                    ("role", "base"),
                    ("fire_chain", "aim"),
                    ("fire_chain", "base_chain"),
                    ("fire_only", "base_chain"),
                    ("fire_chain", "fire_only"),
                ]
            if age == 32 and split == "strict" and label == "reply":
                pairs += [
                    ("log_aim", "log_base"),
                    ("log_chain", "log_ear"),
                    ("log_chain", "log_aim"),
                    ("log_chain", "fire_chain"),
                    ("log_aim", "aim"),
                ]
            for key, ref in pairs:
                q = p[key][label][mask]
                v = truth[mask]
                loss = (q - v) ** 2
                baseline = (p[ref][label][mask] - v) ** 2
                assert np.isfinite(loss).all()
                rows.append(
                    dict(
                        age=age,
                        scope=scope,
                        label=label,
                        model=key,
                        ref=ref,
                        split=split,
                        n=len(q),
                        hits=v.sum(),
                        estimate=q.mean(),
                        rate=v.mean(),
                        base=baseline.mean(),
                        brier=loss.mean(),
                        **ci(baseline - loss),
                    )
                )
    if split == "strict":
        alerts(age, t, d, y, p, rows)
        groups(age, t, y, p, rows)


def groups(age, t, y, p, rows):
    off = t["a"]
    turn = t["turn"][:, None]
    gain = abs(off) - abs(wrap(off - turn))
    advance = (gain >= 25) & (abs(wrap(off - turn)) <= 25) & t["active"]
    recede = (gain <= -25) & t["active"]
    stayed = (abs(off) <= 25) & (abs(turn) <= 10) & t["active"]
    for c, channel in enumerate(["steps", "guns"]):
        quiet = t["quiet"]
        for tag, mask in [
            ("close", advance[:, c]),
            ("away", recede[:, c]),
            ("held", stayed[:, c]),
            ("settled", advance[:, c] & t["stable"]),
            ("still", advance[:, c] & ~t["stable"]),
        ]:
            use = quiet & mask
            if not use.any():
                continue
            for label in ("reply", "fire", "save", "trade", "survive", "win"):
                q = p["base"][label][use]
                v = y[label][use]
                rows.append(
                    dict(
                        age=age,
                        scope=channel,
                        label=label,
                        model=tag,
                        ref="base",
                        split="observed",
                        n=use.sum(),
                        hits=v.sum(),
                        estimate=q.mean(),
                        rate=v.mean(),
                    )
                )
    conflict = quiet & t["active"].all(1) & (abs(wrap(off[:, 0] - off[:, 1])) >= 60)
    for tag, mask in [("gun", advance[:, 1]), ("step", advance[:, 0])]:
        use = conflict & mask
        for label in ("reply", "fire", "save", "survive"):
            if not use.any():
                continue
            rows.append(
                dict(
                    age=age,
                    scope="conflict",
                    label=label,
                    model=tag,
                    split="observed",
                    n=use.sum(),
                    hits=y[label][use].sum(),
                    rate=y[label][use].mean(),
                )
            )


def alerts(age, t, d, y, p, rows):
    g = t["g"]
    r = t["r"][g]
    tick = t["tick"][g]
    for scope, mask in dict(all=r >= 0, quiet=t["quiet"]).items():
        rounds = len(np.unique(r[mask]))
        for kind in ["base", "aim", "fire_chain"]:
            for label, cut in [("reply", 0.15), ("reply", 0.25), ("save", 0.1)]:
                prob = p[kind][label]
                ids = first(r, tick, prob, mask & (prob >= cut))
                if not len(ids):
                    continue
                hits = ids[y[label][ids]]
                lag = t["lag"][g[hits]]
                assert (lag > 0).all()
                rows.append(
                    dict(
                        age=age,
                        scope=scope,
                        label=label,
                        model=kind,
                        split="first",
                        n=len(ids),
                        hits=len(hits),
                        estimate=prob[ids].mean(),
                        rate=len(hits) / len(ids),
                        cut=cut,
                        rounds=rounds,
                        miss=len(ids) - len(hits),
                        lead=np.median(lag) / 64 if len(hits) else None,
                        early=((lag >= 64) & (t["shot"][hits] >= 64)).sum(),
                        fire=y["fire"][ids].sum(),
                        save=y["save"][ids].sum(),
                        trade=y["trade"][ids].sum(),
                        won=y["win"][ids].sum(),
                    )
                )
                if scope == "quiet" and label == "reply" and cut == 0.15 and kind == "aim":
                    for success in [True, False]:
                        subset = ids[y[label][ids] == success]
                        rank = (
                            prob
                            - p["base"][label]
                            + 0.1 * (t["shot"] >= 64)
                            + 0.1 * (abs(t["turn"]) >= 25)
                            + 0.1 * (t["active"][:, 1])
                        )
                        for u in subset[np.argsort(-rank[subset])[:3]]:
                            rec = d.iloc[r[u]]
                            print(
                                "case",
                                age,
                                success,
                                rec.demo,
                                rec["round"],
                                tick[u],
                                slot(t["v"][g[u]]),
                                slot(t["actor"][u]),
                                t["active"][u],
                                t["a"][u],
                                t["turn"][u],
                                round(prob[u], 3),
                                round(p["base"][label][u], 3),
                                t["shot"][u],
                                t["lag"][g[u]],
                                {k: int(a[u]) for k, a in y.items()},
                            )


def main():
    d, z, b, raw, fall = load()
    rows = []
    for age in (32, 16):
        t, m, forms, y = features(d, z, b, raw, fall, age)
        cond = branch(t, d, m, forms, y)
        method = prices(d, t, m, forms, y)
        for split, p in forecast(d, dict(r=t["r"][t["g"]]), m, forms, y):
            for name, first_part, second in [
                ("fire_chain", "aim", "aim"),
                ("base_chain", "base", "base"),
                ("fire_only", "aim", "base"),
            ]:
                p[name] = {k: p[first_part]["fire"] * v for k, v in cond[second][split].items()}
            if age == 32 and split == "strict":
                p.update(cond["log"])
            assess(age, t, d, y, p, split, rows, method)
    df = pd.DataFrame(rows)
    print(df.query("scope=='quiet' and label=='reply' and split=='strict'").iloc[:, :15].to_string(index=False))
    df.to_csv(OUT / "scoroditeview.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
