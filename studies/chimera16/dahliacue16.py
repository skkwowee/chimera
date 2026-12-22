"""Dahlia. Predict a third player's response after a firearm kill.

Development only. Start at every Camellia death with killer and at least
one opponent alive and round ongoing. Within ticks 1..128 identify the
first opponent dealing opposing firearm HP damage to that killer. None
and tied sources share null. Within 1..64 ticks after that incoming hit,
does a different teammate of the killer damage its source by gun? The
response can come even after the killer dies. Same-tick hits are not
responses. Multiple simultaneous responders use the lowest player slot.
Clocks repeat within rounds and these statistics carry no intent, causal,
audibility, awareness or coordination claim.

The primary joint score at the kill is summed Brier for attacker identity
crossed with a subsequent teammate response or its absence, plus null.
Compare Route with Near under strict exclusion of event, map and teams.
All 10,255 active clocks are retained. Triple additionally names the
first responder. Yes is binary occurrence of the full chain, Named adds
attacker identity. Aided fixes the actual incoming attacker as a separate
diagnostic. Conditional_choice further fixes the occurrence of response.
The first attacker mass and softmax identity are common to all variants,
using Camellia state and player features. Models learn response given a
first attacker on the corresponding training examples, and responder
identity by softmax among living teammates on response examples. Integrate
all potential attackers at the original cutoff. A lone killer cannot be
helped. Ridge 80 and training-only scaling follow Bayberry.

Near uses health, roster, time, pressure, opponent and killer aim, and
helper spacing, motion, readiness and recent cues. Static also uses the
current helper's sight, smoke, aim and the opponent's line back at them.
Old uses those lines a quarter second earlier. For Route, sample all
Bayberry standing and 8 heading alternatives for each living player.
Use the current heading of movement over a quarter second to weight
directed paths to nearby navigation centers. Hold aim, posture and smoke
fixed. For each possible future attacker position, estimate the chance of
a clear head ray to the killer, and separately to each teammate, averaging
over each of their own 9 potential positions. Weight attacker destinations
by 0.02 + 0.25 times geometric exposure + 0.75 times exposure attenuated
by attacker aim error, then renormalize and pool helper opportunities.
This is an estimate of possible exposure, not an observed firing path.
Independent omits that conditioning. Combined includes both.
Flat drops movement weighting. Reverse negates movement. Wrong reassigns
projected opportunities across surviving threats. Peer cycles them across
available teammates. Other cues and the incoming attack model stay fixed.

The exploratory second forecast activates exactly on the first damage.
Frozen reads the original conditional estimate at the now known attacker.
Clock refits adding elapsed time, reported raw damage (can include
overkill), current survival of the killer, and surviving teammate count.
Prox uses Near instead of Route as the underlying geometry. Exclude
teammates and attackers already dead from the updated choices. Fresh
adds shots, steps and HP events since the kill, capped at the last
64 ticks. Past shifts this window to end on the original kill. Swap
reassigns ally notifications among surviving allies while keeping the
attacker signals intact. Sound uses only emitted shots and step events.
Damage uses only HP events. All preserve Clock controls. Nested fits a
monotone two-slope calibration of Fresh's response probability around
20 percent, using two inner halves by series within each training fold.
The extra terms and calibration are exploratory after observing high
forecast errors. Return and Partner score response and named response,
Actor fixes actual response. While_alive and Loss apply only to surviving
killers at activation. They predict whether another player hits the
aggressor before the killer dies and whether the killer dies within a
second, respectively. New excludes previously ongoing ally damage.
Late requires at least one second to the first damage.

Attack alerts at the kill name the attacker and predict a response.
Activated alerts predict a response at incoming damage, and Named alerts
also predict the teammate. Each takes the first threshold crossing per
round and highest score on a tied clock. Volume cutoffs match counts
retrospectively. Lead is median seconds remaining to the response at
that forecast, on correct calls. Prior means another ally already dealt
damage to this threat between 32 ticks before the kill and the incoming
hit, inclusive. Simul counts such damage on the hit tick. Lost and
Killed count elimination of original killer and attacker by one second
after activation. Before_death and After_death exclude same-tick ties.
Summary lead is the time from incoming damage to teammate damage.
Named_nested compares the calibrated activated forecast. Matched
evaluates all methods on the same first Nested named alerts. There,
Added and Lost are corrections and newly wrong identities respectively
and gain is the improvement in accuracy. Map, team and extra panels
overlap with strict. Positive gains lower
loss. Series intervals resample whole series at fixed predictions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayberrycue16 import probes
from camelliacue16 import OUT, features, ground, read
from quincecue16 import odds
from redbudcue16 import identity
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats


def samples():
    z = read()
    ground(z)
    x = z["x"][:, 1]
    live = x[:, :, 5] > 0
    mates = live & ~z["ok"] & (np.arange(10) != z["i"][:, None])
    with np.load(OUT / "islegrid-local.npz") as f:
        ix = np.searchsorted(f["r"], z["r"])
        test = {key: f[key + "_test"][:, ix] for key in z["train"]}
    z.update(mate=mates, test=test)
    return z


def labels(z):
    # All times relative to the original kill.
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    n = len(z["r"])
    delay = np.full(n, 999)
    reply = np.full(n, 999)
    attacker = np.full(n, -1)
    partner = np.full(n, -1)
    initial = np.zeros(n, bool)
    down = np.full(n, 999)
    revenge = np.full(n, 999)
    echo = np.zeros(n, bool)
    tie = np.zeros(n, bool)
    alive = z["mate"].copy()
    pulse = np.zeros((n, 2, 10, 5))
    severity = np.zeros(n)
    for k in np.flatnonzero(z["active"]):
        lo, hi = np.searchsorted(e[:, 0], [z["r"][k], z["r"][k] + 1])
        _, t, a, b, gun, event, amt = e[lo:hi].T
        dt = t - z["tick"][k]
        opp = (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        hp = opp & (event == 0) & (gun == 1) & (amt > 0)
        s = z["i"][k]
        inc = hp & (dt > 0) & (dt <= 128) & (b == s)
        if not inc.any():
            continue
        lag = dt[inc].min()
        source = np.unique(a[inc & (dt == lag)])
        if len(source) != 1:
            tie[k] = True
            continue
        who = source.item()
        delay[k] = lag
        attacker[k] = who
        assert z["ok"][k, who]
        severity[k] = amt[inc & (dt == lag)].sum()
        gone = (event == 1) & (dt > 0) & (dt <= lag) & (b >= 0)
        alive[k, b[gone]] = False
        for f, stop in enumerate((lag, 0)):
            during = (dt <= stop) & (dt > stop - min(lag, 64))
            fire = during & (a >= 0) & (event == 2) & (gun == 1)
            steps = during & (a >= 0) & (event == 3)
            recent = during & hp
            np.add.at(pulse[k, f, :, 0], a[fire], 1)
            pulse[k, f, a[steps], 1] = 1
            pulse[k, f, a[recent], 2] = 1
            pulse[k, f, a[recent & (b == who)], 3] = 1
            pulse[k, f, b[recent], 4] = 1
        other = hp & (a != s) & (b == who)
        down[k] = dt[(event == 1) & (b == s) & (dt > 0)].min(initial=999)
        revenge[k] = dt[(event == 1) & (b == who) & (dt > 0)].min(initial=999)
        initial[k] = (other & (dt >= -32) & (dt <= lag)).any()
        echo[k] = (other & (dt == lag)).any()
        valid = other & (dt > lag) & (dt <= lag + 64)
        if valid.any():
            reply[k] = dt[valid].min()
            p = np.unique(a[valid & (dt == reply[k])])
            # Same-tick ties in support use lower player slot.
            partner[k] = p.min()
            assert z["mate"][k, partner[k]]
    z.update(
        live_now=alive,
        emissions=pulse,
        raw=severity,
        delay=delay,
        reply=reply,
        attacker=attacker,
        partner=partner,
        prior=initial,
        simul=echo,
        down=down,
        revenge=revenge,
        tie=tie,
    )
    print(
        "target",
        (attacker >= 0).sum(),
        tie.sum(),
        (partner >= 0).sum(),
        (reply < down).sum(),
        ((partner >= 0) & ~initial).sum(),
        flush=True,
    )


def traces(z):
    # Every surviving opponent and the players on the killer's side.
    r, a = np.where(z["ok"] & z["active"][:, None])
    killer = z["i"][r]
    kin = 5 * (killer[:, None] // 5) + np.arange(5)
    allies = kin[kin != killer[:, None]].reshape(-1, 4)
    group = np.c_[killer, allies]
    valid = z["mate"][r[:, None], allies]
    z.update(risk=r, enemy=a, allies=allies, available=valid)
    dest = OUT / "dahliacue-local.npz"
    if dest.exists():
        with np.load(dest) as f:
            np.testing.assert_array_equal(f["keys"], np.c_[r, a, group])
            np.testing.assert_array_equal(f["kills"], z["kills"])
            return f["trace"]
    d = z["frame"].assign(seconds=z["seconds"])
    root = Path.home() / ".awpy"
    x = z["x"][:, 1]
    dx = x[:, :, :3] - z["x"][:, 0, :, :3]
    smoke = clouds(d)
    yaw, pitch = np.deg2rad(x[:, :, 3:5]).transpose(2, 0, 1)
    face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    valid5 = np.c_[np.ones(len(r), bool), valid]
    trace = np.zeros((len(r), 4, 3, 8), "f")
    for name, sel in d.groupby("map").indices.items():
        take = np.flatnonzero(np.isin(r, sel))
        perm = np.full(len(d), -1)
        perm[sel] = np.arange(len(sel))
        pos = probes(root / "navs" / f"de_{name}.json", x[sel], (x[sel, :, 5] > 0) & z["active"][sel, None])
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        motion = pos - x[sel, :, None, :3]
        length = np.linalg.norm(motion, axis=-1)
        tilt = ((motion * dx[sel, :, None]).sum(-1) / length.clip(min=1) / 62.5).clip(-1, 1)
        stay = 1.8 * (np.arange(9) == 0) - length / 450
        weights = [softmax(stay + coef * tilt, axis=-1) for coef in (1.75, 0, -1.75)]
        pos[:, :, :, 2] += 64 - 18 * x[sel, :, None, 11]
        for off in range(0, len(take), 512):
            batch = take[off : off + 512]
            m, h = np.where(valid5[batch])
            edge = batch[m]
            ix = r[edge]
            start = group[edge, h]
            stop = a[edge]
            key = perm[ix]
            loc = pos[key, start]
            other = pos[key, stop]
            p, q = np.indices((9, 9)).reshape(2, 81)
            u = loc[:, p].reshape(-1, 3)
            v = other[:, q].reshape(-1, 3)
            ray = clear(scene, u, v)
            awake = np.flatnonzero(ray)
            ray[awake] &= ~obscured(smoke, ix[awake // 81], u[awake], v[awake])
            ray = ray.reshape(-1, 9, 9)
            bearing = other[:, None] - loc[:, :, None]
            bearing /= np.linalg.norm(bearing, axis=-1, keepdims=True).clip(min=1)
            own = (face[ix, start, None, None] * bearing).sum(-1)
            rival = -(face[ix, stop, None, None] * bearing).sum(-1)
            focus = np.exp(-np.degrees(np.arccos(own.clip(-1, 1))) / 20)
            sight = np.exp(-np.degrees(np.arccos(rival.clip(-1, 1))) / 20)
            for variant, w in enumerate(weights):
                # Keep the aggressor location axis. Integrate each teammate
                # independently over their nine proposed positions.
                probs = w[key, start, :, None] * ray
                raw = probs.sum(1)
                trained = (probs * focus).sum(1)
                danger = (probs * sight).sum(1)
                opportunities = np.zeros((len(batch), 5, 9))
                looking = opportunities.copy()
                danger_map = opportunities.copy()
                opportunities[m, h] = raw
                looking[m, h] = trained
                danger_map[m, h] = danger
                wa = w[perm[r[batch]], a[batch]]
                # Modest floor for unmodeled lines, wallbangs and stance.
                exposure = 0.02 + 0.25 * opportunities[:, 0] + 0.75 * danger_map[:, 0]
                tilted = wa * exposure
                tilted /= tilted.sum(1, keepdims=True)
                item = np.stack([opportunities[:, 1:], looking[:, 1:], danger_map[:, 1:]], 3)
                flat = (item * wa[:, None, :, None]).sum(2)
                linked = (item * tilted[:, None, :, None]).sum(2)
                edge0 = flat[:, :, 0]
                edge1 = linked[:, :, 0]
                trace[batch, :, variant] = np.concatenate(
                    [flat, np.log1p(edge0[:, :, None] * 20), linked, np.log1p(edge1[:, :, None] * 20)], 2
                )
        del scene, mesh, tri
        print(name, len(take), flush=True)
    np.savez_compressed(dest, keys=np.c_[r, a, group], kills=z["kills"], trace=trace)
    return trace


def build(z, trace):
    r = z["risk"]
    a = z["enemy"]
    killer = z["i"][r]
    team = z["allies"]
    available = z["available"]
    live = available.astype(float)
    row = r[:, None]
    x = z["x"][:, 1]
    origin = x[r, killer]
    threat = x[r, a]
    ally = x[row, team]
    gap = ally[:, :, :3] - threat[:, None, :3]
    near = np.exp(-np.linalg.norm(gap, axis=2) / 700)
    adjacent = np.exp(-np.linalg.norm(ally[:, :, :3] - origin[:, None, :3], axis=2) / 700)
    vec = origin[:, :3] - threat[:, :3]
    cos = (gap * vec[:, None]).sum(2) / (np.linalg.norm(gap, axis=2) * np.linalg.norm(vec, axis=1)[:, None]).clip(min=1)
    separate = np.sqrt((1 - cos.clip(-1, 1)) / 2)
    pulse = z["pulse"][:, 0]
    hp = ally[:, :, 5] / 100
    ready = (ally[:, :, 8] > 0) & (ally[:, :, 9] == 0) & (ally[:, :, 14] <= 0) & (z["weapon"][row, 1, team] != "")
    shot = pulse[row, team, 0]
    step = pulse[row, team, 3]
    live_count = available.sum(1)
    g = z["geom"][:, 1]
    shot_by = g[r, a, killer]
    shot_to = g[r, killer, a]
    control = np.c_[
        killer < 5,
        z["seconds"][r],
        live_count,
        z["ok"][r].sum(1),
        origin[:, 5],
        threat[:, 5],
        origin[:, 7],
        threat[:, 7],
        pulse[r, a, 0],
        pulse[r, killer, 2],
        shot_by[:, [0, 3, 4, 6]],
        shot_to[:, [3, 4, 6]],
        z["nav"][r, a][:, [0, 3, 4]],
    ]
    before = ally[:, :, :3] - z["x"][row, 0, team, :3]
    moving = (before * (-gap)).sum(2) / np.linalg.norm(gap, axis=2).clip(min=1)
    sibling = np.stack([near, adjacent, hp, ready, shot, step, moving, near * ready, near * separate], 2)

    def static(index):
        f = z["geom"][:, index]
        outbound = f[row, team, a[:, None]]
        inbound = f[row, a[:, None], team]
        return np.concatenate([outbound[:, :, [1, 2, 3, 4, 6]], inbound[:, :, [3, 4, 6]]], 2)

    direct = static(1)
    at = np.full_like(z["ok"], -1, dtype=int)
    at[r, a] = np.arange(len(r))
    swap = np.arange(len(r))
    for count in range(2, 5):
        use = z["ok"][r].sum(1) == count
        swap[use] = np.roll(swap[use].reshape(-1, count), 1, axis=1).ravel()
    assert (r == r[swap]).all()
    ps = trace[:, :, 0, :4]
    linked = trace[:, :, 0, 4:]
    models = {}

    def attach(key, base, extra=None):
        vecs = [sibling]
        if base is not None:
            vecs.append(base)
        if extra is not None:
            vecs.extend([extra, extra[:, :, :1] * separate[:, :, None], extra[:, :, :1] * ready[:, :, None]])
        features = np.concatenate(vecs, 2)
        peak = np.where(available[:, :, None], features, -np.inf).max(1)
        peak[~available.any(1)] = 0
        models[key] = (np.c_[control, peak], features)

    attach("near", None)
    attach("static", direct)
    attach("old", static(0))
    attach("route", direct, linked)
    attach("independent", direct, ps)
    attach("flat", direct, trace[:, :, 1, 4:])
    attach("reverse", direct, trace[:, :, 2, 4:])
    attach("wrong", direct, linked[swap])
    # Preserve the current lines. Shift projected support to another teammate.
    peer = np.tile(np.arange(4), (len(r), 1))
    for count in range(2, 5):
        u, v = np.where(available & (live_count[:, None] == count))
        peer[u, v] = np.roll(v.reshape(-1, count), 1, axis=1).ravel()
    attach("peer", direct, linked[np.arange(len(r))[:, None], peer])
    attach("combined", direct, np.concatenate([linked, ps], 2))
    # Additional target: identity of the first returning teammate.
    yes = z["partner"][r] >= 0
    qualified = z["attacker"][r] == a
    actual = (team == z["partner"][r, None]).argmax(1)
    assert available[yes, actual[yes]].all()
    z.update(
        qualified=qualified,
        models=models,
        choice=actual,
        pairs=at,
        lookup=at[np.arange(len(z["r"])), z["attacker"]],
        shared=linked[:, :, 0] * live,
    )
    _, actors, state = features(z)
    return state, actors


def fit(z, allx, split):
    r = z["risk"]
    a = z["enemy"]
    yes = z["attacker"] >= 0
    helped = z["partner"] >= 0
    valid = z["active"]
    eligible = z["available"].any(1)
    models = {
        k: v
        for k, v in z["models"].items()
        if split == "strict" or k in ("route", "near", "static", "independent", "reverse")
    }
    x, actors = allx
    first = dict(ok=z["ok"], outcome=z["attacker"], yes=yes)
    mass = np.zeros(len(valid))
    claim = np.zeros_like(z["ok"], float)
    conditional = {k: np.zeros(len(r)) for k in models}
    helper = {k: np.zeros((len(r), 4)) for k in models}
    test = valid & z["test"][split].any(0)
    done = np.zeros_like(test)
    for tr, te in zip(z["train"][split], z["test"][split], strict=True):
        train = valid & tr
        held = valid & te
        if not held.any():
            continue
        assert not (held & done).any() and not (train & held).any()
        done |= held
        mass[held] = odds(x, train, held, yes)
        claim[held] = identity(actors, train, held, first)
        i = np.flatnonzero(train[r] & z["qualified"] & eligible)
        j = np.flatnonzero(held[r] & eligible)
        if not len(j):
            continue
        ix = np.r_[i, j]
        use = np.arange(len(ix)) < len(i)
        c = dict(ok=z["available"][ix], yes=helped[r[ix]] & use, outcome=z["choice"][ix])
        assert c["yes"].any()
        y = helped[r[ix]] & use
        for key, (state, signal) in models.items():
            conditional[key][j] = odds(state[ix], use, ~use, y)
            helper[key][j] = identity(signal[ix], use, ~use, c)
    np.testing.assert_array_equal(test, done)
    edge = mass[r] * claim[r, a]
    for key in conditional:
        assert (conditional[key][~eligible] == 0).all()
        np.testing.assert_allclose(helper[key].sum(1), eligible & test[r], atol=1e-10)
    return test, mass, edge, conditional, helper


def score(z, split, res, rows):
    test, mass, edge, conditional, helper = res
    r = z["risk"]
    helped = z["partner"] >= 0
    qualified = z["qualified"]
    y = qualified & helped[r]
    at = z["lookup"]

    def aggregate(x):
        return np.bincount(r, weights=x, minlength=len(test))

    def metrics(key):
        p = conditional[key]
        joint = p * edge
        other = (1 - p) * edge
        name = helper[key]
        truth = np.eye(4)[z["choice"]] * y[:, None]
        assignment = aggregate(((joint[:, None] * name - truth) ** 2).sum(1))
        response = aggregate((joint - y) ** 2)
        no = aggregate((other - (qualified & ~y)) ** 2) + (1 - mass - (z["attacker"] < 0)) ** 2
        expected = aggregate(joint)
        outcome = helped.astype(int)
        observed_role = conditional[key][at]
        return dict(
            joint=response + no,
            triple=assignment + no,
            yes=(expected - outcome) ** 2,
            named=response + (1 - expected - (~helped)) ** 2,
            aided=(observed_role - outcome) ** 2,
            conditional_choice=aggregate(((name - truth) ** 2).sum(1) * y),
            nll=-np.log(
                np.where((z["attacker"] < 0), 1 - mass, np.where(helped, joint[at], other[at])).clip(min=1e-15)
            ),
        )

    bank = {key: metrics(key) for key in conditional}
    for key, d in bank.items():
        if key == "route":
            continue
        for task, base in d.items():
            if key not in ("static", "near", "independent") and task not in ("joint", "aided", "triple"):
                continue
            m = test.copy()
            if task == "aided":
                m &= z["attacker"] >= 0
            if task == "conditional_choice":
                m &= helped
            delta = base - bank["route"][task]
            take = m
            for scope in ("all", "multiple", "lead", "shared"):
                if scope != "all":
                    if task != "aided" or split != "strict" or key not in ("static", "near", "independent"):
                        continue
                    take = m.copy()
                    if scope == "multiple":
                        take &= z["mate"].sum(1) > 1
                    if scope == "lead":
                        take &= z["delay"] >= 64
                    if scope == "shared":
                        take &= z["shared"][at].max(1) > 0.20
                if not take.any():
                    continue
                gain = delta[take]
                rows.append(
                    dict(
                        task=task,
                        scope=scope,
                        split=split,
                        model="route",
                        ref=key,
                        n=take.sum(),
                        events=(z["attacker"][take] >= 0).sum(),
                        returns=helped[take].sum(),
                        base=base[take].mean(),
                        score=bank["route"][task][take].mean(),
                        gain=gain.mean(),
                        **stats(z["frame"].iloc[take], gain),
                    )
                )
                if scope == "all" and (
                    (task == "joint" and (split == "strict" or key in ("near", "static")))
                    or (task == "aided" and key in ("static", "near"))
                ):
                    print(
                        "metric",
                        split,
                        task,
                        key,
                        round(rows[-1]["base"], 7),
                        round(rows[-1]["score"], 7),
                        round(rows[-1]["series_low"], 7),
                        round(rows[-1]["series_high"], 7),
                        flush=True,
                    )


def recalibrate(x, train, held, series, y, base):
    # Group halves of each outer training set; no outer response enters.
    ids, n = np.unique(series[train], return_counts=True)
    which = np.isin(series, ids[np.argsort(-n, kind="stable")[::2]])
    cross = np.zeros(len(x))
    for side in (which, ~which):
        h = train & side
        cross[h] = odds(x, train & ~side, h, y)

    def design(p):
        v = logit(p.clip(1e-6, 1 - 1e-6)) - logit(0.2)
        return np.c_[np.ones(len(v)), v.clip(max=0), v.clip(min=0)]

    mat = design(cross[train])
    prior = np.array([logit(0.2), 1.0, 1.0])

    def obj(beta):
        h = mat @ beta
        delta = beta - prior
        return (np.logaddexp(0, h) - h * y[train]).sum() + 4 * (delta @ delta), mat.T @ (
            expit(h) - y[train]
        ) + 8 * delta

    opt = minimize(obj, prior, jac=True, bounds=[(None, None), (0, 2), (0, 2)], method="L-BFGS-B")
    assert opt.success
    return expit(design(base[held]) @ opt.x)


def activation(z, split, res, rows):
    # The source has just injured the killer. Only here may its identity,
    # raw damage, current roster and intervening events enter a prediction.
    test, _, _, conditional, helper = res
    idx = np.flatnonzero(z["attacker"] >= 0)
    j = z["lookup"][idx]
    ally = z["allies"][j]
    actor = z["attacker"][idx]
    at = z["delay"][idx]
    down = z["down"][idx]
    reply = z["reply"][idx]
    possible = z["live_now"][idx[:, None], ally] & (z["revenge"][idx, None] > at[:, None])
    n = len(idx)
    any_friend = possible.any(1)
    target = reply < 999
    ahead = reply < down
    dies = down <= at + 64
    survived = down > at
    slot = z["choice"][j]
    assert possible[np.flatnonzero(target), slot[target]].all()
    frozen = conditional["route"][j]
    chosen = helper["route"][j]
    bonus = np.c_[at / 64, np.log1p(z["raw"][idx]), survived, possible.sum(1)]
    state = {}
    edges = {}
    peer = np.tile(np.arange(4), (n, 1))
    for count in range(2, 5):
        u, v = np.where(possible & (possible.sum(1)[:, None] == count))
        peer[u, v] = np.roll(v.reshape(-1, count), 1, axis=1).ravel()

    def add(key, source, fresh=False, stale=False, swap=False):
        base, relative = z["models"][source]
        rel = relative[j]
        state[key] = np.c_[base[j], bonus]
        if fresh or stale:
            ch = z["emissions"][idx, int(stale)]
            emit = ch[np.arange(n)[:, None], ally]
            if key == "sound":
                emit = emit.copy()
                emit[:, :, 2:] = 0
            if key == "damage":
                emit = emit.copy()
                emit[:, :, :2] = 0
            if swap:
                emit = emit[np.arange(n)[:, None], peer]
            lines = z["shared"][j]
            prox = rel[:, :, 0]
            exposed = emit[:, :, 0].clip(max=1) * lines
            rushing = emit[:, :, 1] * lines
            contest = emit[:, :, 2] * prox
            connected = np.concatenate([emit, np.stack([exposed, rushing, contest], 2)], 2)
            contact = ch[np.arange(n), actor]
            if key == "sound":
                contact = contact.copy()
                contact[:, 2:] = 0
            if key == "damage":
                contact = contact.copy()
                contact[:, :2] = 0
            peaks = (connected * possible[:, :, None]).max(1)
            state[key] = np.c_[state[key], contact, peaks]
            rel = np.concatenate([rel, connected], 2)
        edges[key] = rel

    add("clock", "route")
    add("prox", "near")
    add("fresh", "route", fresh=True)
    add("past", "route", stale=True)
    add("sound", "route", fresh=True)
    add("damage", "route", fresh=True)
    nested = np.zeros(n)
    series = z["frame"].series.to_numpy()[idx]
    add("swap", "route", fresh=True, swap=True)
    models = {k: np.zeros((n, 4)) for k in state}
    names = {k: np.zeros((n, 4)) for k in state}
    c = dict(ok=possible, yes=target, outcome=slot)
    for tr, te in zip(z["train"][split], z["test"][split], strict=True):
        train = tr[idx]
        held = te[idx]
        if not held.any():
            continue
        for key, x in state.items():
            fit = train & any_friend
            k = held & any_friend
            if k.any():
                models[key][k, 0] = odds(x, fit, k, target)
                names[key][k] = identity(edges[key], fit, k, c)
                if key == "fresh":
                    nested[k] = recalibrate(x, fit, k, series, target, models[key][:, 0])
            if split == "strict":
                v = fit & survived
                k = held & any_friend & survived
                if k.any():
                    models[key][k, 1] = odds(x, v, k, ahead)
                if key in ("clock", "prox", "fresh"):
                    models[key][held & survived, 2] = odds(x, train & survived, held & survived, dies)
    forecasts = {key: (p[:, 0], names[key]) for key, p in models.items()}
    forecasts["frozen"] = (frozen, chosen)
    forecasts["nested"] = (nested, names["fresh"])
    held = test[idx]

    def metrics(pr, who):
        y = np.eye(4)[slot] * target[:, None]
        return {
            "return": (pr - target) ** 2,
            "partner": (pr - target) ** 2 + ((who * pr[:, None] - y) ** 2).sum(1),
            "actor": ((who - y) ** 2).sum(1),
        }

    bank = {key: metrics(*v) for key, v in forecasts.items()}
    if split == "strict":
        for key, p in models.items():
            bank[key]["while_alive"] = (p[:, 1] - ahead) ** 2
            if key in ("clock", "prox", "fresh"):
                bank[key]["loss"] = (p[:, 2] - dies) ** 2
    for ref, values in bank.items():
        if ref == "fresh":
            continue
        for q, base in values.items():
            take = held.copy()
            if q == "actor":
                take &= target
            if q in ("while_alive", "loss"):
                take &= survived
            if not take.any():
                continue
            delta = base[take] - bank["fresh"][q][take]
            rows.append(
                dict(
                    task=q,
                    scope="activation",
                    split=split,
                    model="fresh",
                    ref=ref,
                    n=take.sum(),
                    returns=target[take].sum(),
                    base=base[take].mean(),
                    score=bank["fresh"][q][take].mean(),
                    gain=delta.mean(),
                    **stats(z["frame"].iloc[idx[take]], delta),
                )
            )
            if split == "strict" and q in ("partner", "loss"):
                print(
                    q,
                    ref,
                    round(rows[-1]["base"], 6),
                    round(rows[-1]["score"], 6),
                    round(rows[-1]["series_low"], 6),
                    round(rows[-1]["series_high"], 6),
                    flush=True,
                )
    if split == "strict":
        for key in ("clock", "swap", "nested", "sound", "damage"):
            for tag, group in [("new", ~z["prior"][idx]), ("ongoing", z["prior"][idx]), ("late", at >= 64)]:
                take = group & held
                for task in ("return", "partner"):
                    a = bank[key][task][take]
                    b = bank["fresh"][task][take]
                    rows.append(
                        dict(
                            task=task,
                            scope=tag,
                            split=split,
                            model="fresh",
                            ref=key,
                            n=take.sum(),
                            returns=target[take].sum(),
                            base=a.mean(),
                            score=b.mean(),
                            gain=(a - b).mean(),
                            **stats(z["frame"].iloc[idx[take]], a - b),
                        )
                    )
    return idx, forecasts


def alerts(z, split, res, activated, rows):
    test, _, edge, conditional, helper = res
    idx, updates = activated
    r = z["risk"]
    a = z["enemy"]
    down = z["down"]
    reply = z["reply"]
    attacked = z["attacker"] >= 0
    confirmed = z["partner"] >= 0

    def evaluate(tag, key, subset, pred, contact, name):
        before = tag == "attack"
        tick = z["tick"][subset] + (0 if before else z["delay"][subset])
        roundid = z["r"][subset]
        valid = test[subset]
        yes = confirmed[subset]
        matched = (contact == z["attacker"][subset]) if before else np.ones(len(subset), bool)
        solved = matched & yes & ((name < 0) | (z["partner"][subset] == name))
        for low, high in zip(
            [0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5],
            [0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 1.01],
            strict=True,
        ):
            h = valid & (pred >= low) & (pred < high)
            if h.any() and split == "strict":
                rows.append(
                    dict(
                        task="calibration",
                        scope=tag,
                        split=split,
                        model=key,
                        threshold=low,
                        n=h.sum(),
                        hits=solved[h].sum(),
                        rate=solved[h].mean(),
                        forecast=pred[h].mean(),
                    )
                )
        choices = [0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30] if before else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        thresholds = [(q, "first") for q in choices if split == "strict" or q in (0.10, 0.20)]
        peak = np.zeros(z["r"].max() + 1)
        np.maximum.at(peak, roundid[valid], pred[valid])
        if split == "strict":
            thresholds.extend((np.sort(peak)[-size], f"volume{size}") for size in (100, 250))
        for level, mode in thresholds:
            if level <= 0:
                continue
            ix = np.flatnonzero(valid & (pred >= level))
            if not len(ix):
                continue
            order = ix[np.lexsort((subset[ix], -pred[ix], tick[ix], roundid[ix]))]
            q = order[np.unique(roundid[order], return_index=True)[1]]
            win = q[solved[q]]
            good = subset[win]
            e = subset[q]
            lead = (z["tick"][good] + reply[good] - tick[win]) / 64
            assert (lead > 0).all()
            rows.append(
                dict(
                    task=mode,
                    scope=tag,
                    split=split,
                    model=key,
                    threshold=level,
                    n=len(q),
                    events=attacked[e].sum(),
                    returns=yes[q].sum(),
                    hits=len(good),
                    forecast=pred[q].mean(),
                    rate=solved[q].mean(),
                    lead=np.median(lead) if len(lead) else np.nan,
                    second=(lead >= 1).sum(),
                    before_death=(reply[good] < down[good]).sum(),
                    after_death=(reply[good] > down[good]).sum(),
                    prior=z["prior"][good].sum(),
                    simul=z["simul"][good].sum(),
                    lost=(down[good] <= z["delay"][good] + 64).sum(),
                    killed=(z["revenge"][good] <= z["delay"][good] + 64).sum(),
                    wrong=(yes[q] & ~solved[q]).sum(),
                    missing=(~yes[q]).sum(),
                )
            )
            if split == "strict" and mode == "volume100":
                print(
                    "budget",
                    tag,
                    key,
                    len(good),
                    rows[-1]["second"],
                    round(pred[q].mean(), 3),
                    rows[-1]["before_death"],
                    rows[-1]["prior"],
                    flush=True,
                )
                if (before and key == "route") or (tag == "named" and key == "fresh"):
                    rank = q[np.argsort(-pred[q])]
                    masks = [
                        solved & (reply[subset] < down[subset]) & ~z["prior"][subset],
                        solved & (reply[subset] > down[subset]) & ~z["prior"][subset],
                        solved & (reply[subset] >= 64) & ~z["prior"][subset],
                        ~yes,
                    ]
                    for mask in masks:
                        for slot in rank[mask[rank]][:1]:
                            u = subset[slot]
                            print(
                                "example",
                                tag,
                                z["r"][u],
                                z["tick"][u],
                                z["i"][u],
                                z["j"][u],
                                contact[slot],
                                name[slot],
                                round(pred[slot], 5),
                                z["attacker"][u],
                                z["delay"][u],
                                z["partner"][u],
                                reply[u],
                                down[u],
                                flush=True,
                            )

    for key in ("near", "static", "route", "independent"):
        p = np.zeros_like(z["ok"], float)
        p[r, a] = edge * conditional[key]
        evaluate("attack", key, np.arange(len(test)), p.max(1), p.argmax(1), np.full(len(test), -1))
    for key in ("fresh", "frozen", "clock", "past", "swap", "nested"):
        pr, choice = updates[key]
        evaluate("activated", key, idx, pr, z["attacker"][idx], np.full(len(idx), -1))
        sel = z["lookup"][idx]
        who = z["allies"][sel, choice.argmax(1)]
        evaluate("named", key, idx, pr * choice.max(1), z["attacker"][idx], who)


def paired(z, split, res, activated, rows):
    # One alert at the same activated clock for each paired comparison.
    test, _, _, _, _ = res
    idx, pred = activated
    truth = z["partner"][idx] >= 0
    r = z["r"][idx]
    clock = z["tick"][idx] + z["delay"][idx]
    help_id = z["allies"][z["lookup"][idx]]

    def choice(key):
        p, h = pred[key]
        role = help_id[np.arange(len(idx)), h.argmax(1)]
        return p * h.max(1), truth & (z["partner"][idx] == role)

    confidence, correct = choice("nested")
    for scope, selected in (("all", test[idx]), ("new", test[idx] & ~z["prior"][idx])):
        for level in (0.15, 0.25):
            valid = np.flatnonzero(selected & (confidence >= level))
            order = valid[np.lexsort((idx[valid], -confidence[valid], clock[valid], r[valid]))]
            ix = order[np.unique(r[order], return_index=True)[1]]
            if not ix.size:
                continue
            for key in ("clock", "fresh", "frozen", "swap"):
                _, right = choice(key)
                delta = correct[ix].astype(float) - right[ix]
                win = idx[ix[correct[ix]]]
                rows.append(
                    dict(
                        task="matched",
                        scope=scope,
                        model="nested",
                        split=split,
                        ref=key,
                        threshold=level,
                        n=len(ix),
                        returns=truth[ix].sum(),
                        hits=correct[ix].sum(),
                        forecast=confidence[ix].mean(),
                        rate=correct[ix].mean(),
                        base=right[ix].mean(),
                        added=(delta > 0).sum(),
                        lost=(delta < 0).sum(),
                        gain=delta.mean(),
                        lead=np.median(z["reply"][win] - z["delay"][win]) / 64 if len(win) else np.nan,
                        **stats(z["frame"].iloc[idx[ix]], delta),
                    )
                )
        pr, name = pred["nested"]
        match = truth[:, None] & (help_id == z["partner"][idx, None])

        def loss(p, h, match=match):
            return (p - truth) ** 2 + ((p[:, None] * h - match) ** 2).sum(1)

        score = loss(pr, name)[selected]
        for ref in ("clock", "frozen", "swap", "fresh"):
            base = loss(*pred[ref])[selected]
            delta = base - score
            rows.append(
                dict(
                    task="named_nested",
                    scope=scope,
                    model="nested",
                    split=split,
                    ref=ref,
                    n=selected.sum(),
                    returns=truth[selected].sum(),
                    score=score.mean(),
                    base=base.mean(),
                    gain=delta.mean(),
                    **stats(z["frame"].iloc[idx[selected]], delta),
                )
            )


def summary(z, split, test, rows):
    hit = z["attacker"] >= 0
    yes = z["partner"] >= 0
    first = z["delay"]
    death = z["down"]
    reply = z["reply"]
    for label, mask in [
        ("full", test),
        ("late", first >= 64),
        ("prior", z["prior"]),
        ("clean", ~z["prior"]),
        ("fatal", first == death),
        ("live", first < death),
    ]:
        sel = test if label == "full" else test & hit & mask
        take = sel & yes
        if not sel.any():
            continue
        rows.append(
            dict(
                task="summary",
                scope=label,
                split=split,
                n=sel.sum(),
                events=(sel & hit).sum(),
                ties=z["tie"][sel].sum(),
                returns=take.sum(),
                prior=z["prior"][take].sum(),
                simul=z["simul"][take].sum(),
                before_death=(death[take] > reply[take]).sum(),
                after_death=(death[take] < reply[take]).sum(),
                lost=(death[take] <= first[take] + 64).sum(),
                killed=(z["revenge"][take] <= first[take] + 64).sum(),
                lead=np.median(reply[take] - first[take]) / 64 if take.any() else np.nan,
            )
        )


def main():
    z = samples()
    labels(z)
    aux = build(z, traces(z))
    rows = []
    for split in z["train"]:
        res = fit(z, aux, split)
        score(z, split, res, rows)
        cuts = activation(z, split, res, rows)
        alerts(z, split, res, cuts, rows)
        paired(z, split, res, cuts, rows)
        summary(z, split, res[0], rows)
    pd.DataFrame(rows).to_csv(OUT / "dahliacue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
