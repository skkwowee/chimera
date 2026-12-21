"""Which of the nine survivors dies next, immediately after the opening kill?

Development only, one forecast at each exactgrid first unique firearm kill.
All features freeze on the death tick. Keep short rounds. The target is the
unique next enemy-caused death within 192 ticks, or a tenth class for ties,
other causes and no further death. Separate win labels refer to the side
that won the opener. Cross-fit excluding each test map, both teams and event.

Project XY motion from the previous 16 ticks, capped at 62.5 units per
quarter second. Stop a player at the preceding endpoint if the eye or torso
path is obstructed. Recast head/torso lines with the opening smoke field.
These are opportunities, not legal trajectories or proof of perception.
Angles normally freeze at cutoff. The turn probe carries a damped capped
angular change. Rotate motion among living teammates as an identity control.

Fan averages four hypothetical directions (forward, reverse, both lateral)
for each focal player and then for each rival, keeping the other side still.
Peer shifts that summary to the next living teammate. Corner is a blocked
snapshot with any fan ray, far a blocked snapshot with no fan ray.
Two-stage models separate ticks 1..32 and 33..192, never filtering test
inputs. Brier gains are reference minus model, resampling whole series at
fixed predictions. Contribution rows are outcome-defined, not prediction
subsets. Correct and late_correct count the top survivor pick, even if
the no-event probability is higher. Late requires >32 ticks of lead.
All analyses are exploratory with shared development labels.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from cascadehelp16 import categorical, entrants, events, scene
from competition16 import degrees
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from startcover16 import bootstrap, clouds, obscured

NAMES = ["hold", "forward", "reverse", "wrong", "t_only", "ct_only"] + [f"fan{k}" for k in range(8)]


def project(d, z):
    file = OUT / "volleyrace-local.npz"
    if file.exists():
        with np.load(file) as m:
            for k in ["r", "tick"]:
                np.testing.assert_array_equal(m[k], z[k])
            if "precision" in m and np.array_equal(m["names"], NAMES):
                return m["delta"], m["lines"]
    r = z["r"]
    snap = d.iloc[r].assign(seconds=z["clock"]).reset_index(drop=True)
    fog = clouds(snap)
    a, b = np.searchsorted(z["offsets"], [-16, 0])
    prev = z["x"][:, a]
    x = z["x"][:, b]
    live = x[:, :, 5] > 0
    assert (prev[:, :, 5] > 0).all() and (live.sum(1) == 9).all()
    velocity = x[:, :, :3] - prev[:, :, :3]
    velocity[..., 2] = 0
    velocity /= np.maximum(1, np.linalg.norm(velocity, axis=2, keepdims=True) / 62.5)
    ts = np.arange(10) < 5
    wrong = velocity.copy()
    for side in (ts, ~ts):
        for n in (4, 5):
            rows = np.flatnonzero((live & side).sum(1) == n)
            a, i = np.where(live[rows] & side)
            wrong[rows[a], i] = velocity[rows[a], np.roll(i.reshape(-1, n), 1, axis=1).ravel()]
    yaw = np.deg2rad(x[..., 3])
    fan = []
    for half in [ts, ~ts]:
        for theta in [yaw + np.pi / 2, yaw - np.pi / 2, yaw, yaw + np.pi]:
            shift = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=2)
            fan.append(62.5 * half[:, None] * shift)
    paths = np.stack(
        [0 * velocity, velocity, -velocity, wrong, velocity * ts[:, None], velocity * (~ts[:, None]), *fan]
    ).astype("f")
    paths *= live[None, :, :, None]
    delta = np.zeros((len(NAMES), 2, *velocity.shape), dtype="f")
    lines = np.zeros((*delta.shape[:-1], 10), bool)
    eye = x[:, :, :3].copy()
    torso = eye.copy()
    eye[..., 2] += 64 - 18 * x[:, :, 11]
    torso[..., 2] += 45 - 14 * x[:, :, 11]
    rivalry = ts[None, :] != ts[:, None]
    for name, ix in snap.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        world = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(world, tri)
        rows, i, j = np.where(live[ix, :, None] & live[ix, None, :] & rivalry)
        m = ix[rows]
        for k, path in enumerate(paths):
            local, actor = np.where(np.linalg.norm(path[ix], axis=2) > 0.01)
            s = ix[local]
            for step in range(2):
                if len(s):
                    move = (step + 1) * path[s, actor]
                    ok = clear(world, eye[s, actor], eye[s, actor] + move) & clear(
                        world, torso[s, actor], torso[s, actor] + move
                    )
                    if step:
                        ok &= (delta[k, 0, s, actor] == path[s, actor]).all(1)
                        delta[k, 1, s, actor] = delta[k, 0, s, actor]
                    delta[k, step, s[ok], actor[ok]] = move[ok]
                start = eye[m, i] + delta[k, step, m, i]
                end = torso[m, j] + delta[k, step, m, j]
                vis = clear(world, start, end) | clear(world, start, eye[m, j] + delta[k, step, m, j])
                q = np.flatnonzero(vis)
                vis[q] &= ~obscured(fog, m[q], start[q], end[q])
                lines[k, step, m, i, j] = vis
        del mesh, world, tri
    assert (np.linalg.norm(delta[6:, 1], axis=3) > 100).sum() > 0
    np.savez_compressed(file, r=r, tick=z["tick"], names=NAMES, precision=1, delta=delta, lines=lines)
    return delta, lines


def read():
    d = development()[0]
    with np.load(OUT / "exactgrid-local.npz") as m:
        z = dict(m)
    x, angle, visible, _, valid = scene(d, z)
    assert valid.all()
    delta, lines = project(d, z)
    opposing = np.arange(10)[:, None] // 5 != np.arange(10)[None, :] // 5
    np.testing.assert_array_equal(lines[0, 0], visible[:, 2] & opposing)
    first, _, shots, hurt, fatal = events(z)
    a, i = np.where(x[:, 2, :, 5] > 0)
    slot, state, index, y, _ = entrants(x, angle, visible, z, shots, hurt, first, fatal, a, i)
    np.testing.assert_array_equal(index, np.arange(len(a)))
    assert (slot == a).all()
    return d, z, x, a, i, state, y, delta, lines


def segment(z, now, a, i, delta, lines, turn=False, swap=False):
    """Per-player strongest exposure and opportunity, plus two-player support."""
    old = z["x"][:, np.searchsorted(z["offsets"], -8)]
    steering = now[:, :, 3:5] - old[:, :, 3:5]
    steering[:, :, 0] = (steering[:, :, 0] + 180) % 360 - 180
    steering = np.clip(steering, [-10, -6], [10, 6])
    if swap:
        steering = old[:, :, 3:5] - now[:, :, 3:5]
    features = []
    ally = np.arange(10)[None, :] // 5 == i[:, None] // 5
    others = ally & (np.arange(10)[None, :] != i[:, None]) & (now[a, :, 5] > 0)
    ready = (now[:, :, 14] <= 0) & (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    for m in range(2):
        pos = now.copy()
        pos[:, :, :3] += delta[m]
        if turn or swap:
            pos[:, :, 3:5] += steering
            pos[:, :, 4] = np.clip(pos[:, :, 4], -89, 89)
        aim = np.exp(-degrees(pos) / 18)
        proximity = np.exp(-np.linalg.norm(pos[:, :, None, :3] - pos[:, None, :, :3], axis=3) / 900)
        line = lines[m]
        attack = line * proximity * (0.18 + 0.82 * aim)
        danger = attack * ready[:, :, None]
        incoming = danger[a, :, i]
        outgoing = danger[a, i, :]
        support = (danger[a] * others[:, :, None]).max(1)
        features.append(
            np.c_[
                line[a, :, i].any(1),
                line[a, i, :].any(1),
                attack[a, :, i].max(1),
                attack[a, i, :].max(1),
                incoming.max(1),
                outgoing.max(1),
                incoming.sum(1),
                outgoing.sum(1),
                (incoming * outgoing).max(1),
                (incoming * support).max(1),
            ]
        )
    return np.column_stack(features)


def design(z, x, a, i, state, delta, lines):
    now = x[:, 2]
    # Isolate direction of travel from speed, readiness and own aim history.
    p = z["x"][:, np.searchsorted(z["offsets"], -16)]
    motion = np.linalg.norm((now - p)[:, :, :2], axis=2).clip(max=62.5) / 62.5
    rival = (i[:, None] // 5 != np.arange(10)[None, :] // 5) & (now[a, :, 5] > 0)
    nearest = np.where(rival, np.linalg.norm(now[a, :, :3] - now[a, i, None, :3], axis=2), np.inf).argmin(1)
    current = segment(z, now, a, i, delta[0], lines[0])[:, :10]
    base = np.c_[state, motion[a, i], motion[a, nearest], current]
    pieces = {name: segment(z, now, a, i, delta[k], lines[k]) for k, name in enumerate(NAMES[1:6], 1)}
    pieces["turn"] = segment(z, now, a, i, delta[1], lines[1], turn=True)
    pieces["lag"] = segment(z, now, a, i, delta[1], lines[1], swap=True)
    pieces["fixed"] = segment(z, now, a, i, delta[1], lines[0])
    pieces["rays"] = segment(z, now, a, i, delta[0], lines[1])
    use = (i < 5)[:, None]
    pieces["own"] = np.where(use, pieces["t_only"], pieces["ct_only"])
    pieces["enemy"] = np.where(use, pieces["ct_only"], pieces["t_only"])
    del pieces["t_only"], pieces["ct_only"]
    # For each focal candidate, move either this player or their rival.
    # The opposing side stays still. The mean over four headings probes
    # exposure without claiming anyone actually chose that path.
    fan = np.stack([segment(z, now, a, i, delta[k], lines[k]) for k in range(6, 14)])
    own = np.where(use, fan[:4], fan[4:])
    other = np.where(use, fan[4:], fan[:4])
    pieces["fan"] = (own + other).mean(0) / 2
    pieces["lateral"] = (own[:2] + other[:2]).mean(0) / 2
    pieces["options"] = np.c_[own.mean(0), other.mean(0)]
    # Break only the link to each survivor without changing the opening
    # side's aggregate picture of available engagements.
    order = np.arange(len(a)).reshape(-1, 9)
    moved = np.empty(len(a), int)
    for team in (True, False):
        half = (i < 5).reshape(-1, 9) == team
        for size in (4, 5):
            subset = (half.sum(1) == size)[:, None] & half
            u = order[subset].reshape(-1, size)
            moved[u] = np.roll(u, 1, axis=1)
    assert (a[moved] == a).all() and (i[moved] // 5 == i // 5).all() and (i[moved] != i).all()
    pieces["peer"] = pieces["fan"][moved]
    pieces["fan_forward"] = np.c_[pieces["fan"], pieces["forward"]]
    signal, fake = cues(z, now, a, i, lines, moved)
    pieces["signal"] = np.c_[pieces["fan"], signal]
    pieces["fake"] = np.c_[pieces["fan"], fake]
    pieces["shot"] = np.c_[pieces["fan"], signal[:, :6]]
    pieces["step"] = np.c_[pieces["fan"], signal[:, 6:]]
    return dict(state=state, base=base, **{key: np.c_[base, val] for key, val in pieces.items()})


def loss9(q, y):
    return ((q - y) ** 2).sum(1) + (q.sum(1) - y.sum(1)) ** 2


def race(d, z, a, y, forms):
    truth = y.reshape(-1, 9)
    out = {}
    for name, f in forms.items():
        q = categorical(d, z["r"], a, f, y)
        print(name, loss9(q, truth).mean(), q.sum(1).mean(), flush=True)
        out[name] = q
    return out


def timing(z):
    # Labels only, never used to filter the held predictions.
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    r = z["r"]
    delay = np.full(len(r), 999)
    for k, row in enumerate(r):
        lo, hi = np.searchsorted(log[:, 0], [row, row + 1])
        t = log[lo:hi, 1] - z["tick"][k]
        delay[k] = t[(t > 0) & (log[lo:hi, 5] == 1)].min(initial=999)
    return delay


def later(d, r, slot, x, y, eligible):
    """Same direct model as cascadehelp16, fitted only on training rounds
    without an early qualifying outcome. Score all test rounds."""
    from scipy.optimize import minimize

    n = len(load_forecasts()[0])
    out = np.full(len(slot), np.nan)
    for tr, te in partners(d, r, n, "both", True):
        tr = tr & eligible
        train = x[tr[slot]].astype(float)
        z = y[tr[slot]].astype(float)

        def loss(w, train=train, z=z):
            linear = train @ w[:-1] + w[-1]
            odds = np.exp(linear.reshape(-1, 9))
            norm = 1 + odds.sum(1)
            delta = (odds / norm[:, None]).ravel() - z
            value = np.log(norm).sum() - linear @ z + 2 * (w[:-1] @ w[:-1])
            return value, np.r_[train.T @ delta + 4 * w[:-1], delta.sum()]

        fit = minimize(
            loss, np.zeros(x.shape[1] + 1), method="L-BFGS-B", jac=True, options=dict(ftol=1e-8, maxiter=180, maxcor=20)
        )
        assert fit.success, fit.message
        test = te[slot]
        odds = np.exp((x[test] @ fit.x[:-1] + fit.x[-1]).reshape(-1, 9))
        out[test] = (odds / (1 + odds.sum(1, keepdims=True))).ravel()

    assert np.isfinite(out).all()
    return out.reshape(-1, 9)


def stages(d, z, a, y, forms, delay):
    truth = y.reshape(-1, 9)
    soon = (delay <= 32) & truth.any(1)
    early = {}
    joint = {}
    for name in ("base", "fan"):
        early[name] = categorical(d, z["r"], a, forms[name], y & soon[a])
        conditional = later(d, z["r"], a, forms[name], y, ~soon)
        joint["two_" + name] = early[name] + conditional * (1 - early[name].sum(1, keepdims=True))
    return early, joint


def expand(z, x, i, forms):
    # Opening team vs defenders of the lost player, in opening-winner coordinates.
    k = z["killer"]
    n = len(k)
    sides = i.reshape(-1, 9) // 5 == k[:, None] // 5
    a = np.arange(n)
    live = x[:, :, 5] > 0
    squad = np.arange(10)[None, :] // 5 == k[:, None] // 5
    buy = np.load(OUT / "freezebuy-local.npy")[z["r"], 0]

    def diff(v):
        return (v * live * np.where(squad, 1, -1)).sum(1)

    hp, arm, gear = x[:, :, 5:8].transpose(2, 0, 1)
    economy = np.c_[
        k < 5,
        z["clock"],
        x[:, :, 13].max(1),
        diff(hp),
        diff(arm),
        diff(gear),
        diff(gear >= 3500),
        diff(buy[:, :, 12]),
        diff(buy[:, :, 13:16].any(2)),
        hp[a, k],
        gear[a, k],
    ]

    def pool(f):
        values = f.reshape(n, 9, -1)
        good = values[sides].reshape(n, 5, -1)
        bad = values[~sides].reshape(n, 4, -1)
        return np.c_[good.max(1) - bad.max(1), good.mean(1) - bad.mean(1), values.max(1)]

    direct = dict(economy=economy)
    for name in ("base", "fan", "forward"):
        direct[name] = np.c_[economy, pool(forms[name])]
    return direct, sides


def integrate(d, z, x, i, forms, y, pred):
    r = z["r"]
    n = len(load_forecasts()[0])
    group = z["killer"] // 5
    direct, sides = expand(z, x, i, forms)
    win = (d.win.to_numpy()[r] == (group == 0)).astype(float)
    which = i.reshape(-1, 9)
    side = np.where(sides, -1.0, 1.0)
    idx = np.arange(len(r))[:, None]
    # Conditional scenario representation constructed for every survivor.
    # No-death has zero shift. Both training and held options use only
    # current poses for each participant; actual next labels select training
    # options only. Use all ten predicted probabilities at inference.
    roles = np.stack(
        [
            side * 4,
            side * (which == z["killer"][:, None]) * 2,
            side * x[idx, which, 5] / 100,
            side * x[idx, which, 7] / 5000,
            np.ones_like(side),
        ],
        axis=2,
    )
    obs = (roles * y.reshape(-1, 9, 1)).sum(1)
    out = {}
    for name, f in direct.items():
        raw = np.full(len(r), np.nan)
        impacts = np.full((len(r), 10), np.nan)
        for train, test in partners(d, r, n, "both", True):
            sc = StandardScaler().fit(f[train])
            tr, te = sc.transform(f[train]), sc.transform(f[test])
            # Keep economy shrinkage fixed, regularize large pooled context more heavily.
            c = 0.006
            tr[:, 11:] *= 0.1
            te[:, 11:] *= 0.1

            def fit(values, extra, c=c):
                model = LogisticRegression(C=c, solver="lbfgs", max_iter=300)
                model.fit(values, extra)
                assert model.n_iter_.max() < 300
                return model

            raw[test] = fit(tr, win[train]).predict_proba(te)[:, 1]
            # Use fixed scenario scaling, independent of direct feature count.
            scale = np.sqrt(0.012 / c)
            model = fit(np.c_[tr, obs[train] * scale], win[train])
            beta = model.coef_[0]
            root = te @ beta[:-5] + model.intercept_[0]
            impacts[test, 9] = expit(root)
            impacts[test, :9] = expit(root[:, None] + roles[test] @ (beta[-5:] * scale))
        assert np.isfinite(raw).all() and np.isfinite(impacts).all()
        out[name] = raw
        if name == "forward":
            continue
        for key in ("base", "forward", "fan", "peer", "two_fan"):
            p = pred[key]
            out[name + "_" + key] = (impacts[:, :9] * p).sum(1) + impacts[:, 9] * (1 - p.sum(1))
    return win, out


def cues(z, now, a, i, lines, moved):
    """One possible temporal ordering. Gun or step messages in ticks
    -32..-17, then orientation change and braking over ticks -16..0.
    No source radius or receipt assumed. Missing step streams count as
    no detected event. A wrong emitter inherits another living ally's cue.
    """
    with np.load(OUT / "popfire-local.npz") as m:
        log = m["events"]
    signals = np.zeros((len(now), 10, 2), bool)
    for t, r in enumerate(z["r"]):
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, tick, emitter, _, gun, kind, _ = log[lo:hi].T
        when = tick - z["tick"][t]
        use = (emitter >= 0) & (when >= -32) & (when < -16)
        for k, flag in enumerate([(kind == 2) & (gun > 0), kind == 3]):
            signals[t, emitter[use & flag], k] = True
    fake = signals.copy()
    fake[a, i] = signals[a, i[moved]]
    old, mid = z["x"][:, np.searchsorted(z["offsets"], [-32, -16])].transpose(1, 0, 2, 3)
    # Keep positions fixed at the start of the possible response.
    proto = mid.copy()
    proto[:, :, 3:5] = now[:, :, 3:5]
    gain = np.exp(-degrees(proto) / 20) - np.exp(-degrees(mid) / 20)

    def move(x, y):
        return np.linalg.norm(x[:, :, :2] - y[:, :, :2], axis=2).clip(max=62.5) / 62.5

    brake = move(mid, old) - move(now, mid)
    nearby = lines[6:].any((0, 1)) & ~lines[0, 0]
    block = nearby | nearby.transpose(0, 2, 1)

    def response(sound):
        link = block & sound[:, None, :]
        turn = (link * gain).sum(2)
        return np.c_[
            sound[a, i],
            link[a, i].sum(1),
            turn[a, i],
            brake[a, i] * link[a, i].any(1),
            link[a, :, i].sum(1),
            (link[a, :, i] * gain[a, :, i]).sum(1),
        ]

    return np.c_[response(signals[:, :, 0]), response(signals[:, :, 1])], np.c_[
        response(fake[:, :, 0]), response(fake[:, :, 1])
    ]


def factor(p, side):
    total = p.sum(1, keepdims=True)
    left = np.sum(p * side, axis=1, keepdims=True)
    right = np.sum(p * ~side, axis=1, keepdims=True)
    mass = np.where(side, left, right)
    return total, mass / total, p / mass


def decomposition(series, p, q, side, y):
    """Average over replacement orders for event occurrence, losing side
    conditional on event and individual conditional on losing side."""
    from itertools import permutations

    left = factor(p, side)
    right = factor(q, side)
    change = np.zeros((3, len(p)))
    for order in permutations(range(3)):
        updated = list(left)
        previous = loss9(p, y)
        for j in order:
            updated[j] = right[j]
            current = loss9(updated[0] * updated[1] * updated[2], y)
            change[j] += (previous - current) / 6
            previous = current
    np.testing.assert_allclose(change.sum(0), loss9(p, y) - loss9(q, y), atol=1e-10)
    compare = bootstrap(series)
    for key, t in zip(["event", "side", "identity"], change, strict=True):
        yield dict(task="decomposition", scope="all", model=key, ref="base", n=len(p), events=y.sum(), **compare(t))


def evaluate(d, z, a, i, y, lines, pred, early, delay, win, out):
    r = z["r"]
    n = len(load_forecasts()[0])
    series = d.series.to_numpy()[r]
    truth = y.reshape(-1, 9)
    happened = truth.any(1)
    soon = delay <= 32
    current = lines[0, 0].any((1, 2))
    fan = lines[6:].any((0, 1, 3, 4))
    scopes = dict(
        all=r >= 0,
        core=r < n,
        extra=r >= n,
        hidden=~current,
        contact=current,
        corner=~current & fan,
        far=~current & ~fan,
    )
    side = i.reshape(-1, 9) // 5 == z["killer"][:, None] // 5
    yield from decomposition(series, pred["base"], pred["fan"], side, truth)
    yield from calls(series, truth, pred, delay, scopes)
    for scope, use in scopes.items():
        compare = bootstrap(series[use])

        def metrics(task, ref, key, loss, baseline, v, events, use=use, scope=scope, compare=compare):
            return dict(
                task=task,
                scope=scope,
                ref=ref,
                model=key,
                n=use.sum(),
                events=events[use].sum(),
                rate=events[use].mean(),
                mean=v[use].mean(),
                brier=loss[use].mean(),
                **compare((baseline - loss)[use]),
            )

        for key, p in pred.items():
            if scope != "all" and key not in ("base", "forward", "fan", "two_fan", "peer"):
                continue
            q = pred["base"]
            row = metrics("panel", "base", key, loss9(p, truth), loss9(q, truth), p.sum(1), happened)
            pick = np.arange(len(r)), p.argmax(1)
            row.update(
                correct=truth[pick][use].sum(),
                late_correct=(truth[pick] & ~soon & use).sum(),
                changed=((p.argmax(1) != q.argmax(1)) & use).sum(),
            )
            yield row
            if key in ("base", "forward", "fan", "peer", "two_fan"):
                yield metrics(
                    "any", "base", key, (p.sum(1) - happened) ** 2, (q.sum(1) - happened) ** 2, p.sum(1), happened
                )
                t = i.reshape(-1, 9) // 5 == z["killer"][:, None] // 5
                who = (truth * t).sum(1)
                prob = (p * t).sum(1)
                yield metrics("opening_loss", "base", key, (prob - who) ** 2, ((q * t).sum(1) - who) ** 2, prob, who)
        for key, reference in [("signal", "fan"), ("signal", "fake"), ("shot", "fan"), ("step", "fan")]:
            p, q = pred[key], pred[reference]
            yield metrics("cue", reference, key, loss9(p, truth), loss9(q, truth), p.sum(1), happened)
        for key in ("base", "fan"):
            target = truth & soon[:, None]
            yield metrics(
                "early",
                "base",
                key,
                loss9(early[key], target),
                loss9(early["base"], target),
                early[key].sum(1),
                target.any(1),
            )
        for name, p in out.items():
            if scope != "all" and name not in ["economy", "economy_fan", "base", "fan", "fan_fan"]:
                continue
            base = name.split("_")[0] if "_" in name else "economy"
            yield metrics("win", base, name, (p - win) ** 2, (out[base] - win) ** 2, p, win)
        for key in ("peer", "forward", "options", "two_fan", "state"):
            p, q = pred["fan"], pred[key]
            yield metrics("specific", key, "fan", loss9(p, truth), loss9(q, truth), p.sum(1), happened)
        for key, base in (
            ("economy_fan", "economy_base"),
            ("fan_fan", "economy"),
            ("fan_fan", "fan_base"),
            ("fan", "base"),
            ("base_fan", "base_base"),
        ):
            yield metrics("win_check", base, key, (out[key] - win) ** 2, (out[base] - win) ** 2, out[key], win)
    # Future outcomes explain loss contributions; never select forecasts by them.
    for key in ["fan", "forward", "two_fan"]:
        effect = loss9(pred["base"], truth) - loss9(pred[key], truth)
        compare = bootstrap(series)
        for scope, m in dict(
            early=happened & soon, medium=happened & ~soon & (delay <= 64), late=happened & (delay > 64), none=~happened
        ).items():
            yield dict(
                task="contribution",
                scope=scope,
                model=key,
                ref="base",
                n=len(r),
                events=m.sum(),
                rate=m.mean(),
                mean=effect[m].mean(),
                **compare(effect * m),
            )


def calls(series, truth, pred, delay, scope):
    """One forecast per opening. Keep all incorrect and absent deaths.
    The control uses its own most likely player at the same instant."""
    row = np.arange(len(series))
    base = truth[row, pred["base"].argmax(1)]
    for name in ("base", "fan", "signal"):
        p = pred[name]
        best = p.max(1)
        hit = truth[row, p.argmax(1)]
        for label, eligible in dict(all=scope["all"], corner=scope["corner"]).items():
            for cut in (0.2, 0.35, 0.5):
                take = eligible & (best >= cut)
                if not take.any():
                    continue
                compare = bootstrap(series[take])
                yield dict(
                    task="alert",
                    scope=label,
                    model=name,
                    ref="base",
                    cut=cut,
                    n=take.sum(),
                    events=truth[take].sum(),
                    correct=hit[take].sum(),
                    reference=base[take].sum(),
                    rate=hit[take].mean(),
                    mean=best[take].mean(),
                    coverage=take.sum() / eligible.sum(),
                    late_correct=(take & hit & (delay > 32)).sum(),
                    second=(take & hit & (delay >= 64)).sum(),
                    **compare(hit[take].astype(int) - base[take]),
                )


def main():
    d, z, x, a, i, state, y, delta, lines = read()
    forms = design(z, x, a, i, state, delta, lines)
    pred = race(d, z, a, y, forms)
    delay = timing(z)
    early, joint = stages(d, z, a, y, forms, delay)
    pred.update(joint)
    assert all((p >= 0).all() and (p.sum(1) <= 1 + 1e-7).all() for p in pred.values())
    win, out = integrate(d, z, x[:, 2], i, forms, y, pred)
    report = pd.DataFrame(evaluate(d, z, a, i, y, lines, pred, early, delay, win, out))
    report.round(9).to_csv(OUT / "volleyrace.csv", index=False)
    print(
        report.query("scope=='all' and task in ['panel','win','specific']")[
            ["task", "model", "ref", "brier", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
