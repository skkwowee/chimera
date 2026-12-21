"""Who lands the next firearm hit after a teammate falls?

Condition the *training* direction fit on an observed, unique first
killer-helper exchange in ticks 1..128 after the opening. Forecast each
pair before any such contact. Multiply the same held helper probabilities
from volleyreact16 by each proposed direction split, preserving probability
of a fight, each name and no fight. Score conditional direction and the
prospective three outcomes helper first / killer first / no unique exchange.
No intervening death or killer-helper hit is allowed before an update.
Keep rapid replies in tick-zero forecasts; no future survival filters.

The killer's gunfire and step cues exclude tick 0. Current covers -32..-1,
prior covers -64..-33. Steps are emissions, never proof of hearing. Velocity
comes from 16-tick horizontal displacement, not keys, acceleration or true
weapon accuracy. Dynamic geometry is a spectator estimate. Fit excluding
both test teams, event and map. Series bootstrap conditions on fixed fits.
"""

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from exactbridge16 import partners
from fusehunt16 import fit
from history16 import OUT, development, load_forecasts
from rotateroute16 import bootstrap
from scipy.special import expit
from volleyreact16 import inputs, load, norm


def cues(z):
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    result = np.zeros((len(z["r"]), 2, 10, 2), bool)
    for q, key in enumerate(z["r"]):
        u, v = np.searchsorted(events[:, 0], [key, key + 1])
        _, t, a, b, gun, kind, dmg = events[u:v].T
        lag = z["tick"][q] - t
        for j, signal in enumerate(((kind == 2) & (gun == 1), kind == 3)):
            use = signal & (lag >= 1) & (lag <= 64) & (a >= 0)
            result[q, (lag[use] - 1) // 32, a[use], j] = True
    return result


def features(t, z, o, bank, rays, moves):
    idx = t["g"]
    q = np.arange(len(idx))[:, None]
    j = o["helpers"][idx]
    k = np.broadcast_to(t["k"][:, None], j.shape)
    slots = np.stack([j, k], 2)
    p = q[:, :, None]
    history = cues(z)
    now = t["now"][p, slots]
    past = t["past"][p, slots]
    lagged = z["x"][idx[:, None, None], np.searchsorted(z["offsets"], -16), slots]
    start = z["x"][idx[:, None, None], np.searchsorted(z["offsets"], 0), slots]
    prev = z["x"][idx[:, None, None], np.searchsorted(z["offsets"], -32), slots]
    assert (prev[..., 5] > 0).all() and (lagged[..., 5] > 0).all()
    fired = history[idx, 0, t["k"], 0]
    foot = history[idx, 0, t["k"], 1]
    old_fire = history[idx, 1, t["k"], 0]
    old_step = history[idx, 1, t["k"], 1]
    helper = history[idx[:, None], 0, j]
    ray = t["wall"][p, slots, slots[:, :, ::-1]] & ~t["smoke"][p, slots, slots[:, :, ::-1]]
    view = t["angle"][p, slots, slots[:, :, ::-1]]
    aim = np.exp(-view / 16)
    dist = norm(now[:, :, 1, :3] - now[:, :, 0, :3])
    reach = np.exp(-dist / 700)
    recent = np.log1p(t["cues"][p, 0, slots])

    def diff(u):
        return u[:, :, 0].astype(float) - u[:, :, 1]

    def stack(*args):
        return np.stack(np.broadcast_arrays(*args), axis=2)

    def join(*args):
        return np.concatenate(args, axis=2)

    context = stack(
        j < 5,
        reach,
        diff(now[..., 5]) / 100,
        diff(now[..., 7]) / 5000,
        diff(now[..., 8] > 0),
        diff(now[..., 9]),
        diff(now[..., 10]),
        diff(t["flash"][p, slots]),
        diff(ray),
        ray.any(2),
        diff(recent[..., 0]),
        diff(recent[..., 1]),
        diff(recent[..., 2]),
        diff(recent[..., 3]),
        fired[:, None],
        foot[:, None],
        helper[..., 0],
        helper[..., 1],
    )
    # Preserve same positions while substituting opening orientations.
    delta = now[:, :, ::-1, :2] - now[..., :2]
    unit = delta / norm(delta)[..., None].clip(min=1)

    def heading(x):
        ang = np.deg2rad(x[..., 3])
        return np.stack([np.cos(ang), np.sin(ang)], -1)

    align = (heading(now) * unit).sum(-1)
    initial = (heading(start) * unit).sum(-1)
    face = stack(
        diff(aim),
        diff(aim * ray),
        diff(align),
        diff(aim) * reach,
        diff((view < 10) & (now[..., 8] > 0) & (now[..., 9] == 0)),
    )
    state = join(context, face)

    def features_of_motion(u, v):
        vel = (u[..., :2] - v[..., :2]) / 62.5
        speed = norm(vel).clip(0, 1)
        toward = (vel * unit).sum(-1)
        side = abs(vel[..., 0] * unit[..., 1] - vel[..., 1] * unit[..., 0])
        return speed, stack(diff(speed), diff(side), diff(toward), diff((speed < 0.3) * aim), diff(side * aim))

    speed, motion = features_of_motion(now, past)
    opening, old_motion = features_of_motion(start, lagged)
    preceding, before_motion = features_of_motion(lagged, prev)
    # At opening, use the quarter second ending -16 as the stale comparison.
    at_zero = t["age"] == 0
    ref = np.where(at_zero[:, None, None], preceding, opening)
    stale = np.where(at_zero[:, None, None], before_motion, old_motion)
    brake = (ref >= 0.50) & (speed < 0.30)
    launch = (ref < 0.30) & (speed >= 0.50)
    change = stack(diff(ref - speed), diff(brake), diff(launch), diff(brake * aim), diff(align - initial))

    # Openings if one participant moves vs both. Compare controls at
    # identical landmark geometry with new or substituted velocities.
    def path(grid):
        possible = grid.any(2)
        bias = diff(possible)
        return stack(bias, diff(grid[:, :, 0]), possible[:, :, 2], diff(aim) * possible.any(2), bias * reach)

    flow = path(bank[:, :, 0, 0])
    oldflow = path(bank[:, :, 1, 1])
    # Wrong-helper control substitutes only the directional increment.
    baseline = join(state, stale, oldflow)

    def action(move, lines):
        return join(state, move, lines)

    def interact(flags):
        small = join(change[:, :, [0, 4]], flow[:, :, :1] - oldflow[:, :, :1])
        return join(*[small * f[:, None, None] for f in flags])

    actual = action(motion, flow)
    new = join(actual, change)
    specs = dict(
        context=context,
        state=state,
        stale=baseline,
        actual=actual,
        form=join(state, motion),
        rays=join(state, flow),
        reverse=action(motion, path(rays[:, :, 1])),
        peer=action(motion, path(rays[:, :, 2])),
        change=new,
        wrong=join(actual, np.roll(change, 1, axis=1)),
        cue=join(new, interact((fired, foot))),
        prior=join(new, interact((old_fire, old_step))),
    )
    # Freeze the current 3-D aim on a projected horizontal encounter.
    # Compare both movers to substituting the earlier velocity interval.
    # A head or chest miss proxy is not a simulated shot.
    yaw, pitch = np.deg2rad(now[..., 3]), np.deg2rad(now[..., 4])
    vector = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 3)
    origin = now[..., :3].copy()
    origin[..., 2] += 64 - 18 * now[..., 11]

    def alignment(shift):
        p = origin.copy()
        p[..., :2] += shift
        direction = p[:, :, ::-1] - p

        def score(offset):
            gap = direction.copy()
            gap[..., 2] -= offset
            dot = (gap * vector).sum(3)
            miss = norm(gap - dot[..., None] * vector)
            return np.exp(-miss / 16) * (dot > 0)

        return np.maximum(score(0), score(19))

    current = alignment(0)
    fine = join(state, stack(diff(current), diff(current * ray), diff(current * (now[..., 8] > 0))))

    def arrival(u, v):
        proj = moves[p, slots, np.array([u, v])]
        contact = bank[:, :, u, v, :, :]
        close = alignment(proj[:, :, :, 0, :])
        later = alignment(proj[:, :, :, 1, :])
        # Both participants move. Project each actor into the other's reticle.
        clear = contact[:, :, :2, 2]
        value = stack(diff(close), diff(later), diff(close) * clear[:, :, 0], diff(later) * clear[:, :, 1])
        return join(fine, value)

    specs["fine"] = fine
    specs["tracking"] = arrival(0, 0)
    specs["old_track"] = arrival(1, 1)
    specs["helper"] = arrival(0, 1)
    specs["killer"] = arrival(1, 0)
    specs["quarter"] = join(fine, specs["tracking"][:, :, [-4, -2]])
    specs["half"] = join(fine, specs["tracking"][:, :, [-3, -1]])
    specs["unassigned"] = join(fine, np.roll(specs["tracking"][:, :, fine.shape[2] :], 1, axis=1))
    old_heading = heading(start)
    old_heading[at_zero] = heading(lagged[at_zero])
    earlier = (old_heading * unit).sum(-1)
    specs["previous"] = join(
        context,
        stack(
            diff(earlier),
            diff(ray * earlier),
            diff(earlier > 0.985),
            diff(earlier) * reach,
            diff((earlier > 0.985) & (now[..., 8] > 0) & (now[..., 9] == 0)),
        ),
    )
    specs["lag_cue"] = join(
        context[:, :, :-4],
        stack(old_fire[:, None], old_step[:, None], history[idx[:, None], 1, j, 0], history[idx[:, None], 1, j, 1]),
        face,
    )
    available = np.load(OUT / "demosound-local.npz")["available"][t["r"]]
    marks = dict(
        available=available,
        fired=fired,
        foot=foot,
        older=old_fire | old_step,
        brake=diff(brake),
        launch=diff(launch),
        reach=norm(lagged[:, :, 1, :3] - lagged[:, :, 0, :3]) <= 1100,
        blocked=~ray.any(2),
        aim=diff(aim),
        change=diff(ref - speed),
    )
    return specs, marks


def predict(d, r, contact, features, hit, reply):
    n = len(r)
    rows = np.arange(n)
    group = np.repeat(rows, 4)
    picked = hit.argmax(1)
    event = hit.any(1)
    mass = np.zeros((n, 4))
    pred = {key: np.zeros_like(mass) for key in features}
    seen = np.zeros(n, bool)
    for a, b in partners(d, r, 0, "both", True):
        assert not seen[b].any()
        seen[b] = True
        mass[b] = fit(contact.reshape(4 * n, -1), hit.reshape(-1, 1), group, a, b).reshape(-1, 4)
        train = np.flatnonzero(a & event)
        for key, x in features.items():
            s = x[train, picked[train]]
            mean = s.mean(0)
            scale = s.std(0).clip(min=0.15)
            reg = fitlog(((s - mean) / scale).clip(-5, 5), reply[train, picked[train]], 0.025)
            test = ((x[b] - mean) / scale).clip(-5, 5)
            pred[key][b] = expit(test @ reg.coef_[0] + reg.intercept_[0])
    assert seen.all() and (mass.sum(1) <= 1.00001).all()
    return mass, pred


def scopes(marks, n):
    shot, step, old = [marks[k] for k in ("fired", "foot", "older")]
    return dict(
        all=np.ones(n, bool),
        fire=shot,
        step=step & marks["available"],
        step_only=step & ~shot & marks["available"],
        recent=(shot | step) & ~old,
        earlier=old & ~(shot | step),
        neither=~(shot | step | old) & marks["available"],
    )


def score(d, r, m, y, w, p, age, rows):
    hit = y[:, :, 0] < 999
    side = (y[:, :, 0] == y[:, :, 1]) & hit
    role = side.any(1)
    edge = hit.argmax(1)
    u = np.arange(len(r))

    # Given an exchange and its helper identity, estimate which side hits.
    # For prospective scoring, integrate over every possible helper.
    def loss(v):
        mass = (v * w).sum(1)
        return dict(
            conditional=(v[u, edge] - role) ** 2,
            side=(mass - role) ** 2 + (w.sum(1) - mass - (hit.any(1) & ~role)) ** 2 + (hit.any(1) - w.sum(1)) ** 2,
            joint=((v * w - side) ** 2 + (w * (1 - v) - (hit & ~side)) ** 2).sum(1) + (hit.any(1) - w.sum(1)) ** 2,
        )

    costs = {k: loss(v) for k, v in p.items()}
    pairs = [
        ("state", "context"),
        ("state", "previous"),
        ("actual", "state"),
        ("actual", "stale"),
        ("change", "actual"),
        ("cue", "prior"),
        ("cue", "change"),
        ("tracking", "fine"),
        ("tracking", "old_track"),
    ]
    for scope, cohort in scopes(m, len(r)).items():
        tests = pairs.copy()
        if scope in {"all", "fire", "step"}:
            tests.extend(
                [
                    ("helper", "old_track"),
                    ("killer", "old_track"),
                    ("tracking", "helper"),
                    ("tracking", "killer"),
                    ("tracking", "quarter"),
                    ("tracking", "half"),
                    ("tracking", "unassigned"),
                ]
            )
        if scope == "all":
            tests.extend(
                [
                    ("state", "lag_cue"),
                    ("actual", "reverse"),
                    ("actual", "peer"),
                    ("form", "state"),
                    ("rays", "state"),
                    ("change", "wrong"),
                    ("fine", "state"),
                    ("tracking", "state"),
                ]
            )
        metrics = (
            ("conditional", "side", "joint")
            if scope == "all"
            else (("conditional", "side") if scope in {"fire", "step"} else ("conditional",))
        )
        for metric in metrics:
            rowsel = cohort & (hit.any(1) if metric == "conditional" else True)
            if rowsel.sum() < 20:
                continue
            stats = bootstrap(d, r[rowsel])
            for key, ref in tests:
                a = costs[key][metric][rowsel]
                b = costs[ref][metric][rowsel]
                rows.append(
                    dict(
                        age=age,
                        scope=scope,
                        metric=metric,
                        model=key,
                        base=ref,
                        n=rowsel.sum(),
                        events=hit[rowsel].sum(),
                        outgoing=role[rowsel].sum(),
                        score=a.mean(),
                        reference=b.mean(),
                        **stats(b - a),
                    )
                )


def warnings(d, r, m, y, w, p, age, rows):
    ix = np.arange(len(r))
    name = w.argmax(1)
    mass = w.max(1)
    lag = y[ix, name, 0]
    role = (lag < 999) & (lag == y[ix, name, 1])
    actual = lag < 999
    # Identical names, clocks and calls; only the predicted damage side varies.
    for scope, cohort in dict(all=ix >= 0, fire=m["fired"], step=m["foot"] & m["available"]).items():
        for cut in (0.1, 0.2):
            use = cohort & (mass >= cut)
            if use.sum() < 20:
                continue
            ci = bootstrap(d, r[use])
            baseline = actual & ((p["state"][ix, name] >= 0.5) == role)
            for model in ("context", "state", "actual", "change", "cue", "tracking"):
                q = p[model][ix, name]
                ok = actual & ((q >= 0.5) == role)
                flags = use & ok
                lead = lag[flags] - age
                rows.append(
                    dict(
                        scope=scope,
                        metric="call",
                        age=age,
                        cut=cut,
                        model=model,
                        base="state",
                        n=use.sum(),
                        events=actual[use].sum(),
                        outgoing=(flags & role).sum(),
                        hits=flags.sum(),
                        score=ok[use].mean(),
                        reference=(mass * np.maximum(q, 1 - q))[use].mean(),
                        half=(lead >= 32).sum(),
                        one=(lead >= 64).sum(),
                        **ci(ok[use].astype(float) - baseline[use]),
                    )
                )


def audit(d, r, m, y, p, age, rows):
    h, j = np.where(y[:, :, 0] < 999)
    role = (y[h, j, 0] == y[h, j, 1]).astype(float)
    baseline = p["state"][h, j]
    brake = m["brake"][h, j]
    run = m["launch"][h, j]
    for key, mask in dict(
        all=h >= 0,
        gun=m["fired"][h],
        step=m["foot"][h] & m["available"][h],
        quiet=~(m["foot"][h] | m["fired"][h]) & m["available"][h],
        stoppers=brake > 0,
        other_stops=brake < 0,
        starters=run > 0,
        other_starts=run < 0,
        helper_aim=m["aim"][h, j] > 0.2,
        killer_aim=m["aim"][h, j] < -0.2,
        helper_slows=m["change"][h, j] > 0.25,
        killer_slows=m["change"][h, j] < -0.25,
    ).items():
        if mask.sum() < 15:
            continue
        idx = h[mask]
        rows.append(
            dict(
                age=age,
                metric="residual",
                scope=key,
                n=len(idx),
                model="observed",
                base="state",
                score=role[mask].mean(),
                reference=baseline[mask].mean(),
                **bootstrap(d, r[idx])(role[mask] - baseline[mask]),
            )
        )


def checks(d, r, m, y, mass, p, age, rows):
    """Follow-up diagnostics selected after the main sweep.
    Effect modifiers compare the paired loss differences, not just
    intervals in separate subsets. Step and gunfire groups overlap.
    """
    if age != 32:
        return
    h, j = np.where(y[:, :, 0] < 999)
    role = y[h, j, 0] == y[h, j, 1]
    codes = pd.factorize(d.series.iloc[r[h]])[0]
    n = codes.max() + 1
    boot = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)
    scopes = dict(
        fire=m["fired"][h],
        step=m["foot"][h],
        half=y[h, j, 0] - age >= 32,
        nearby_step=m["foot"][h] & m["reach"][h, j],
        killer_only=m["fired"][h] & ~m["foot"][h],
    )
    losses = {key: (v[h, j] - role) ** 2 for key, v in p.items()}
    for baseline in ("fine", "old_track"):
        gain = losses[baseline] - losses["tracking"]
        for key, sel in scopes.items():
            ok = m["available"][h] if key in {"step", "nearby_step", "killer_only"} else np.ones(len(h), bool)
            if min((ok & sel).sum(), (ok & ~sel).sum()) < 10:
                continue
            up = ok & sel
            down = ok & ~sel

            def ratio(a, g=gain):
                return (boot @ np.bincount(codes, g * a)) / (boot @ np.bincount(codes, a)).clip(min=1)

            ci = np.quantile(ratio(up) - ratio(down), [0.025, 0.975])
            a, b = gain[up].mean(), gain[down].mean()
            rows.append(
                dict(
                    age=age,
                    metric="interaction",
                    scope=key,
                    model="tracking",
                    base=baseline,
                    n=up.sum(),
                    other=down.sum(),
                    score=a,
                    reference=b,
                    gain=a - b,
                    low=ci[0],
                    high=ci[1],
                )
            )
        for name, field in (("series", d.series), ("map", d["map"])):
            blocks = pd.factorize(field.iloc[r[h]])[0]
            vals = (gain.sum() - np.bincount(blocks, gain)) / (len(gain) - np.bincount(blocks))
            rows.append(
                dict(
                    age=age,
                    metric="omit_range",
                    scope=name,
                    model="tracking",
                    base=baseline,
                    n=len(h),
                    gain=gain.mean(),
                    low=vals.min(),
                    high=vals.max(),
                    improved=(vals > 0).sum(),
                    other=len(vals),
                )
            )
        core = r[h] < len(load_forecasts()[0])
        for name, use in dict(core=core, extra=~core, immediate=~scopes["half"], later=scopes["half"]).items():
            rows.append(
                dict(
                    age=age,
                    metric="subset",
                    model="tracking",
                    base=baseline,
                    scope=name,
                    n=use.sum(),
                    **bootstrap(d, r[h[use]])(gain[use]),
                )
            )


def main():
    d = development()[0]
    t, z, o, y, first, bank, rays, moves = load(d)
    mass = inputs(t, z, o, bank, rays)[0]["forward"]
    shapes, meta = features(t, z, o, bank, rays, moves)
    rows = []
    for age in (0, 16, 32):
        g = np.flatnonzero((t["age"] == age) & (first[t["g"]] > age))
        h = t["g"][g]
        r = t["r"][g]
        target = y[h]
        hit = target[:, :, 0] < 999
        reply = hit & (target[:, :, 0] == target[:, :, 1])
        assert (target > age).all()
        data = {k: v[g] for k, v in shapes.items()}
        marks = {k: v[g] for k, v in meta.items()}
        w, p = predict(d, r, mass[g], data, hit, reply)
        score(d, r, marks, target, w, p, age, rows)
        warnings(d, r, marks, target, w, p, age, rows)
        audit(d, r, marks, target, p, age, rows)
        checks(d, r, marks, target, w, p, age, rows)
        print(age, len(r), hit.sum(), reply.sum(), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reticleturn.csv", index=False, float_format="%.9g")
    print(df.query("scope=='all' and metric=='conditional' and base=='state'").iloc[:, :14].to_string(index=False))


if __name__ == "__main__":
    main()
