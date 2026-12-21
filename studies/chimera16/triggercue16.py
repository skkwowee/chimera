"""Do cue-aligned movements predict the next opposing gun-death pair?

Development only. Unknown order of tied deaths follows volleygrid16.
Each clock supplies all living T-versus-CT pairs. Fit the rank given a
death by 5s, predict every clock, then also score the rank multiplied
by the fixed out-of-fold volleyfirst16 probability of any gun death.

Gunfire is weapon_fire with a firearm. Footsteps are player_sound messages
within their reported radius using the last preceding pose of the listener.
These are estimates of opportunity, not evidence of hearing or intention.
The recent bin covers 0..31 ticks of age. The earlier bin covers 32..63.
For the last cue of each type in the earlier bin, compare the listener's
last strictly preceding pose and the pose four 8 Hz samples later. The
end of that interval is 24..31 ticks after the message and before cutoff.
For reaction features, freeze bearing to the emitter at the earlier pose.
The timing control instead ends at the pre-cue pose. Wrong substitutes
another live teammate's turn and displacement, leaving the pair's true
cue flags, distances, bearing and geometry unchanged. Sole survivors
substitute themselves. The additional ray test estimates emitter alignment
to this player at last discharge per bin (3D orientation, 8 Hz). It assumes
equal eye height and approximates a cone, not a hit or verified line of
sight. Lag_ray uses orientation from half a second earlier. Peer_ray uses
a live teammate's orientation. Reply adds listener aim and movement changes
through the earlier of cutoff and four samples later. Results are observational,
with pointwise series
bootstrap intervals on fixed fits. Each fold excludes both teams, event
and map. Current substitutes both poses at cutoff, with unchanged
emission flags. Specific adds the source's alignment share among all
living enemies, including a fixed 0.1 null weight. Top1/top3 in both
tables score only clocks with a gun death. Gain is reference Brier
minus model Brier. Fire flags are for players still alive at cutoff.
"""

import numpy as np
import pandas as pd
from edgepick16 import fit, pool, sides
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from rotateroute16 import bootstrap
from scipy.special import softmax
from volleygrid16 import read


def norm(a):
    return np.linalg.norm(a, axis=-1)


def facing(a):
    angle = np.deg2rad(a[:, 3])
    return np.column_stack([np.cos(angle), np.sin(angle)])


def emission(d, r):
    # Exact discharge times only needed in the earlier bin.
    start = np.empty(len(d), int)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz")["rounds"]
        start[ix] = bounds[d["round"].to_numpy(int)[ix] - 1, 0]
    now = start + 64 * d.seconds.to_numpy(int)
    raw = np.load(OUT / "popfire-local.npz")["events"]
    raw = raw[(raw[:, 2] >= 0) & (raw[:, 4] == 1) & (raw[:, 5] == 2)]
    age = np.full((len(d), 10), 99)
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        u, v = np.searchsorted(raw[:, 0], [ix.min(), ix.min() + 1])
        tick, slot = raw[u:v, 1:3].T
        lag = now[ix, None] - tick
        a, b = np.where((lag >= 32) & (lag < 64))
        np.minimum.at(age, (ix[a], slot[b]), lag[a, b])
    counts = np.load(OUT / "fireclock-local.npz")["counts"]
    np.testing.assert_array_equal(age < 64, counts[:, -2] > 0)
    return counts[r, -1], age[r]


def design(d, h, z):
    r = z["r"]
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r]
    live = h[r, -1, :, 5] > 0
    peer = rotate(live)
    now, age = emission(d, r)
    with np.load(OUT / "demosound-local.npz") as f:
        steps = f["events"][r, -2:, :, 1]
        available = f["available"][r]
    # Directed candidates: I is the listener, J the emitter.
    I, J = np.where(np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    prev = steps[:, 0]
    a, e = np.where(z["valid"])
    i, j = I[e], J[e]

    def foot(k):
        msg = steps[a, k, j]
        pre = 15 - msg[:, 1].astype(int) // 8 - (1 - k) * 4
        return (msg[:, 0] > 0) & (norm(msg[:, 3:6] - pose[a, pre, i, :3]) <= msg[:, 2])

    gun = now[a, j] > 0
    step = foot(1)
    oldgun = age[a, j] < 64
    oldstep = foot(0)
    near = z["state"][a, e, 0]
    aim = z["state"][a, e, 2]
    back = z["state"][a, e, 3]

    def pack(*cols):
        mat = np.zeros((len(r), 50, len(cols)), dtype="f")
        mat[a, e] = np.column_stack(cols)
        return sum(sides(mat))

    # Recent joint firing and mutual stance separate continuing duels from
    # a single isolated sound. No hidden demo perception is supplied.
    recent = pack(gun, gun * near, gun * aim, gun * back, gun * (now[a, i] > 0), step, step * aim, step * back)
    earlier = pack(
        oldgun,
        oldgun * near,
        oldgun * aim,
        oldgun * back,
        oldgun * (now[a, i] > 0),
        oldstep,
        oldstep * aim,
        oldstep * back,
    )
    cues = np.concatenate([recent, earlier], 2)
    tables = {k: [] for k in ["after", "before", "rotated"]}
    for mask, delay in ((oldgun, age[a, j]), (oldstep, 32 + prev[a, j, 1].astype(int))):
        u = a[mask]
        listener = i[mask]
        source = j[mask]
        pre = 15 - delay[mask] // 8
        assert pre.min() >= 8 and pre.max() <= 11
        anchor = pose[u, pre, listener]
        delta = pose[u, pre, source, :2] - anchor[:, :2]
        bearing = delta / norm(delta)[:, None].clip(min=1)

        def measures(w, k, u=u, bearing=bearing, mask=mask):
            p = pose[u, k, w]
            q = pose[u, k + 4, w]
            assert (p[:, 5] > 0).all() and (q[:, 5] > 0).all()
            motion = (q[:, :2] - p[:, :2]) / 125
            cos0 = (facing(p) * bearing).sum(1)
            cos1 = (facing(q) * bearing).sum(1)
            turn = (cos1 - cos0).clip(-1, 1)
            focus = np.exp(15 * (cos1.clip(-1, 1) - 1)) - np.exp(15 * (cos0.clip(-1, 1) - 1))
            close = (motion * bearing).sum(1).clip(-1, 1)
            lateral = abs(motion[:, 0] * bearing[:, 1] - motion[:, 1] * bearing[:, 0]).clip(max=1)
            mat = np.zeros((len(r), 50, 4), dtype="f")
            mat[u, e[mask]] = np.column_stack([turn, focus, close, lateral])
            return sum(sides(mat))

        tables["after"].append(measures(listener, pre))
        tables["before"].append(measures(listener, pre - 4))
        tables["rotated"].append(measures(peer[u, listener], pre))
    models = dict(recent=recent, cues=cues)
    for name, v in tables.items():
        models[name] = np.concatenate([cues, *v], 2)
    # Check whether the emitter was aligned with this particular player.
    # Using aim from the last sample strictly before the last release in
    # each bin prevents current recoil entering the pre-shot estimate.
    delay = np.load(OUT / "fireclock-local.npz")["age"][r]
    np.testing.assert_array_equal((delay >= 0) & (delay < 32), now > 0)
    tested = {k: [] for k in ("ray", "lag_ray", "peer_ray", "reply", "specific", "current")}
    for active, stamp in [(gun, delay[a, j]), (oldgun, age[a, j])]:
        u = a[active]
        x = i[active]
        y = j[active]
        pre = 15 - stamp[active] // 8
        shot = pose[u, pre, y]
        actor = pose[u, pre, x]
        assert (shot[:, 5] > 0).all() and (actor[:, 5] > 0).all()
        delta = actor[:, :3] - shot[:, :3]
        unit = delta / norm(delta)[:, None].clip(min=1)

        def lock(q, direction):
            yaw, pitch = np.deg2rad(q[:, 3:5]).T
            facing = np.column_stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
            cos = (facing * direction).sum(1).clip(-1, 1)
            return np.exp(100 * (cos - 1))

        initial = lock(actor, -unit)
        latest = pose[u, np.minimum(pre + 4, 16), x]
        turn = lock(latest, -unit) - initial
        moved = ((latest[:, :3] - actor[:, :3]) * unit).sum(1) / 125
        direction = pose[u, 16, x, :3] - pose[u, 16, y, :3]
        axis = direction / norm(direction)[:, None].clip(min=1)
        recent_lock = lock(pose[u, 16, y], axis)
        recent_other = lock(pose[u, 16, x], -axis)
        current = np.zeros((len(r), 50, 4), dtype="f")
        current[u, e[active]] = np.column_stack(
            [recent_lock, recent_lock * recent_other, recent_lock * aim[active], recent_lock * back[active]]
        )
        tested["current"].append(sum(sides(current)))
        for name, view in [("ray", shot), ("lag_ray", pose[u, pre - 4, y]), ("peer_ray", pose[u, pre, peer[u, y]])]:
            score = lock(view, unit)
            mat = np.zeros((len(r), 50, 4), dtype="f")
            mat[u, e[active]] = np.column_stack([score, score * initial, score * aim[active], score * back[active]])
            tested[name].append(sum(sides(mat)))
            if name == "ray":
                extra = np.zeros((len(r), 50, 2), dtype="f")
                extra[u, e[active]] = np.column_stack([score * turn, score * moved])
                tested["reply"].append(sum(sides(extra)))
                total = np.bincount(10 * u + y, score)
                share = score / (0.1 + total[10 * u + y])
                unique = np.zeros((len(r), 50, 2), dtype="f")
                unique[u, e[active]] = np.column_stack([share, share * initial])
                tested["specific"].append(sum(sides(unique)))
    for name in ("ray", "lag_ray", "peer_ray", "current"):
        models[name] = np.concatenate([cues, *tested[name]], axis=2)
    models["specific"] = np.concatenate([models["ray"], *tested["specific"]], axis=2)
    models["reply"] = np.concatenate([models["ray"], *tested["reply"]], axis=2)
    scopes = dict(
        gun=(earlier[:, :, 0] > 0).any(1),
        step=available & (earlier[:, :, 5] > 0).any(1),
        no_fire=~(recent[:, :, 0] > 0).any(1),
        sound=available,
        no_contact=~z["cue"][:, :, 6].any(1),
        fresh_fire=(recent[:, :, 0] > 0).any(1) & ~z["cue"][:, :, 6].any(1),
        ongoing=(recent[:, :, 0] > 0).any(1) & z["cue"][:, :, 6].any(1),
        recent_fire=(recent[:, :, 0] > 0).any(1),
        quiet_step=available & (earlier[:, :, 5] > 0).any(1) & ~((recent[:, :, 0] + earlier[:, :, 0]) > 0).any(1),
        no_source=~((recent[:, :, 0] + earlier[:, :, 0]) > 0).any(1),
    )
    return models, scopes


def refit(x, v, y):
    """edgepick16.fit objective on living pairs only.

    For speed precondition the gradient by the uniform conditional
    information plus penalty, computed exclusively on the training fold.
    """
    from scipy.optimize import minimize

    n, m, f = x.shape
    sizes = v.sum(1)
    u = np.repeat(np.arange(n), sizes)
    assert (sizes > 0).all() and not y[~v].any()
    flat = x[v].astype(float)
    idx = np.r_[0, sizes.cumsum()[:-1]]
    means = np.add.reduceat(flat, idx, axis=0) / sizes[:, None]
    flat -= means[u]
    moment = flat / np.sqrt(sizes[u, None])
    prior = 2 * np.eye(f)
    change = np.linalg.inv(np.linalg.cholesky(moment.T @ moment + prior)).T
    target = y[v] @ flat

    def objective(w):
        b = change @ w
        raw = flat @ b
        mx = np.maximum.reduceat(raw, idx)
        exp = np.exp(raw - mx[u])
        den = np.add.reduceat(exp, idx)
        value = (np.log(den) + mx).sum() - target @ b + b @ b
        grad = (exp / den[u]) @ flat - target + 2 * b
        return value, grad @ change

    res = minimize(
        objective, np.zeros(f), method="L-BFGS-B", jac=True, options={"ftol": 1e-10, "maxiter": 95, "gtol": 1e-6}
    )
    assert res.success and abs(res.jac).max() < 0.002, (res.message, abs(res.jac).max())
    return change @ res.x


def forecast(d, t, z, models):
    r = t["r"]
    y = sum(sides(t["edge"]))
    hit = y.sum(1) > 0
    valid = sides(z["valid"])[0]
    assert (valid.any(1)).all()
    desc = pool(z)
    base = np.concatenate([desc[k] for k in ["base", "velocity", "side"]], 2)
    with np.load(OUT / "volleyfirst-strict-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        existing = sum(sides(f["full"][:, :50]))
    hazard = existing.sum(1)
    rank = existing / hazard[:, None]
    folds = list(partners(d, r, 0, "both", True))
    np.testing.assert_array_equal(sum(b.astype(int) for a, b in folds), np.ones(len(r)))
    tr, te = folds[0]
    train = tr & hit
    sample = fit(base[train], valid[train], y[train])
    expected = softmax(np.where(valid[te], base[te] @ sample, -np.inf), 1)
    np.testing.assert_allclose(expected, rank[te], atol=0.0001)
    matched = refit(base[train], valid[train], y[train])
    approx = softmax(np.where(valid[te], base[te] @ matched, -np.inf), 1)
    np.testing.assert_allclose(expected, approx, atol=0.001)
    pred = dict(base=rank)
    for name, values in models.items():
        x = np.concatenate([base, values], axis=2)
        p = np.zeros_like(rank)
        beta = {}
        for a, b in folds:
            train = a & hit
            key = np.packbits(train).tobytes()
            if key not in beta:
                beta[key] = refit(x[train], valid[train], y[train])
            p[b] = softmax(np.where(valid[b], x[b] @ beta[key], -np.inf), 1)
        np.testing.assert_allclose(p.sum(1), 1)
        pred[name] = p
        gain = (((rank - y) ** 2 - (p - y) ** 2).sum(1))[hit].mean()
        print(name, gain, flush=True)
    return y, hazard, pred


def evaluate(d, t, z, marks, y, hazard, pred):
    r = t["r"]
    core = r < len(load_forecasts()[0])
    hit = y.sum(1) > 0
    rows = []
    scopes = dict(
        all=r >= 0,
        core=core,
        extra=~core,
        late=t["lead"] >= 64,
        untied=~t["alt"] & ~t["last"],
        hidden=~z["state"][:, :, 13].any(1),
        **marks,
    )
    pairs = [
        ("recent", "base"),
        ("cues", "base"),
        ("after", "base"),
        ("after", "cues"),
        ("after", "before"),
        ("after", "rotated"),
        ("cues", "recent"),
        ("ray", "base"),
        ("ray", "cues"),
        ("ray", "lag_ray"),
        ("ray", "peer_ray"),
        ("reply", "ray"),
        ("ray", "current"),
        ("current", "base"),
        ("specific", "ray"),
    ]
    for metric in ("conditional", "prospective"):
        mass = np.ones(len(r)) if metric == "conditional" else hazard
        costs = {k: ((v * mass[:, None] - y) ** 2).sum(1) + (mass - hit.astype(float)) ** 2 for k, v in pred.items()}
        for scope, sel in scopes.items():
            if metric == "prospective" and scope in {"late", "untied"}:
                continue
            keep = sel & hit if metric == "conditional" else sel
            stats = bootstrap(d, r[keep])
            ix = np.flatnonzero(keep & hit)
            for key, ref in pairs:
                a, b = costs[key][keep], costs[ref][keep]
                p, q = pred[key][ix], pred[ref][ix]
                truth = y[ix]

                def top(x, k, truth=truth):
                    return np.take_along_axis(truth, (-x).argsort(1)[:, :k], axis=1).sum(1).mean()

                rows.append(
                    dict(
                        metric=metric,
                        scope=scope,
                        model=key,
                        ref=ref,
                        n=keep.sum(),
                        deaths=len(ix),
                        brier=a.mean(),
                        base=b.mean(),
                        top1=top(p, 1),
                        ref1=top(q, 1),
                        top3=top(p, 3),
                        ref3=top(q, 3),
                        **stats(b - a),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "triggercue.csv", index=False, float_format="%.9g")
    print(table.query("scope=='all'").round(6).to_string(index=False))


def main():
    d, h = development()[:2]
    t = read()
    with np.load(OUT / "edgeboard-local.npz") as f:
        z = dict(f)
    np.testing.assert_array_equal(t["r"], z["r"])
    models, m = design(d, h, z)
    dest = OUT / "triggercue-local.npz"
    data = dict(r=t["r"], x=models["after"], cues=models["cues"], recent=models["recent"], ray=models["ray"])
    if dest.exists():
        with np.load(dest) as f:
            same = set(f.files) == set(data) and all(np.array_equal(f[k], v) for k, v in data.items())
    else:
        same = False
    if not same:
        np.savez(dest, **data)
    y, hazard, pred = forecast(d, t, z, models)
    evaluate(d, t, z, m, y, hazard, pred)


if __name__ == "__main__":
    main()
