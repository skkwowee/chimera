"""Spectator warning of a trade or repeat kill, development demos only.

Use deltarole16 rows. The clock is the end of the first opposing gun kill
tick in a sampled preplant window. Earlier deaths in the round are allowed.
The helper is the victim's living teammate most exposed to the shooter
according to the window's earlier geometry. An opposing gun kill within
this pair is a trade if the helper gets it, a repeat if the shooter does.
Other deaths may intervene. The seven q columns alternate trade then
repeat for ticks 1-63, 64-128, 129-192, ending with no such direct kill.
The four h columns use first positive gun damage and merge directions.

Line and aim use the first opportunity in either direction at 0, 8-24,
32-56, 64-88, 96-128, 136-192 ticks or never. Require a clear head or
torso ray and an approximate smoke check. Aim additionally requires the
view within 25 degrees of the opposing torso and low estimated flash.
These proxies cannot establish awareness. Sample poses every eight ticks,
omitting missing player frames. Use exact event ticks for hit and kill.
Future observations are outcome labels and replay material exclusively.

Static uses current and previous state, readiness and current geometry.
History adds recent events and movement, prior aim and strafe probes.
Forward projects motion with fixed heading and smoke to 1.5 seconds,
compared with reversed motion or a teammate's velocity. Line and aim
integrate outcomes conditional on each hypothetical opening time against
its predicted probability. The reverse controls flip future onset weights.
Scale adjusts slope and intercepts using three inner series groups. Target
uses those same inner predictions to recalibrate the 1-3 second total.
Pool averages scale, line and aim. Former uses deltarole16 timing.

Both a specific killer and the pair alone can be scored. A successful
alert must occur at least 64 ticks before the event. Too soon and no
event are misses. Pre_damage also requires no mutual hit in the previous
32 ticks or in the next 63. Quiet means a blocked line and no such prior
hit. First_quiet30 takes only the first quiet call at 30 percent or more
per round. For direct kills by either participant within 1-3 seconds,
no_event splits into some pair damage, a line without damage or neither.
No_kill_other overlaps those counts when a third player killed either
participant with an opposing gun. Top K measures held ranking at matched volume and requires the
whole set of scores. Intervals resample series with predictions fixed,
reranking for each top-100 sample. Splits overlap. These are exploratory
forecast comparisons, with no causal interpretation.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from deltarole16 import inputs
from deltarole16 import path as previous
from gaplivecache16 import DemoParser, sources
from history16 import OUT, development, load_forecasts
from inletrole16 import norm, softmax_fit
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from tidetail16 import intervals
from volleyfirst16 import folds

OFF = np.arange(0, 193, 8)
DIR = OUT / "estuaryrole_local"
SPLITS = ("strict", "maps", "teams", "extra")


def core():
    with np.load(OUT / "deltarole-local.npz") as f:
        return dict(f)


def extract(path, name, d, t, ix):
    rows = d.iloc[t["r"][ix]]
    bounds = np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz"))["rounds"]
    start, end = bounds[rows["round"].to_numpy() - 1].T
    times = t["tick"][ix, None] + OFF
    slots = np.column_stack([t["s"][ix], t["ally"][ix]])
    parser = DemoParser(str(path))
    cols = ["X", "Y", "Z", "yaw", "pitch", "health", "duck_amount", "flash_duration"]
    requested = np.unique(np.r_[start, times[times <= end[:, None]]])
    roster = parser.parse_ticks(["team_num", *cols], ticks=requested.tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    poses = np.zeros((len(ix), len(OFF), 2, len(cols)), dtype="f")
    for group in rows.groupby("round").indices.values():
        initial = roster.loc[start[group[0]]]
        ids = [p for team in (2, 3) for p in sorted(initial.index[(initial.team_num == team) & (initial.health > 0)])]
        assert len(ids) == 10
        selected = np.asarray(ids)[slots[group]]
        query = pd.MultiIndex.from_arrays(
            [
                np.repeat(times[group].ravel(), 2),
                np.broadcast_to(selected[:, None, :], (len(group), len(OFF), 2)).ravel(),
            ]
        )
        frame = roster.reindex(query)
        poses[group] = frame[cols].fillna(0).to_numpy(dtype="f").reshape(len(group), len(OFF), 2, len(cols))
    poses[times > end[:, None]] = 0
    exact = t["x"][ix[:, None], -1, slots]
    np.testing.assert_allclose(poses[:, 0], exact[:, :, [0, 1, 2, 3, 4, 5, 11, 14]], atol=1e-5)
    return poses


def parse(shard):
    d = development()[0]
    t = core()
    r = t["r"]
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    DIR.mkdir(exist_ok=True)
    todo = {name: p for p, name in sources() if name in set(names)}
    assert len(todo) == len(set(names))
    for j, name in enumerate(sorted(todo)):
        if shard is not None and j % 5 != shard:
            continue
        q = np.flatnonzero(names == name)
        path = DIR / (name.replace("/", "_") + ".npz")
        if not path.exists():
            x = extract(todo[name], name, d, t, q)
            temp = path.with_suffix(".new.npz")
            np.savez_compressed(temp, x=x, r=r[q])
            temp.replace(path)
        with np.load(path) as f:
            np.testing.assert_array_equal(f["r"], r[q])
        print(j, name, len(q), flush=True)


def outcomes(d, t):
    # Full damage/death event clocks are outcomes. Time zero belongs to
    # the history and is excluded. A shot can hit through cover.
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[t["r"]]
    result = np.full((len(key), 2, 2), 999, int)
    for q, (i, tick) in enumerate(zip(key, t["tick"], strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [i, i + 1])
        _, stamp, actor, victim, gun, kind, damage = log[lo:hi].T
        dt = stamp - tick
        k, a = t["s"][q], t["ally"][q]
        inside = (gun == 1) & (dt > 0) & (dt <= 192)
        for j, (att, target) in enumerate(((a, k), (k, a))):
            match = inside & (actor == att) & (victim == target)
            result[q, 0, j] = dt[match & (kind == 0) & (damage > 0)].min(initial=999)
            result[q, 1, j] = dt[match & (kind == 1)].min(initial=999)
    hit = result[:, 0].min(1)
    kill = result[:, 1].min(1)
    direction = np.where(kill <= 192, result[:, 1].argmin(1), -1)
    assert not (result[:, 1].max(1) <= 192).any()
    np.testing.assert_array_equal(np.where(kill <= 128, kill, -1), t["lead"])
    np.testing.assert_array_equal(direction[kill <= 128], t["role"][kill <= 128])
    return dict(damage=hit, kill=kill, direction=direction)


def grid():
    from deltarole16 import OFF as BEFORE
    from gapliveview16 import flash_estimate
    from sight16 import TriangleMesh, clear, rtcore_scene
    from startcover16 import clouds, obscured

    d = development()[0]
    t = core()
    r = t["r"]
    meta = d.iloc[r].reset_index(drop=True)
    names = meta.series.astype(str) + "/" + meta.demo
    x = np.empty((len(r), len(OFF), 2, 8), dtype="f")
    for name, ix in meta.groupby(names).indices.items():
        with np.load(DIR / (name.replace("/", "_") + ".npz")) as f:
            np.testing.assert_array_equal(f["r"], r[ix])
            x[ix] = f["x"]
    live = x[..., 5] > 0
    assert live[:, 0].all()
    missing = (~live) & np.maximum.accumulate(live[:, ::-1], axis=1)[:, ::-1]
    eye = x[..., :3].copy()
    eye[..., 2] += 64 - 18 * x[..., 6]
    body = x[..., :3].copy()
    body[..., 2] += 45 - 14 * x[..., 6]
    wall = np.zeros_like(live)
    smoke = np.zeros_like(live)
    two = live.all(2)
    for name, ix in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / f"tris/de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        i, j = np.where(two[ix])
        a = ix[i]
        for k in (0, 1):
            origin = eye[a, j, k]
            wall[a, j, k] = clear(scene, origin, eye[a, j, 1 - k]) | clear(scene, origin, body[a, j, 1 - k])
        del mesh, scene, tri
    a, j = np.where(two)
    screen = clouds(meta.iloc[a].reset_index(drop=True).assign(seconds=t["clock"][a] + OFF[j] / 64))
    for k in (0, 1):
        smoke[a, j, k] = obscured(screen, np.arange(len(a)), eye[a, j, k], body[a, j, 1 - k])
    slots = np.column_stack([t["s"], t["ally"]])
    history = t["x"][np.arange(len(r))[:, None, None], np.arange(len(BEFORE))[None, :, None], slots[:, None, :], 14]
    raw = np.concatenate([history[:, :-1], x[..., 7]], axis=1)
    flash = flash_estimate(raw, -np.r_[BEFORE[:-1], OFF])[:, -len(OFF) :]
    delta = body[:, :, ::-1] - eye
    yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(3, 0, 1, 2)
    forward = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], axis=3)
    similarity = (forward * delta).sum(3) / np.linalg.norm(delta, axis=3).clip(1)
    close = similarity >= np.cos(np.deg2rad(25))
    dry = wall & close
    aimed = dry & ~smoke & (flash < 0.1)
    opportunity = wall & ~smoke
    np.testing.assert_array_equal(opportunity[:, 0], t["history"][:, -1, :, 0] > 0)

    def first(mask):
        return np.where(mask.any(2), OFF[None, :], 999).min(1)

    labels = outcomes(d, t)
    labels.update(aim=first(aimed), line=first(opportunity), dry=first(dry))
    print("missing internal frames", missing.sum(), "at risk", len(r), flush=True)
    for k, v in labels.items():
        print(
            k,
            np.bincount(v + 1) if k == "direction" else np.histogram(v, [-1, 1, 32, 64, 129, 193, 1000])[0],
            flush=True,
        )
    temp = OUT / "estuaryrole-grid.new.npz"
    np.savez_compressed(temp, r=r, wall=wall, smoke=smoke, aimed=aimed, visible=opportunity, **labels)
    temp.replace(OUT / "estuaryrole-local.npz")


def path(split):
    return OUT / f"estuaryrole-{split}-local.npz"


def labels(cache):
    """Seven fatal outcomes, four damage times, seven sightline times."""

    def window(t):
        return np.searchsorted([64, 129, 193], t, side="right")

    time = window(cache["kill"])
    cls = np.where(time < 3, 2 * time + cache["direction"], 6)

    def onset(t):
        return np.searchsorted([1, 32, 64, 96, 129, 193], t, side="right")

    return dict(role=cls, hit=window(cache["damage"]), aim=onset(cache["aim"]), line=onset(cache["line"]))


def features(d, h, t):
    from deltarole16 import OFF as BEFORE
    from gapliveview16 import flash_estimate

    _, state, _, action, _, cues, fwd, back, peer, lateral = inputs(d, h, t)
    general, pair, *_ = action
    sign = np.where(t["s"] < 5, 1.0, -1.0)
    row = np.arange(len(t["r"]))[:, None]
    slots = np.c_[t["s"], t["ally"]]
    blindness = flash_estimate(t["x"][..., 14], -BEFORE)[:, -1][row, slots]
    contact = t["history"][:, -1, :, 0] > 0
    aligned = (t["history"][:, -1, :, 1] >= np.exp(-2.5)) & (blindness < 0.1)
    present = {"line": contact.any(1), "aim": (contact & aligned).any(1)}

    # Split forward probes into the two participants' directions.
    def motion(idx):
        arr = t["probe"][:, idx]
        open0 = arr[..., 0]
        locked = arr[..., 1] * open0
        first = np.where(open0.any((2, 3)), np.array([0.25, 0.5, 1, 1.5]), 2.0).min(1)
        early = open0[:, :2].max((1, 2, 3))
        late = open0[:, 2:].max((1, 2, 3))
        fixed = locked[:, :, :, 1].max(1)
        both = locked[:, :, :, 2].max(1)
        return np.c_[first, (1 - early) * late, open0[:, :, :, 2].max(2), fixed, both]

    # This function contains no future poses, events, deaths or timing.
    fields = dict(
        state=state,
        general=general,
        pair=pair,
        cues=cues,
        lateral=lateral,
        forward=np.c_[fwd, motion(0)],
        reverse=np.c_[back, motion(1)],
        peer=np.c_[peer, motion(2)],
    )
    return fields, sign, present


def design(fields, sign, a):
    def scale(name):
        return norm(fields[name], a).clip(-5, 5)

    state = scale("state") * sign[:, None] * 0.4
    base = np.c_[state, scale("general") * 0.8, scale("pair")]
    prior = np.c_[base, scale("cues") * 0.60, scale("lateral") * 0.4]
    return dict(
        static=base,
        history=prior,
        **{name: np.c_[prior, 0.64 * scale(name)] for name in ("forward", "reverse", "peer")},
    )


def regress(x, y, scale=1.0):
    import warnings

    from sklearn.linear_model import LogisticRegression

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*C.*deprecated", category=FutureWarning)
        model = LogisticRegression(C=0.012 * scale, max_iter=180).fit(x, y)
    assert model.n_iter_.max() < 180
    return model


def gate(x, a, b, y, now):
    assert np.array_equal(y == 0, now)
    train = a & ~now
    q = np.zeros((b.sum(), 7))
    q[:, 0] = now[b]
    need = ~now[b]
    if need.any():
        q[need, 1:] = softmax_fit(x[train], y[train], x[b][need])
    return q


def conditional(x, a, b, y, gate_y, weights):
    # Conditional value of a possible time bin. Categories 0 and 6 are
    # current contact and no opportunity through the deadline.
    code = 3 * np.eye(7)
    model = regress(np.c_[x[a], code[gate_y[a]]], y[a])
    score = x[b] @ model.coef_[:, :-7].T + model.intercept_
    q = softmax(score[:, None, :] + (code @ model.coef_[:, -7:].T)[None], axis=2)
    return np.einsum("nb,nbc->nc", weights, q), np.einsum("nb,nbc->nc", weights[:, [0, 5, 4, 3, 2, 1, 6]], q)


def calibrate(p, y, test):
    # One shared slope plus regularized offsets fitted exclusively to
    # inner out-of-series predictions in the outer training partition.
    x = np.log(p.clip(min=1e-12))

    def loss(theta):
        score = x * theta[0] + theta[1:]
        logp = score - logsumexp(score, axis=1, keepdims=True)
        delta = np.exp(logp)
        delta[np.arange(len(x)), y] -= 1
        val = -logp[np.arange(len(x)), y].sum() + 12 * (theta[0] - 1) ** 2 + 5 * (theta[1:] ** 2).sum()
        grad = np.r_[(x * delta).sum() + 24 * (theta[0] - 1), delta.sum(0) + 10 * theta[1:]]
        return val, grad

    opt = minimize(loss, np.r_[1.0, np.zeros(x.shape[1])], jac=True, method="L-BFGS-B")
    assert opt.success
    return softmax(np.log(test.clip(min=1e-12)) * opt.x[0] + opt.x[1:], axis=1)


def retarget(p, y, test):
    from inletrole16 import fit
    from scipy.special import logit

    def design(v):
        short = v[:, :2].sum(1).clip(1e-6, 1 - 1e-6)
        mass = v[:, 2:6].sum(1).clip(1e-6, 1 - 1e-6)
        return np.c_[np.ones(len(v)), logit(mass), logit(short), np.maximum(0, mass - 0.25) * 5], mass

    x, base = design(p)
    beta = fit(x, ((y >= 2) & (y < 6)).astype(float), 15, logit(base))
    z, prior = design(test)
    ratio = expit(logit(prior) + z @ beta)
    q = test.copy()
    mask = np.isin(np.arange(7), [2, 3, 4, 5])
    q[:, mask] *= (ratio / q[:, mask].sum(1))[:, None]
    q[:, ~mask] *= ((1 - ratio) / q[:, ~mask].sum(1))[:, None]
    return q


def build(split):
    d, h = development()[:2]
    t = core()
    r = t["r"]
    n = len(r)
    with np.load(OUT / "estuaryrole-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        task = labels(f)
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    fields, sign, current = features(d, h, t)
    inner = pd.factorize(d.series.iloc[r])[0] % 3
    out = {}
    seen = np.zeros(n, int)
    y = task["role"]
    hit = task["hit"]
    for k, (a, b) in enumerate(groups):
        assert not np.any(a & b)
        seen[b] += 1

        def save(key, val, b=b):
            assert val.shape[0] == b.sum()
            out.setdefault(key, np.zeros((n, val.shape[1])))[b] = val

        forms = design(fields, sign, a)
        x = forms["forward"]
        for name, v in forms.items():
            save("q_" + name, softmax_fit(v[a], y[a], v[b]))
        # Predict opening times from current cues, integrating over all
        # hypothetical future timing bins for each held prediction.
        for label in ("line", "aim"):
            clock = task[label]
            w = gate(x, a, b, clock, current[label])
            base = gate(forms["static"], a, b, clock, current[label])
            save(label + "_full", w)
            save(label + "_static", base)
            full, reverse = conditional(x, a, b, y, clock, w)
            save("q_" + label, full)
            save("q_" + label + "_reverse", reverse)
            dmg, _ = conditional(x, a, b, hit, clock, w)
            save("h_" + label, dmg)
        for name in ("static", "forward"):
            v = forms[name]
            save("h_" + name, softmax_fit(v[a], hit[a], v[b]))
        forecast = np.zeros((n, 7))
        for j in range(3):
            left = a & (inner != j)
            right = a & (inner == j)
            if right.any():
                v = design(fields, sign, left)["forward"]
                forecast[right] = softmax_fit(v[left], y[left], v[right])
        save("q_scale", calibrate(forecast[a], y[a], out["q_forward"][b]))
        save("q_target", retarget(forecast[a], y[a], out["q_forward"][b]))
        if k % 25 == 0:
            print(split, k, len(groups), flush=True)
    np.testing.assert_array_equal(seen, use.astype(int))
    out["q_pool"] = (out["q_scale"] + out["q_aim"] + out["q_line"]) / 3
    for v in out.values():
        np.testing.assert_allclose(v[use].sum(1), 1, atol=1e-7)
    temp = path(split).with_suffix(".new.npz")
    np.savez(temp, r=r[use], **{k: v[use] for k, v in out.items()})
    temp.replace(path(split))


def rank_band(frame, pick, correct, baseline, cut):
    # Resample entire series, re-selecting the top K slots in each draw.
    code = pd.factorize(frame.series)[0]
    groups = np.max(code) + 1
    draws = np.random.default_rng(16).multinomial(groups, np.full(groups, 1 / groups), size=3000)

    def precision(order, hits):
        size = min(len(order), 6 * cut)
        counts = draws[:, code[order[:size]]]
        if counts.sum(1).min() < cut:
            size = len(order)
            counts = draws[:, code[order]]
        remaining = cut - (np.cumsum(counts, axis=1) - counts)
        chosen = np.minimum(counts, np.maximum(remaining, 0))
        assert np.all(chosen.sum(1) == cut)
        return (chosen @ hits[order[:size]]) / cut

    diff = precision(pick, correct) - precision(*baseline)
    return np.quantile(diff, [0.025, 0.975])


def summary(d, split):
    with np.load(path(split)) as f:
        z = dict(f)
    with np.load(OUT / "estuaryrole-local.npz") as f:
        r = z["r"]
        idx = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][idx], r)
        labels0 = {k: f[k][idx] for k in ["aim", "line", "damage", "kill", "direction", "dry"]}
    with np.load(previous(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        former = f["timed"][:, 2:4]
        old = f["late"][:, :2]
        static = f["late_static"][:, :2]
    with np.load(OUT / "deltarole-local.npz") as f:
        forecast = f["probe"][idx, 0, :, :, :, 0].any((1, 2, 3))
        unhurt = ~f["prior"][idx].any(1)
        won = d.win.to_numpy()[r] == (f["s"][idx] < 5)
        ticks = f["tick"][idx]
        actors = np.column_stack([f["s"][idx], f["ally"][idx]])
    frame = d.iloc[r]
    all_rows = r >= 0
    n = len(r)
    y = labels(labels0)
    k = labels0["kill"]
    hit = labels0["damage"]
    who = labels0["direction"]
    line = labels0["line"]
    aim = labels0["aim"]
    hidden = line > 0
    reached = forecast & hidden
    rows = []

    def compare(scope, mask, task, bank, pairs):
        w = np.full(mask.sum(), 1 / mask.sum())
        before = np.column_stack([bank[a][mask] for a, b in pairs])
        after = np.column_stack([bank[b][mask] for a, b in pairs])
        fields = intervals(frame.iloc[mask], w, before - after)
        fields.update(base=w @ before, score=w @ after, gain=w @ (before - after))
        for i, (a, b) in enumerate(pairs):
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task=task,
                    ref=a,
                    model=b,
                    n=mask.sum(),
                    **{k: v[i] for k, v in fields.items()},
                )
            )

    def brier(v, target):
        return ((v - np.eye(v.shape[1])[target]) ** 2).sum(1)

    qs = {name[2:]: p for name, p in z.items() if name.startswith("q_")}
    hs = {name[2:]: p for name, p in z.items() if name.startswith("h_")}
    pairs = (
        [(model, "forward") for model in ("static", "history", "reverse", "peer")]
        + [("forward", model) for model in ("aim", "line", "pool", "scale", "target")]
        + [("static", "line"), ("aim_reverse", "aim"), ("line_reverse", "line"), ("aim", "line"), ("scale", "target")]
    )
    compare("all", all_rows, "seven", {name: brier(v, y["role"]) for name, v in qs.items()}, pairs)
    compare(
        "all",
        all_rows,
        "nll",
        {name: -np.log(v[np.arange(n), y["role"]].clip(min=1e-15)) for name, v in qs.items()},
        pairs,
    )
    two = {name: v[:, 2:4] for name, v in qs.items()}
    two.update(former=former, short=old, short_static=static)
    three = {name: v[:, 2:4] + v[:, 4:6] for name, v in qs.items()}
    for width, bank in [(128, two), (192, three)]:
        chosen = (k >= 64) & (k <= width)
        upcoming = np.where(chosen, who, 2)
        period = "2s" if width == 128 else "3s"
        tests = pairs + (
            [
                ("former", "line"),
                ("former", "forward"),
                ("former", "scale"),
                ("short", "line"),
                ("short_static", "static"),
            ]
            if width == 128
            else []
        )
        compare(
            "all",
            all_rows,
            "direction_" + period,
            {name: brier(np.c_[v, 1 - v.sum(1)], upcoming) for name, v in bank.items()},
            tests,
        )
        loss = {name: (v.sum(1) - chosen) ** 2 for name, v in bank.items()}
        compare("all", all_rows, "kill_" + period, loss, tests)
        if width == 192:
            for scope, mask in [("hidden", hidden), ("opening", reached), ("quiet", unhurt & hidden)]:
                compare(scope, mask, "kill_3s", loss, tests[:7])
        needed = (hit >= 64) & (hit <= width)
        compare(
            "all",
            all_rows,
            "damage_" + period,
            {name: (v[:, 1 : (2 if width == 128 else 3)].sum(1) - needed) ** 2 for name, v in hs.items()},
            [("static", "forward"), ("forward", "line"), ("forward", "aim"), ("static", "line")],
        )
    for name in ("line", "aim"):
        bank = {k: z[name + "_" + k] for k in ("full", "static")}
        subset = labels0[name] > 0
        compare("unseen", subset, name + "_time", {k: brier(v, y[name]) for k, v in bank.items()}, [("static", "full")])
        compare(
            "unseen",
            subset,
            name + "_late",
            {k: (v[:, 3:6].sum(1) - ((labels0[name] >= 64) & (labels0[name] <= 192))) ** 2 for k, v in bank.items()},
            [("static", "full")],
        )
    if split != "strict":
        return rows
    # Diagnosis only. Did a third player kill either participant by gun?
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    other = np.zeros((n, 2), bool)
    for q, (anchor, tick, (shooter, helper)) in enumerate(zip(key, ticks, actors, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [anchor, anchor + 1])
        _, stamp, actor, victim, gun, kind, _ = log[lo:hi].T
        active = (stamp > tick) & (stamp <= tick + 192) & (kind == 1) & (actor >= 0) & (gun == 1)
        for side, (person, opponent) in enumerate(((shooter, helper), (helper, shooter))):
            other[q, side] = np.any(active & (victim == person) & (actor != opponent) & (actor // 5 != person // 5))
    rounds = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    quiet = unhurt & hidden

    def first(ids):
        order = ids[np.argsort(ticks[ids], kind="stable")]
        chosen = order[np.unique(rounds[order], return_index=True)[1]]
        assert np.unique(rounds[chosen]).size == len(chosen)
        return chosen

    def rank(task, candidates, when, bound, oriented=False):
        baseline = None
        timely = (when >= 64) & (when <= bound)
        for name, probs in candidates.items():
            pred = probs.max(1) if oriented else probs.sum(1)
            correct = probs.argmax(1) == who if oriented else np.ones(n, bool)
            hits = correct & timely
            order = np.argsort(-pred, kind="stable")
            if baseline is None:
                baseline = (order, hits)
            windows = [("top100", order[:100]), ("top300", order[:300]), ("threshold_30", np.flatnonzero(pred >= 0.3))]
            if task in ("either_192", "named_192"):
                windows.extend(
                    [
                        ("quiet100", order[quiet[order]][:100]),
                        ("first_quiet30", first(np.flatnonzero((pred >= 0.3) & quiet))),
                    ]
                )
            for scope, ids in windows:
                if not len(ids):
                    continue
                summary = dict(
                    split=split,
                    scope=scope,
                    task=task,
                    model=name,
                    n=len(ids),
                    positive=hits[ids].sum(),
                    observed=hits[ids].mean(),
                    forecast=pred[ids].mean(),
                    false_calls=(~hits[ids]).sum(),
                    too_soon=(when[ids] < 64).sum(),
                    no_event=(when[ids] > bound).sum(),
                    wrong_way=(timely[ids] & ~correct[ids]).sum(),
                    median_lead=np.median(when[ids][hits[ids]]) / 64 if hits[ids].any() else np.nan,
                    pre_damage=(hits[ids] & (hit[ids] >= 64) & unhurt[ids]).sum(),
                    hidden=(hits[ids] & hidden[ids]).sum(),
                )
                assert summary["false_calls"] == summary["too_soon"] + summary["no_event"] + summary["wrong_way"]
                if task == "either_192":
                    missed = ids[k[ids] > 192]
                    summary.update(
                        no_kill_hit=(hit[missed] <= 192).sum(),
                        no_kill_line_only=((hit[missed] > 192) & (line[missed] <= 192)).sum(),
                        no_kill_neither=((hit[missed] > 192) & (line[missed] > 192)).sum(),
                        no_kill_other=other[missed].any(1).sum(),
                    )
                    assert (
                        sum(summary[name] for name in ("no_kill_hit", "no_kill_line_only", "no_kill_neither"))
                        == summary["no_event"]
                    )
                if scope == "top100" and name != "static":
                    low, high = rank_band(frame, order, hits, baseline, 100)
                    summary.update(
                        ref="static",
                        gain=hits[ids].mean() - baseline[1][baseline[0][:100]].mean(),
                        series_low=low,
                        series_high=high,
                    )
                rows.append(summary)

    models = ("static", "history", "forward", "reverse", "peer", "line", "aim", "pool", "scale", "target")
    for end, source in [(128, two), (192, three)]:
        names = models + (("former",) if end == 128 else ())
        candidates = {key: source[key] for key in names}
        for directional in (False, True):
            rank(("named_" if directional else "either_") + str(end), candidates, k, end, directional)
    rank("first_damage", {name: hs[name][:, 1:3] for name in ("static", "forward", "aim", "line")}, hit, 192)
    for name in ("line", "aim"):
        rank(name + "_appearance", {k: z[name + "_" + k][:, 3:6] for k in ("static", "full")}, labels0[name], 192)
    for scope, mask in [("all", all_rows), ("hidden", hidden), ("opening", reached), ("quiet", unhurt & hidden)]:
        for task, clock in [("line", line), ("angle", aim), ("injury", hit), ("duel", k)]:
            for name, sel in [("before", clock < 64), ("late", (clock >= 64) & (clock <= 192)), ("none", clock > 192)]:
                ids = mask & sel
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        task=task,
                        model=name,
                        n=mask.sum(),
                        positive=ids.sum(),
                        observed=ids.sum() / mask.sum(),
                        round_win=won[ids].mean() if ids.any() else np.nan,
                    )
                )
        for name, direction in [("trade", 0), ("repeat", 1)]:
            ids = mask & (k >= 64) & (k <= 192) & (who == direction)
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task="duel_late",
                    model=name,
                    n=mask.sum(),
                    positive=ids.sum(),
                    observed=ids.sum() / mask.sum(),
                    round_win=won[ids].mean() if ids.any() else np.nan,
                )
            )
    return rows


def score():
    d = development()[0]
    frame = pd.DataFrame([row for split in SPLITS for row in summary(d, split)])
    frame.to_csv(OUT / "estuaryrole.csv", index=False, float_format="%.10f")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parse", type=int)
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.parse is not None:
        parse(args.parse)
        return
    if args.grid:
        grid()
        return
    if args.split:
        build(args.split)
        return
    if not args.score:
        parse(None)
        grid()
        for split in SPLITS:
            build(split)
    score()


if __name__ == "__main__":
    main()
