"""Value the fate of the most exposed remaining teammate, development only.

The pause is 32 ticks after the first opposing gun kill in a regular
five-second preplant window. Both the shooter and reefrole's helper are
still alive. Forecast which team wins the round. Use exact poses at the
pause and a static approximation to each site's footprint. The training
target can use a state at +128 ticks. Inference never sees that state. The first kill here need not be the
first loss of the round. The forecast uses a previously selected teammate
of the victim. Never choose that teammate using later actions.

Trade means the helper kills the original shooter by firearm through
+128. Repeat is the reverse. Otherwise score another helper death or
survival. Trades take priority over a subsequent death. These are joint
associations. Differences in round prospects do not estimate effects of
intervening on a player's action.

Simple uses the live roster, resources, map and clock. Pressure adds
current C4 and radar-based approximate site routes. Transfer fits that
state on regular training clocks. Roster corrects those logits on the
+32 task. Direct adds all current individual interaction inputs.
Context learns separate values in training with modest adjustments for
gear, health and objective access, then integrates over every forecast
outcome. Actual fits common changes irrespective of who carries.
Student and soft average the winner and an estimate from +128 as a
training target. If already over, keep the winner. The single missing
+128 pose uses the preceding tick. All +32 poses are exact.

Fresh uses observed current poses and events. Near omits all aim, ray
and direct contact terms. Angle adds aim, line adds wall and approximate
smoke tests. Quiet removes emitted events from fresh. Rotate changes the
two personal feature vectors to those of live peers. Flip swaps only
trade and repeat probability. Pool halves fresh with the old balanced
reefrole probabilities. Static rays and flash approximations are proxies
for opportunity, not evidence of player perception.

Clock scores weight pauses equally. Rounds weight series then rounds
then pauses. Intervals resample series holding forecasts fixed. Value
rows give the empirical rate, model rate (risk), realized-branch sample
forecast and average over all poses (marginal), plus the forecast average
weighted by predicted branch probability (integrated). Direction is
retrospective among the resolved pairs. Top K is a separate ranking
diagnostic per task, call includes direction and either ignores it.
The exploratory target model requests >=1 second lead, i.e. a decisive
interaction 64..96 ticks after the landmark. Compare it with ordinary
probabilities rescaled by the late fraction in training. All windows and
development splits overlap. High-confidence diagnostics are exploratory.
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from firstrike16 import I, J
from gaplivecache16 import FIELDS
from gapradar16 import sites
from history16 import OUT, development, load_forecasts
from order16 import weights
from pairpaths16 import graph
from reefrole16 import path as reef
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from tidetail16 import intervals
from volleyfirst16 import folds
from volleygrid16 import read
from zones16 import ZONE, DemoParser, sources

OFF = np.array([-1, 0, 16, 32, 128])
DIR = OUT / "inletrole_local"
SPLITS = ("strict", "maps", "teams", "extra")


def timing():
    g = read()
    with np.load(reef("strict")) as f:
        r = f["32__r"]
        ally = f["32__h"]
        role = f["32__y"]
    idx = np.searchsorted(g["r"], r)
    np.testing.assert_array_equal(g["r"][idx], r)
    k = g["k"][idx]
    assert np.all(k >= 0)
    return dict(r=r, ally=ally, role=role, s=I[k], v=J[k], lag=g["lead"][idx])


def extract(path, name, d, r, h, lag):
    bounds = np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz"))["rounds"]
    start, end = bounds[d["round"].to_numpy() - 1].T
    origin = start + 64 * d.seconds.to_numpy(int)
    tick = origin + lag
    assert (tick + 32 < end).all()
    times = tick[:, None] + OFF
    # Query near-previous frames too in case of an isolated missing tick.
    requested = np.unique(np.r_[start, origin, times.ravel(), times.ravel() - 1])
    parser = DemoParser(str(path))
    cols = ["team_num", *FIELDS, "inventory", "active_weapon_name", ZONE]
    data = parser.parse_ticks(cols, ticks=requested.tolist())
    roster = data[data.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    x = np.zeros((len(d), len(OFF), 10, len(FIELDS) + 4), dtype="f")
    miss = np.zeros((len(d), len(OFF)), bool)
    for ix in d.groupby("round").indices.values():
        initial = roster.loc[start[ix[0]]]
        ids = [p for team in (2, 3) for p in sorted(initial.index[(initial.team_num == team) & (initial.health > 0)])]
        assert len(ids) == 10
        check = roster.reindex(pd.MultiIndex.from_product([origin[ix], ids]))
        np.testing.assert_array_equal(check.health.fillna(0).to_numpy().reshape(-1, 10), h[ix, -1, :, 5])
        sought = times[ix].copy()
        sel = (sought <= end[ix, None]) & ~np.isin(sought, roster.index.get_level_values("tick"))
        miss[ix] = sel
        sought[sel] -= 1
        state = roster.reindex(pd.MultiIndex.from_product([sought.ravel(), ids]))
        rec = state[FIELDS].copy()
        active = state.health > 0
        rec["carrier"] = active & state.inventory.map(lambda a: isinstance(a, list) and "C4 Explosive" in a)
        rec["inside"] = active & state[ZONE].eq(True)
        rec["equip"] = active & state.active_weapon_name.eq("C4 Explosive")
        rec["kit"] = active & state.inventory.map(lambda a: isinstance(a, list) and "Defuse Kit" in a)
        value = rec.fillna(0).to_numpy(dtype="f").reshape(len(ix), len(OFF), 10, -1)
        x[ix] = np.where((times[ix] <= end[ix, None])[:, :, None, None], value, 0)
    assert np.isfinite(x).all()
    return dict(r=r, x=x, tick=tick, remaining=end - tick, miss=miss)


def parse(shard):
    d, h = development()[:2]
    t = timing()
    r = t["r"]
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    DIR.mkdir(exist_ok=True)
    todo = {name: p for p, name in sources() if name in set(names)}
    assert len(todo) == len(set(names))
    for j, name in enumerate(sorted(todo)):
        if shard is not None and j % 4 != shard:
            continue
        q = np.flatnonzero(names == name)
        path = DIR / (name.replace("/", "_") + ".npz")
        if not path.exists():
            data = extract(todo[name], name, d.iloc[r[q]], r[q], h[r[q]], t["lag"][q])
            temp = path.with_suffix(".new.npz")
            np.savez_compressed(temp, **data)
            temp.replace(path)
        with np.load(path) as f:
            np.testing.assert_array_equal(f["r"], r[q])
        print(j, name, len(q), flush=True)


def routes(meta, x):
    n = len(x)
    result = np.zeros((n, 2, 2, 10), float)
    nav = np.zeros_like(result, dtype=bool)
    folder = Path.home() / ".awpy"
    info = json.loads((folder / "maps/map-data.json").read_text())
    for name, idx in meta.groupby("map").indices.items():
        tree, adj = graph(folder / "navs" / f"de_{name}.json")
        p = x[idx, :, :, :3]
        err, cell = tree.query(p)
        for col, footprint in enumerate(sites(name, tree.data, info["de_" + name])):
            dist = cKDTree(tree.data[footprint]).query(p)[0]
            length = dijkstra(adj.T, indices=footprint, min_only=True)[cell]
            use = np.isfinite(length) & (err < 180)
            result[idx, :, col] = np.where(use, np.maximum(length, dist), dist)
            nav[idx, :, col] = use
    return result, nav


def history(d, t):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[t["r"]]
    cues = np.zeros((len(key), 2, 10, 4))
    for q, (i, tick) in enumerate(zip(key, t["tick"], strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [i, i + 1])
        _, stamp, actor, victim, gun, kind, _ = log[lo:hi].T
        for k, upper in enumerate([0, 32]):
            active = (stamp <= tick + upper) & (stamp > tick + upper - 32)
            hit = active & (gun == 1) & (kind == 0)
            for col, persons in enumerate(
                [actor[active & (kind == 2) & (gun == 1)], actor[active & (kind == 3)], actor[hit], victim[hit]]
            ):
                cues[q, k, :, col] = np.bincount(persons[persons >= 0], minlength=10)
    return cues


def grid():
    from recoverfield16 import rays

    d = development()[0]
    t = timing()
    r = t["r"]
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    for name in sorted(set(names)):
        idx = np.flatnonzero(names == name)
        with np.load(DIR / (name.replace("/", "_") + ".npz")) as f:
            np.testing.assert_array_equal(f["r"], r[idx])
            for k in ("tick", "remaining", "x", "miss"):
                val = f[k]
                if k not in t:
                    t[k] = np.zeros((len(r), *val.shape[1:]), val.dtype)
                t[k][idx] = val
    row = np.arange(len(r))
    now = t["x"][:, 3]
    hp = now[:, :, 5]
    assert (hp[row, t["s"]] > 0).all() and (hp[row, t["ally"]] > 0).all()
    assert (hp[row, t["v"]] == 0).all()
    assert (now[:, :, 15].sum(1) <= 1).all()
    print(
        "clocks",
        len(r),
        "missing",
        t["miss"].sum(0),
        "carriers",
        now[:, :, 15].sum(),
        "planted",
        now[:, :, 13].max(1).sum(),
        "kit",
        now[:, :, 18].sum(),
        flush=True,
    )
    meta = d.iloc[r].reset_index(drop=True)
    t["clock"] = meta.seconds.to_numpy() + (t["lag"] + 32) / 64
    t["dist"], t["nav"] = routes(meta, t["x"][:, [3, 4]])
    t["cues"] = history(d, t)
    t["wall"], t["smoke"] = rays(meta, now, t["clock"])
    print("site fallback", ((~t["nav"][:, 0]) & (hp[:, None] > 0)).sum(), "rays", t["wall"].sum(), flush=True)
    np.savez_compressed(OUT / "inletrole-local.npz", **t)


def path(split):
    return OUT / f"inletrole-{split}-local.npz"


def norm(x, train):
    subset = x[train]
    return (x - subset.mean(0)) / subset.std(0).clip(min=0.001)


def fit(x, y, ridge, offset=0):
    """Small fractional-label ridge logistic model. The intercept is free."""
    beta = np.zeros(x.shape[1])
    penalty = np.eye(len(beta)) * ridge
    penalty[0, 0] = 0
    for _ in range(20):
        p = expit(offset + x @ beta)
        h = x.T @ (x * (p * (1 - p))[:, None]) + penalty
        step = np.linalg.solve(h, x.T @ (y - p) - penalty @ beta)
        beta += step
        if abs(step).max() < 1e-7:
            break
    assert abs(step).max() < 1e-5
    return beta


def common(x, clock, dist, c, arena):
    """Features available in regular and exact development poses."""
    live = x[:, :, 5] > 0
    hp, armor, gear = x[:, :, 5:8].transpose(2, 0, 1)
    count = live.reshape(len(x), 2, 5).sum(2)
    nt, nc = count.T
    n = count.sum(1).clip(min=1)
    delta = nt - nc
    planted = x[:, :, 13].max(1) > 0
    late = np.exp((np.minimum(clock, 115) - 115) / 16) * (~planted)

    def team(v):
        return (live * v).reshape(len(x), 2, 5).sum(2)

    def gap(v):
        a, b = team(v).T
        return a - b

    mean = team(gear) / count.clip(min=1)
    strength = (0.6 + 0.4 * np.sqrt(hp / 100)) * (0.5 + 0.5 * (gear / 4500).clip(0, 1.4))
    material = gap(strength)
    basic = np.c_[
        nt,
        nc,
        delta,
        delta / n,
        np.tanh(delta),
        gap(hp),
        gap(armor),
        gap(gear),
        gap(gear >= 3000),
        mean,
        count.min(1),
        clock,
        late,
        planted,
        material,
        material / n,
        np.tanh(material),
        delta * mean.min(1),
        delta * count.min(1),
        late * nt,
        late * nc,
        nt * planted,
        nc * planted,
        planted * clock,
        arena,
    ]
    # Measure both attacking routes, including the best approach by the carrier.
    close = np.exp(-dist / 650) * live[:, None]
    push = close[:, :, :5].sum(2)
    defense = close[:, :, 5:].sum(2)
    diff = push - defense
    holder = (c[:, None] * close).sum(2)
    held = c.any(1)
    support = (holder * diff).sum(1)
    isolated = ((holder[:, :, None] - close).clip(min=0) * live[:, None]).sum((1, 2))
    pressure = np.c_[
        push.max(1),
        push.min(1),
        defense.max(1),
        defense.min(1),
        diff.max(1),
        diff.min(1),
        held,
        holder.max(1),
        support,
        isolated,
        held * late,
        holder.max(1) * late,
        np.exp(-dist[:, :, :5].min((1, 2)) / 500),
        gap(strength * np.exp(-dist.min(1) / 700)),
    ]
    return np.c_[basic, pressure].astype(float), basic.shape[1]


def reactions(t):
    from competition16 import degrees
    from gapfresh16 import rotate
    from gapliveview16 import flash_estimate

    x = t["x"][:, :4].astype(float)
    now = x[:, 3]
    past = x[:, 1]
    live = now[:, :, 5] > 0
    n = len(x)
    i = t["s"]
    j = t["ally"]
    row = np.arange(n)
    side = i // 5
    sign = 1 - 2 * side
    wall = t["wall"] & ~t["smoke"]
    flash = flash_estimate(x[..., 14], -OFF[:4])[:, -1].clip(0, 1)
    valid = live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    pressure = np.exp(-degrees(now) / 22) * valid
    contact = wall * valid
    old = np.exp(-degrees(past) / 22) * valid
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (flash < 0.1)
    near = np.exp(-np.linalg.norm(now[:, None, :, :3] - now[:, :, None, :3], axis=3) / 900) * valid
    power = (0.2 + 0.8 * ready[:, :, None]) * (0.2 + 0.8 * pressure) * (0.4 * near + 0.6 * contact)
    total = power.sum(2)
    threat = power.sum(1)
    liveall = live[:, :, None] & live[:, None, :]
    peers = liveall & ~valid & ~np.eye(10, dtype=bool)
    proximity = np.exp(-np.linalg.norm(now[:, None, :, :3] - now[:, :, None, :3], axis=3) / 500)
    cover = (peers * proximity).max(2)
    pos = np.exp(-t["dist"][:, 0].min(1) / 650)
    velocity = np.linalg.norm(now[:, :, :3] - past[:, :, :3], axis=2)
    hp = now[:, :, 5] / 100
    gear = now[:, :, 7] / 4500
    injury = (past[:, :, 5] - now[:, :, 5]) / 100
    cue = t["cues"][:, 1]
    opened = t["cues"][:, 0]

    # Use shooting, steps, direct damage and survival of OTHER players too.
    def difference(value):
        a, b = (value * live).reshape(n, 2, 5).sum(2).T
        return sign * (a - b)

    generic = np.column_stack(
        [
            difference(v)
            for v in [
                ready,
                flash,
                cover,
                velocity,
                total,
                threat,
                threat * (1 - hp),
                total * pos,
                total * gear,
                pressure.max(2),
                contact.sum(2),
                power.max(2),
                now[:, :, 16],
                now[:, :, 17],
                injury,
                cue[:, :, 0],
                cue[:, :, 1],
                cue[:, :, 2],
                cue[:, :, 3],
            ]
        ]
    )

    def personal(a, b):
        vectors = []
        for shooter, target in [(a, b), (b, a)]:
            k = (row, shooter)
            pair = (row, shooter, target)
            vectors.append(
                np.c_[
                    hp[k],
                    injury[k],
                    gear[k],
                    flash[k],
                    ready[k],
                    velocity[k],
                    cover[k],
                    pos[k],
                    now[k][:, 15],
                    cue[k],
                    opened[k][:, [0, 2]],
                    pressure[pair],
                    old[pair],
                    contact[pair],
                    t["smoke"][pair],
                    power[pair],
                    threat[k] - power[row, target, shooter],
                    total[k] - power[pair],
                ]
            )
        return np.c_[near[row, a, b], t["lag"] / 64, *vectors]

    rotate_id = rotate(live)
    who = personal(i, j)
    wrong = personal(rotate_id[row, i], rotate_id[row, j])
    influence = np.c_[
        hp[row, i], hp[row, j], gear[row, i], gear[row, j], now[row, i, 15], now[row, j, 15], pos[row, i], pos[row, j]
    ]
    return generic, who, wrong, influence


def inputs(d, h, t):
    x = t["x"]
    r = t["r"]
    meta = pd.get_dummies(d["map"]).to_numpy(float)
    with np.load(OUT / "pressgrid-local.npz") as f:
        raw, k = common(h[:, -1], d.seconds.to_numpy(), f["dist"][:, :, -1, :, 0], f["carrier"], meta)
    here, width = common(x[:, 3], t["clock"], t["dist"][:, 0], x[:, 3, :, 15] > 0, meta[r])
    future, _ = common(x[:, 4], t["clock"] + 1.5, t["dist"][:, 1], x[:, 4, :, 15] > 0, meta[r])
    assert k == width
    assert np.isfinite(raw).all() and np.isfinite(here).all() and np.isfinite(future).all()
    return raw, here, future, width, reactions(t)


def softmax_fit(x, y, test):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*C.*deprecated", category=FutureWarning)
        model = LogisticRegression(C=0.012, solver="lbfgs", max_iter=140).fit(x, y)
    assert model.n_iter_.max() < 140
    return model.predict_proba(test)


def intercept(x):
    return np.column_stack([np.ones(len(x)), x])


def branches(role, traits):
    # Four mutually exclusive semantic outcomes. Allow different values
    # depending on the weapon/resources and C4 carried by these players.
    base = np.c_[np.eye(4) * 2, [-4, 4, 2.5, 0]]
    term = np.broadcast_to(base, (len(role), *base.shape))
    mask = np.zeros((4, 8))
    mask[0, ::2] = -1
    mask[1, 1::2] = 1
    mask[2, 1::2] = 1
    return np.concatenate([term, 1.4 * mask[None] * traits[:, None, :]], 2)


def build(split):
    d, h = development()[:2]
    with np.load(OUT / "inletrole-local.npz") as f:
        t = dict(f)
    raw, here, future, width, reaction = inputs(d, h, t)
    generic, who, wrong, influence = reaction
    sign = np.where(t["s"] < 5, 1.0, -1.0)
    r = t["r"]
    role = t["role"]
    n = len(r)
    outcome = d.win.to_numpy(float)
    win = (outcome[r] == (sign == 1)).astype(float)
    use0, groups = folds(d, np.arange(len(d)), len(load_forecasts()[0]), split)
    use = use0[r]
    loc = np.cumsum(use) - 1
    with np.load(reef(split)) as f:
        np.testing.assert_array_equal(r[use], f["32__r"])
        np.testing.assert_array_equal(role[use], f["32__y"])
        qs = {k: f["32__" + k] for k in ("balanced", "full", "old", "frozen", "wrong", "hp")}
        hot = f["32__hot"]
    with np.load(reef("strict")) as f:
        np.testing.assert_array_equal(r, f["32__r"])
        lead = f["32__lead"]
        clean = f["32__noduel"]
    delayed = np.where((role < 2) & (lead >= 64), role, 2)
    early = {k: np.zeros((use.sum(), 3)) for k in ("target", "prior")}
    value = {}
    direct = {}
    seen = np.zeros(n, int)
    for step, (aa, bb) in enumerate(groups):
        a, b = aa[r], bb[r]
        if not b.any():
            continue
        assert not (a & b).any()
        seen[b] += 1
        ids = loc[b]
        y = win[a]
        # Transfer a state estimator trained on all available regular
        # training clocks. No test-series, event, map or team in strict fits.
        train = raw[aa]
        m = train.mean(0)
        scale = train.std(0).clip(0.05)
        beta = fit(intercept((train - m) / scale), outcome[aa], 120)
        prior = (intercept(((here - m) / scale).clip(-8, 8)) @ beta) * sign
        teacher = expit((intercept(((future[a] - m) / scale).clip(-8, 8)) @ beta) * sign[a])
        final = t["remaining"][a] <= 128
        teacher = np.where(final, y, teacher)
        soft = 0.5 * (y + teacher)

        def save(name, p, ids=ids):
            direct.setdefault(name, np.zeros(use.sum()))[ids] = p

        save("transfer", expit(prior[b]))
        status = norm(here, a).clip(-5, 5) * sign[:, None]
        for name, limit in (("simple", width), ("pressure", here.shape[1])):
            x = intercept(np.c_[sign, status[:, :limit]])
            save(name, expit(x[b] @ fit(x[a], y, 130)))
        present = norm(generic, a).clip(-5, 5)
        match = norm(who, a).clip(-5, 5)
        decoy = norm(wrong, a).clip(-5, 5)
        state = intercept(np.c_[prior, sign, 0.45 * status])
        contact = np.c_[state, 0.36 * present, 0.28 * match]
        # Penalize deviations from the generic log odds, rather than
        # shrinking the roster strength estimate itself toward zero.
        for name, x, target in (("roster", state, y), ("direct", contact, y), ("soft", contact, soft)):
            co = fit(x[a], target, 100, prior[a])
            save(name, expit(x[b] @ co + prior[b]))
        for name, duels in (("fresh", match), ("rotate", decoy)):
            x = np.c_[status * 0.45, present * 0.8, duels]
            qs.setdefault(name, np.zeros((use.sum(), 4)))[ids] = softmax_fit(x[a], role[a], x[b])
        # Ablate exact current cues and lines, refitting at each step.
        assert match.shape[1] == 46 and present.shape[1] == 19
        current = np.r_[0:4, 12:19]
        common = np.r_[0:5, 8:15]
        local = np.r_[0:15]

        def select(block, match=match):
            return match[:, np.r_[0, 1, 2 + block, 24 + block]]

        forms = dict(
            vital=np.c_[present[:, current] * 0.8, select(common)[:, 1:]],
            near=np.c_[present[:, current] * 0.8, select(local)],
            angle=np.c_[present[:, current] * 0.8, select(np.r_[0:17])],
            line=np.c_[present[:, current] * 0.8, select(np.r_[0:15, 17:19])],
            quiet=np.c_[present[:, :15] * 0.8, select(np.r_[0:9, 15:22])],
        )
        for name, v in forms.items():
            xx = np.c_[status * 0.45, v]
            qs.setdefault(name, np.zeros((use.sum(), 4)))[ids] = softmax_fit(xx[a], role[a], xx[b])
        compact = np.c_[status * 0.3, present * 0.5, match * 0.65]
        early["target"][ids] = softmax_fit(compact[a], delayed[a], compact[b])
        early["prior"][ids] = np.bincount(delayed[a], minlength=3) / a.sum()
        qs.setdefault("freq", np.zeros((use.sum(), 4)))[ids] = np.bincount(role[a], minlength=4) / a.sum()
        terms = branches(role, norm(influence, a).clip(-4, 4))
        for name, target, x, span in (
            ("actual", y, contact, 5),
            ("context", y, contact, 13),
            ("student", soft, contact, 13),
            ("weak", y, state, 13),
        ):
            extra = terms[:, :, :span]
            xx = np.c_[x[a], extra[np.where(a)[0], role[a]]]
            co = fit(xx, target, 100, prior[a])
            s = x[b] @ co[:-span] + prior[b]
            value.setdefault(name, np.zeros((use.sum(), 4)))[ids] = expit(s[:, None] + extra[b] @ co[-span:])
        if step % 25 == 0:
            print(split, step, len(groups), flush=True)
    np.testing.assert_array_equal(seen, use)
    qs["flip"] = qs["fresh"][:, [1, 0, 2, 3]]
    qs["pool"] = 0.5 * (qs["balanced"] + qs["fresh"])
    qs["reverse"] = qs["pool"][:, [1, 0, 2, 3]]
    for q in qs.values():
        np.testing.assert_allclose(q.sum(1), 1, atol=1e-7)
    for name, vals in value.items():
        for key, q in qs.items():
            direct[name + "_" + key] = (vals * q).sum(1)
    direct["half"] = (direct["context_pool"] + direct["direct"]) * 0.5
    direct["student_half"] = (direct["student_pool"] + direct["soft"]) * 0.5
    assert all(((p >= 0) & (p <= 1)).all() for p in direct.values())
    np.savez(
        path(split),
        r=r[use],
        hot=hot,
        clean=clean[use],
        lead=lead[use],
        early=early["target"],
        prior=early["prior"],
        win=win[use],
        role=role[use],
        **{"p_" + k: v for k, v in direct.items()},
        **{"q_" + k: v for k, v in qs.items()},
        **{"v_" + k: v for k, v in value.items()},
    )


def summary(d, split):
    with np.load(path(split)) as f:
        z = dict(f)
    p = {k[2:]: v for k, v in z.items() if k.startswith("p_")}
    q = {k[2:]: v for k, v in z.items() if k.startswith("q_")}
    r = z["r"]
    frame = d.iloc[r]
    win = z["win"]
    y = z["role"]
    early = z["lead"] >= 64
    n = len(r)
    rows = []

    def compare(keep, scope, task, bank, comparisons, weighted=False):
        meta = frame.iloc[keep]
        w = weights(meta) if weighted else np.full(len(meta), 1 / len(meta))
        old = np.column_stack([bank[a][keep] for a, b in comparisons])
        new = np.column_stack([bank[b][keep] for a, b in comparisons])
        gain = old - new
        fields = intervals(meta, w, gain)
        fields.update(base=w @ old, score=w @ new, gain=w @ gain)
        for j, (a, b) in enumerate(comparisons):
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    n=len(meta),
                    task=task,
                    ref=a,
                    model=b,
                    **{k: v[j] for k, v in fields.items()},
                )
            )

    wpairs = [
        ("simple", "pressure"),
        ("pressure", "roster"),
        ("transfer", "roster"),
        ("roster", "direct"),
        ("roster", "weak_fresh"),
        ("direct", "soft"),
        ("direct", "weak_pool"),
        ("direct", "actual_fresh"),
        ("direct", "half"),
        ("direct", "student_pool"),
        ("direct", "student_fresh"),
        ("direct", "context_pool"),
        ("direct", "context_fresh"),
        ("soft", "student_pool"),
        ("soft", "student_fresh"),
        ("soft", "student_half"),
        ("actual_fresh", "context_fresh"),
        ("context_pool", "context_fresh"),
        ("context_fresh", "student_fresh"),
    ] + [
        ("context_" + k, "context_fresh")
        for k in ("balanced", "freq", "frozen", "full", "wrong", "rotate", "flip", "near", "angle", "line", "quiet")
    ]
    one = r >= 0
    losses = {name: (prob - win) ** 2 for name, prob in p.items()}
    compare(one, "clocks", "win", losses, wpairs)
    compare(one, "rounds", "win", losses, wpairs, True)
    compare(
        one, "clocks", "win_log", {k: -np.log(np.where(win, v, 1 - v).clip(min=1e-12)) for k, v in p.items()}, wpairs
    )
    rpairs = [
        (k, "fresh") for k in ("balanced", "full", "rotate", "old", "vital", "near", "angle", "line", "quiet", "pool")
    ] + [("vital", "near"), ("near", "angle"), ("near", "line"), ("full", "balanced")]
    prob = np.eye(4)[y]
    role = {k: np.square(p0 - prob).sum(1) for k, p0 in q.items()}
    log = {k: -np.log(p0[np.arange(n), y].clip(min=1e-12)) for k, p0 in q.items()}
    side = {k: np.square(p0[:, 0] / p0[:, :2].sum(1) - (y == 0)) for k, p0 in q.items()}
    pair = {k: np.square(p0[:, :2].sum(1) - (y < 2)) for k, p0 in q.items()}
    compare(one, "clocks", "role", role, rpairs)
    compare(one, "clocks", "role_log", log, rpairs)
    compare(one, "clocks", "duel", pair, rpairs)
    compare(y < 2, "resolved", "direction", side, rpairs)
    for scope, keep in (("hot", z["hot"]), ("no_hit", z["clean"])):
        compare(keep, scope, "role", role, rpairs[:9])
        compare(
            keep,
            scope,
            "win",
            losses,
            [("roster", "direct"), ("direct", "context_fresh"), ("context_rotate", "context_fresh")],
        )
    # Direction-independent follow-up alerts. Early model names
    # events 64..96 ticks after the landmark. Top K is a ranking
    # comparison with common coverage, not a deployment threshold.
    actual = (y < 2) & early
    late = {"prior": z["prior"], "target": z["early"]}
    for k in ("fresh", "balanced"):
        factor = z["prior"][:, :2].sum(1) / q["freq"][:, :2].sum(1)
        chosen = q[k][:, :2] * factor[:, None]
        late[k] = np.column_stack([chosen, 1 - chosen.sum(1)])
    compare(
        one,
        "clocks",
        "late_duel",
        {k: (v[:, :2].sum(1) - actual) ** 2 for k, v in late.items()},
        [("prior", "target"), ("fresh", "target"), ("balanced", "target")],
    )
    if split != "strict":
        return rows
    for key, task in enumerate(("trade", "repeat", "other_dead", "survived")):
        mask = y == key
        for name in ("balanced", "fresh", "rotate", "pool"):
            joint = z["v_context"][:, key]
            w = q[name][:, key]
            rows.append(
                dict(
                    split=split,
                    scope=task,
                    task="value",
                    model=name,
                    n=mask.sum(),
                    positive=win[mask].sum(),
                    observed=win[mask].mean(),
                    forecast=joint[mask].mean(),
                    marginal=joint.mean(),
                    risk=w.mean(),
                    rate=mask.mean(),
                    integrated=w @ joint / w.sum(),
                )
            )
    for name in ("direct", "roster", "context_fresh", "student_fresh", "context_flip", "context_rotate"):
        for scope, m in (
            ("all", one),
            ("low", p[name] < 0.3),
            ("middle", (p[name] >= 0.3) & (p[name] < 0.7)),
            ("high", p[name] >= 0.7),
        ):
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task="win_cal",
                    model=name,
                    n=m.sum(),
                    positive=win[m].sum(),
                    observed=win[m].mean(),
                    forecast=p[name][m].mean(),
                )
            )
    for name in ("balanced", "rotate", "fresh", "pool", "near", "angle", "line", "quiet", "target"):
        prob = (z["early"] if name == "target" else q[name])[:, :2]
        for oriented in (False, True):
            forecast = prob.max(1) if oriented else prob.sum(1)
            success = (prob.argmax(1) == y) if oriented else (y < 2)
            for k in (100, 300):
                idx = np.argsort(-forecast, kind="stable")[:k]
                hits = success[idx]
                any_event = hits.sum()
                if name == "target":
                    hits = hits & early[idx]
                event = idx[hits]
                rows.append(
                    dict(
                        split=split,
                        scope=f"top_{k}",
                        task=("late_" if name == "target" else "") + ("call" if oriented else "either"),
                        model=name,
                        n=k,
                        any_time=any_event,
                        positive=hits.sum(),
                        observed=hits.mean(),
                        forecast=forecast[idx].mean(),
                        false_calls=k - hits.sum(),
                        early=early[event].sum(),
                        median_seconds=np.median(z["lead"][event]) / 64 if len(event) else np.nan,
                    )
                )
    return rows


def score():
    d = development()[0]
    df = pd.DataFrame([row for split in SPLITS for row in summary(d, split)])
    df.to_csv(OUT / "inletrole.csv", index=False, float_format="%.10f")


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
