"""Preplant individual injury forecasts, development demos only.

At a regular clock, predict HP loss through a plant, live +15 second
roster or round end, whichever comes first. A nonfatal loss counts
only when the player is still alive at that checkpoint. Death and no
HP change both contribute zero to that target. Also forecast remaining
safe (alive without new HP loss), and separately fit the outcome among
checkpoint survivors. Never include survival or branch labels as inputs.
Use series bootstrap intervals with models held fixed. These exploratory
tests do not establish that a player heard, saw or reacted to an event.

At each branch 'hurt' is Brier for injury while surviving, 'safe'
is Brier for unhurt survival, 'amount' is squared error in HP points.
The '_alive' fits condition on survival. Product models multiply these
forecasts by the pre-existing anchorloss full survival forecast on
the same strict splits. 'Recorded' instead keeps all pauses, including
early round endings. There only positive player_hurt damage messages
count as harm, which can miss small losses (see audit). Intervals on
calls describe precision. Intervals on scores cover reference error
minus model error. All predictions exclude the held map, event and teams.

The nearest discharge is a proximity cue, not a verified near miss.
Use the latest shot per living enemy aged 32 to 95 ticks. Override
with the latest opposing firearm injury in that interval. Freeze
bearing at the last pre-event 8 Hz pose. 'After' compares movement
and yaw change over four pose steps, ending 24 to 31 ticks after
the cue. 'Before' uses the preceding four steps. 'Wrong' changes
the responding teammate. 'Assigned' preserves carrier identity and
only rotates among front or rear teammates on the inferred route.

"""

import numpy as np
import pandas as pd
from anchorgrid16 import labels
from commitjoint16 import data
from exactbridge16 import partners
from history16 import OUT, development
from passagegrid16 import read
from tandemcue16 import design, rotate_role


def events(d, g, z):
    r = g["r"]
    meta = read()
    np.testing.assert_array_equal(r, meta["r"])
    raw = np.load(OUT / "popfire-local.npz")["events"]
    raw = raw[(raw[:, 5] <= 2) & ((raw[:, 5] != 2) | (raw[:, 4] == 1))]
    full = np.zeros(len(d), int)
    full[r] = np.minimum(meta["remaining"], 64 * np.minimum(15, meta["delay"])).astype(int)
    assert (full >= 0).all()
    loss = np.zeros((len(d), 10), int)
    dead = np.zeros_like(loss, bool)
    earliest = np.full_like(loss, 999)
    shot = np.full_like(loss, 999)
    hit = np.full_like(loss, 999)
    actor = np.full_like(loss, -1)
    recent = np.zeros_like(loss)
    # Ages in [32,95] allow equal-duration pre/post controls, ending
    # no later than the current pause. Select the last discharge per source.
    sec = d.seconds.to_numpy()
    for name, u in d.groupby(d.series.astype(str) + "_" + d.demo).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / (name + ".npz"))["rounds"]
        for rnd, k in d.iloc[u].groupby("round").indices.items():
            ix = u[k]
            now = bounds[rnd - 1, 0] + sec[ix] * 64
            a, b = np.searchsorted(raw[:, 0], [ix.min(), ix.min() + 1])
            ev = raw[a:b]
            _, tick, i, j, gun, kind, hp = ev.T
            delay = tick - now[:, None]
            row, col = np.where((delay > 0) & (delay <= full[ix, None]) & (j >= 0) & (kind == 0) & (hp > 0))
            np.add.at(loss, (ix[row], j[col]), hp[col])
            np.minimum.at(earliest, (ix[row], j[col]), delay[row, col])
            row, col = np.where((delay > 0) & (delay <= full[ix, None]) & (j >= 0) & (kind == 1))
            dead[ix[row], j[col]] = True
            prior = (delay <= -32) & (delay >= -95) & (i >= 0) & (gun == 1)
            row, col = np.where(prior & (kind == 2))
            np.minimum.at(shot, (ix[row], i[col]), -delay[row, col])
            row, col = np.where(prior & (kind == 0) & (hp > 0) & (j >= 0) & (i // 5 != j // 5))
            np.add.at(recent, (ix[row], j[col]), hp[col])
            np.minimum.at(hit, (ix[row], j[col]), -delay[row, col])
            same = hit[ix[row], j[col]] == -delay[row, col]
            actor[ix[row[same]], j[col[same]]] = i[col[same]]
    live = g["live"]
    assert not (dead[r] & ~live).any()
    hp = np.rint(g["health"] * 100).astype(int)
    remain = (hp - loss[r]).clip(min=0) * ~dead[r]
    assert (remain[~live] == 0).all()
    valid = z["valid"]
    current = np.rint(z["hp"] * 100).astype(int)
    print(
        "mismatch",
        ((current != remain) & valid[:, None]).sum(),
        (dead[r] & z["alive"]).sum(),
        np.sum((remain == 0) & live & ~dead[r]),
        flush=True,
    )
    return dict(shot=shot[r], hit=hit[r], actor=actor[r], recent=recent[r], hp=hp, remain=remain, lead=earliest[r])


def directed(g, e):
    # A recorded gun hit 32..95 ticks ago takes precedence. Otherwise
    # choose the closest still-living discharger in that band at the
    # last pre-discharge pose, within 1,500 units. Selection never uses
    # its later harm. The angular cone is an alignment approximation.
    r = g["r"]
    live = g["live"]
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r]
    shot = e["shot"]
    count = np.load(OUT / "fireclock-local.npz")["counts"][r]
    np.testing.assert_array_equal(shot < 96, count[:, 1:3].any(1))
    select = np.full_like(shot, -1)
    a, b = np.where(live & (shot < 96))
    u = 15 - shot[a, b] // 8
    dist = np.full((len(r), 10, 10), np.inf)
    dist[a, :, b] = np.linalg.norm(pose[a, u, :, :3] - pose[a, u, b, None, :3], axis=2)
    dist[:, np.arange(10)[:, None] // 5 == np.arange(10) // 5] = np.inf
    ok = (dist.min(2) <= 1500) & live
    select[ok] = dist.argmin(2)[ok]
    hurt = live & (e["actor"] >= 0)
    select[hurt] = e["actor"][hurt]
    i, j = np.where(select >= 0)
    src = select[i, j]
    hit = hurt[i, j]
    age = np.where(hit, e["hit"][i, j], shot[i, src])
    k = 15 - age // 8
    assert (k >= 4).all() and (k <= 11).all()
    source = pose[i, k, src]
    player = pose[i, k, j]
    assert (player[:, 5] > 0).all()
    vec = source[:, :3] - player[:, :3]
    distance = np.linalg.norm(vec, axis=1)
    orient = vec[:, :2] / np.linalg.norm(vec[:, :2], axis=1, keepdims=True).clip(min=1)

    def heading(x):
        yaw = np.deg2rad(x[:, 3])
        return (np.stack([np.cos(yaw), np.sin(yaw)], 1) * orient).sum(1)

    aim = -heading(source)
    cone = aim >= np.cos(np.deg2rad(15))
    sight = np.load(OUT / "pastview-local.npz")["possible"][r]
    seen = sight[i, -1, src, j]
    then = sight[i, -1 - age // 32, src, j]

    def stack(*cols):
        mat = np.zeros((*live.shape, len(cols)), np.float32)
        mat[i, j] = np.column_stack(cols)
        return mat

    base = stack(
        np.ones(len(i)),
        hit,
        age / 64,
        np.exp(-distance / 800),
        aim,
        cone,
        heading(player),
        live[i, src],
        then,
        seen,
        e["recent"][i, j] / 100,
        count[i, -1, src] > 0,
        count[i, -1, j] > 0,
    )

    def response(w, t, vec2=orient):
        p = pose[i, t, w]
        q = pose[i, t + 4, w]
        assert (p[:, 5] > 0).all() and (q[:, 5] > 0).all()
        step = (q[:, :2] - p[:, :2]) / 125
        advance = (vec2 * step).sum(1)
        lateral = abs(step[:, 0] * vec2[:, 1] - step[:, 1] * vec2[:, 0])
        turn = heading(q) - heading(p)
        change = heading(q)
        # The same signed response can mean different things after
        # damage and after a discharge inside the yaw cone.
        return stack(
            advance, lateral, turn, change, advance * hit, turn * hit, lateral * hit, advance * cone, turn * cone
        )

    post = response(j, k)
    earlier = response(j, k - 4)
    wrong = response(g["peer"][i, j], k)
    matched = response(rotate_role(g)[i, j], k)
    meta = dict(
        hit=hurt,
        near=ok & ~hurt,
        cone=stack(cone)[:, :, 0].astype(bool) & ~hurt,
        seen=stack(seen)[:, :, 0].astype(bool),
        then=stack(then & live[i, src])[:, :, 0].astype(bool),
        src=select,
        post=post,
        prior=earlier,
    )
    return base, post, earlier, wrong, matched, meta


def predictors(h, g, e):
    x, bank, _ = design(h, g)
    base, post, earlier, wrong, response_role, meta = directed(g, e)
    hp = g["health"]
    r = g["r"]
    armor = h[r, -1, :, 6] / 100
    role = g["carrier"]
    recent = np.diff(h[r, -5:, :, 5], axis=1).transpose(0, 2, 1) / 100
    k = np.arange(len(r))[:, None]
    peer = rotate_role(g)
    # Current HP, armor and nonlinearity matter when a small loss can
    # be fatal. Hold these terms fixed across the activity controls.
    blocks = [x]

    def add(arr):
        start = sum(u.shape[2] for u in blocks)
        blocks.append(arr)
        return np.arange(start, start + arr.shape[2])

    fixed = add(np.stack([armor, armor == 0, hp**2, hp == 1, hp < 0.25, hp * role, hp * armor], 2))
    keys = {
        k: np.r_[bank[k], fixed]
        for k in ["radial", "radial_peer", "miss", "radial_no_hp", "radial_step", "radial_timed", "radial_blind"]
    }
    keys["full"] = np.r_[bank[63], fixed]
    keys["view"] = np.r_[bank[0], fixed]
    keys["roster"] = np.r_[np.arange(14), fixed]
    keys["loss"] = np.r_[keys["radial"], add(recent)]
    keys["lag"] = np.r_[keys["radial"], add(recent[:, :, :2])]
    keys["fresh"] = np.r_[keys["radial"], add(recent[:, :, 2:])]
    keys["swap"] = np.r_[keys["radial"], add(recent[k, peer])]
    keys["source"] = np.r_[keys["loss"], add(base)]
    for name, arr in dict(after=post, before=earlier, wrong=wrong).items():
        keys[name] = np.r_[keys["source"], add(arr)]
    keys["both"] = np.r_[keys["after"], keys["before"][-9:]]
    # Survival competes with injury. Allow the same potential exposure
    # to affect a healthy and a wounded player differently.
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(g["r"], f["r"])
        state = f["state"]

        def best(v):
            return v.reshape(len(r), 10, 5).max(2)

        threat = best(state[:, :, 10] * state[:, :, 17])
        near = best(state[:, :, 0])
        aim = best(state[:, :, 3] * state[:, :, 0])
    contact = g["signals"][:, 1]
    low = 1 - hp
    active = np.stack(
        [
            threat,
            near,
            aim,
            contact[:, :, 0] / 4,
            contact[:, :, 1],
            contact[:, :, 2],
            contact[:, :, 4],
            contact[:, :, 5],
        ],
        2,
    )
    modifiers = np.concatenate(
        [active * low[:, :, None], active * role[:, :, None], active * (armor == 0)[:, :, None]], 2
    )
    keys["vulnerable"] = np.r_[keys["radial_step"], keys["loss"][-4:], add(modifiers)]
    keys["assigned"] = np.r_[keys["source"], add(response_role)]
    return np.concatenate(blocks, axis=2).astype("f"), keys, meta


def goals(g, z, e):
    live = g["live"]
    valid = z["valid"][:, None] & live
    hp = e["hp"]
    end = np.rint(z["hp"] * 100).astype(int)
    alive = end > 0
    np.testing.assert_array_equal(alive, z["alive"])
    np.testing.assert_array_equal(alive[valid], e["remain"][valid] > 0)
    assert (hp >= end).all()
    exact = alive & (hp > end)
    positive = (e["remain"] > 0) & (hp > e["remain"])
    assert not (valid & positive & ~exact).any()
    assert np.all(e["remain"][valid] >= end[valid])
    amount = np.where(exact, hp - end, 0)
    # All positive reported harm on a survivor, independent of branch.
    # Demos can understate HP loss, so skip the amount target here.
    allobs = np.stack([positive, (e["remain"] == hp) & live], 2)
    y = np.stack([exact, alive & (hp == end), amount], 2)
    tasks = dict(
        continuing=(valid & z["cont"][:, None], y),
        plant=(valid & z["plant"][:, None], y),
        continuing_alive=(valid & alive & z["cont"][:, None], y[:, :, [0, 2]]),
        plant_alive=(valid & alive & z["plant"][:, None], y[:, :, [0, 2]]),
        recorded=(live, allobs),
    )
    return tasks


def prediction(d, z, g, keys, x, tasks):
    r = z["r"]
    frame = d.iloc[r]
    code = frame.groupby(["series", "map"]).ngroup().to_numpy()
    first = np.unique(code, return_index=True)[1]
    row, col = np.where(g["live"])
    folds = list(partners(d, r, 0, "both", True))
    assert (sum(b.astype(int) for a, b in folds) == 1).all()
    for train, _ in folds:
        np.testing.assert_array_equal(train, train[first][code])
    # Keep only the feature columns used by this set of fits.
    columns = np.unique(np.concatenate(list(keys.values())))
    ix = [np.searchsorted(columns, k) for k in keys.values()]
    n = len(columns)
    design = x[row, col].astype(float)[:, columns].copy()
    assert np.isfinite(design).all()
    for tag, (valid, target) in tasks.items():
        obs = valid[row, col]
        y = target[row, col].astype(float)
        m = y.shape[1]
        sel = np.flatnonzero(obs)
        grams = np.zeros((len(first), n, n + m))
        for j in range(len(first)):
            use = sel[code[row[sel]] == j]
            v = design[use]
            grams[j] = v.T @ np.c_[v, y[use]]
        p = np.empty((len(row), len(keys), m))
        for train, test in folds:
            normal = grams[train[first]].sum(0)
            beta = np.zeros((n, len(keys), m))
            for j, cols in enumerate(ix):
                mat = normal[cols][:, cols] + np.eye(len(cols)) * 20
                beta[cols, j] = np.linalg.solve(mat, normal[cols, n:])
            # Forecast all players, including slots outside the evaluated
            # branch. Future survival never decides whether to predict.
            a = test[row]
            v = (design[a] @ beta.reshape(n, -1)).reshape(a.sum(), len(keys), m)
            p[a] = v
        names = (
            ["hurt", "safe", "amount"] if m == 3 else (["hurt", "safe"] if tag == "recorded" else ["hurt", "amount"])
        )
        for j, key in enumerate(names):
            # A survivor can lose between one and current HP minus
            # one per injury. No such event is possible at one HP.
            cap = np.rint(g["health"][row, col] * 100)[:, None] - 1
            if key == "amount":
                p[:, :, j] = p[:, :, j].clip(p[:, :, 0], p[:, :, 0] * cap)
            else:
                p[:, :, j] = p[:, :, j].clip(0, (cap > 0) if key == "hurt" else 1)
        yield tag, names, row, col, obs, y, p


def stats(frame, idx, delta):
    codes = pd.factorize(frame.series.to_numpy()[idx])[0]
    count = np.bincount(codes)
    m = len(count)
    ordered = codes.argsort()
    by = np.add.reduceat(delta[ordered], np.r_[0, count.cumsum()[:-1]], axis=0)
    boot = np.random.default_rng(16).multinomial(m, np.full(m, 1 / m), size=4000)
    lo, hi = np.quantile((boot @ by) / (boot @ count)[:, None], [0.025, 0.975], axis=0)
    omit = ((by.sum(0) - by) / (len(idx) - count)[:, None]).min(0)
    return lo, hi, omit, (by > 0).sum(0), m


def evaluate(d, g, keys, meta, pred, rows):
    tag, names, row, col, valid, y, p = pred
    frame = d.iloc[g["r"]]
    near = meta["near"][row, col]
    hit = meta["hit"][row, col]
    cone = meta["cone"][row, col]
    selected = near | hit
    refs = [
        ("radial", "roster"),
        ("radial", "view"),
        ("radial", "full"),
        ("radial", "miss"),
        ("radial", "radial_peer"),
        ("radial", "radial_blind"),
        ("radial", "radial_no_hp"),
        ("radial_step", "radial"),
        ("radial_timed", "radial"),
        ("loss", "radial"),
        ("loss", "swap"),
        ("fresh", "lag"),
        ("source", "loss"),
        ("after", "source"),
        ("after", "before"),
        ("after", "wrong"),
        ("both", "before"),
        ("after", "assigned"),
        ("vulnerable", "radial_step"),
        ("vulnerable", "full"),
    ]
    special = [
        ("radial", "full"),
        ("source", "loss"),
        ("after", "source"),
        ("after", "before"),
        ("after", "wrong"),
        ("after", "assigned"),
        ("vulnerable", "radial_step"),
    ]
    scopes = dict(all=valid, near=near, hit=hit, cone=cone)
    if tag in ["continuing", "recorded"]:
        scopes.update(
            T=col < 5,
            CT=col >= 5,
            carrier=g["carrier"][row, col],
            first=~frame.duplicated(["series", "demo", "round"]).to_numpy()[row],
        )
    for scope, subset in scopes.items():
        use = valid & subset
        if use.sum() < 100:
            continue
        pairs = refs if scope == "all" else special if scope in ("near", "hit", "cone") else refs[2:5]
        truth = y[use]
        preds = p[use]
        score = (truth[:, None, :] - preds) ** 2
        obs = truth.mean(0)
        avg = preds.mean(0)
        mse = score.mean(0)
        a, b = np.array([[list(keys).index(name) for name in item] for item in pairs]).T
        lo, hi, omit, wins, m = stats(frame, row[use], (score[:, b] - score[:, a]).reshape(len(truth), -1))
        for k, (model, ref) in enumerate(pairs):
            for j, metric in enumerate(names):
                if scope != "all" and metric == "amount":
                    continue
                t = k * len(names) + j
                rows.append(
                    dict(
                        task=tag,
                        scope=scope,
                        metric=metric,
                        model=model,
                        ref=ref,
                        n=len(truth),
                        series=m,
                        actual=obs[j],
                        estimate=avg[a[k], j],
                        score=mse[a[k], j],
                        base=mse[b[k], j],
                        gain=mse[b[k], j] - mse[a[k], j],
                        low=lo[t],
                        high=hi[t],
                        omit=omit[t],
                        wins=wins[t],
                    )
                )
    if tag == "recorded":
        print("active", selected.sum(), flush=True)


def factor(d, g, keys, pred, alive, rows):
    """Factor a joint event without assuming independent survival.
    Anchorloss full holds out the same event, teams, map in each row.
    No fit on the held predictions or realized survival.
    """
    tag, names, row, col, obs, y, p = pred
    _, _, rr, cc, _, _, q = alive
    np.testing.assert_array_equal(row, rr)
    np.testing.assert_array_equal(col, cc)
    take = np.flatnonzero(obs)
    frame = d.iloc[g["r"]]
    with np.load(OUT / "anchorloss-strict-local.npz") as f:
        np.testing.assert_array_equal(g["r"], f["r"])
        survive = 1 - f["full"][row[take], int(tag == "plant"), col[take]]
    for metric in ("hurt", "amount", "safe"):
        j = names.index(metric)
        truth = y[take, j]
        direct = p[take, :, j]
        cond = q[take, :, int(metric == "amount")]
        if metric == "safe":
            cond = 1 - cond
        both = cond * survive[:, None]
        for key in ["full", "radial", "radial_step", "loss", "source", "after", "vulnerable"]:
            a = list(keys).index(key)
            val = both[:, a]
            for ref, base in (("direct", direct[:, a]), ("factored_full", both[:, list(keys).index("full")])):
                if key == "full" and ref == "factored_full":
                    continue
                old = (truth - base) ** 2
                loss = (truth - val) ** 2
                lo, hi, omit, wins, m = stats(frame, row[take], (old - loss)[:, None])
                rows.append(
                    dict(
                        task=tag,
                        scope="all",
                        metric=metric,
                        model="product_" + key,
                        ref=ref,
                        n=len(take),
                        series=m,
                        actual=truth.mean(),
                        estimate=val.mean(),
                        score=loss.mean(),
                        base=old.mean(),
                        gain=old.mean() - loss.mean(),
                        low=lo[0],
                        high=hi[0],
                        omit=omit[0],
                        wins=wins[0],
                    )
                )


def audit(g, z, e, rows):
    exact = np.rint(z["hp"] * 100).astype(int)
    for tag, take in [("continuing", z["cont"]), ("plant", z["plant"])]:
        valid = take[:, None] & z["valid"][:, None] & z["alive"]
        delta = e["remain"] - exact
        lost = e["hp"] > exact
        rows.append(
            dict(
                task=tag,
                scope="audit",
                metric="amount",
                model="events",
                ref="roster",
                n=valid.sum(),
                actual=(e["hp"] - exact)[valid].mean(),
                estimate=(e["hp"] - e["remain"])[valid].mean(),
                affected=(valid & lost).sum(),
                mismatch=(valid & (delta != 0)).sum(),
                missed=(valid & lost & (e["remain"] == e["hp"])).sum(),
            )
        )


def commentary(d, g, z, keys, e, meta, pred, rows):
    # First qualifying player in each round, ties at a pause use max
    # predicted nonfatal injury. Same assignment for the comparisons.
    tag, names, row, col, obs, y, p = pred
    assert tag == "recorded" and obs.all()
    frame = d.iloc[g["r"]]
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    live = meta["near"][row, col]
    prior = meta["hit"][row, col]
    risk = p[:, list(keys).index("vulnerable"), 0]
    for scope, subset in dict(any=obs, hit=prior, near=live, cone=meta["cone"][row, col]).items():
        for cut in [0.15, 0.20]:
            ix = np.flatnonzero(subset & (risk >= cut))
            order = ix[np.lexsort((-risk[ix], g["clock"][row[ix]], rd[row[ix]]))]
            sel = order[np.unique(rd[row[order]], return_index=True)[1]]
            if len(sel) < 20:
                continue
            truth = y[sel, 0]
            expected = risk[sel]
            lead = e["lead"][row[sel], col[sel]]
            ok = truth.astype(bool)
            assert (lead[ok] <= 960).all()
            lo, hi, _, _, m = stats(frame, row[sel], truth[:, None])
            rows.append(
                dict(
                    task=tag,
                    scope=scope,
                    metric="call",
                    model="vulnerable",
                    cut=cut,
                    n=len(sel),
                    series=m,
                    actual=truth.mean(),
                    estimate=expected.mean(),
                    low=lo[0],
                    high=hi[0],
                    affected=truth.sum(),
                    unhurt=y[sel, 1].sum(),
                    dead=len(sel) - truth.sum() - y[sel, 1].sum(),
                    median=np.median(lead[ok]) / 64 if ok.any() else np.nan,
                    second=(ok & (lead >= 64)).sum(),
                )
            )
            if scope == "near" and cut == 0.20:
                for mask in [ok & (lead >= 64), y[sel, 1] > 0]:
                    for u in sel[mask][:1]:
                        a, b = row[u], col[u]
                        print(
                            "example",
                            a,
                            g["clock"][a],
                            b,
                            meta["src"][a, b],
                            e["hp"][a, b],
                            "event estimate",
                            e["remain"][a, b],
                            "observed HP",
                            round(z["hp"][a, b] * 100) if z["valid"][a] else None,
                            e["lead"][a, b],
                            risk[u],
                            meta["post"][a, b, :3],
                            meta["prior"][a, b, :3],
                            flush=True,
                        )


def behavior(d, g, keys, meta, pred, rows):
    """Contrast motions for a player who was closing before a shot.
    Base is the held pre-motion control with current state, source
    and movement aggregates. Positive residual means more safe cases
    than forecast. This conditions on surviving to the current pause.
    """
    tag, _, row, col, _, y, p = pred
    frame = d.iloc[g["r"]]
    pre = meta["prior"][row, col]
    post = meta["post"][row, col]
    safe = y[:, 1]
    base = p[:, list(keys).index("before"), 1]
    see = meta["seen"][row, col]
    for scope in ["near", "cone", "hit"]:
        exposed = meta[scope][row, col]
        # Restrict to a source alive at cutoff with a possible sight
        # line to the player at the first half-second sample on or
        # after the event. Compare retention vs loss at the pause.
        line = exposed & meta["then"][row, col]
        lost = line & ~see
        kept = line & see
        if min(lost.sum(), kept.sum()) >= 50:
            code = pd.factorize(frame.series.to_numpy()[row])[0]
            m = code.max() + 1
            boot = np.random.default_rng(16).multinomial(m, np.full(m, 1 / m), size=4000)

            def means(values, mask, code=code, boot=boot, m=m):
                mass = boot @ np.bincount(code[mask], minlength=m)
                return (boot @ np.bincount(code[mask], values[mask], minlength=m)) / mass.clip(min=1)

            for metric, v in [("retention", safe), ("retention_adjusted", safe - base)]:
                lo, hi = np.quantile(means(v, lost) - means(v, kept), [0.025, 0.975])
                rows.append(
                    dict(
                        task=tag,
                        scope=scope,
                        metric=metric,
                        model="lost_line",
                        ref="still_seen",
                        n=lost.sum(),
                        ref_n=kept.sum(),
                        score=v[lost].mean(),
                        base=v[kept].mean(),
                        gain=v[lost].mean() - v[kept].mean(),
                        low=lo,
                        high=hi,
                    )
                )
        for key, mask in dict(
            approaching=(pre[:, 0] > 0.25) & (post[:, 0] > 0.25),
            braking=(pre[:, 0] > 0.25) & (post[:, 0] <= 0.25),
            retreat=post[:, 0] < -0.25,
            turning=(post[:, 2] > 0.25),
            lost_line=meta["then"][row, col] & ~see,
            still_seen=meta["then"][row, col] & see,
        ).items():
            take = mask & exposed
            if take.sum() < 50:
                continue
            delta = safe[take] - base[take]
            lo, hi, _, _, m = stats(frame, row[take], delta[:, None])
            rows.append(
                dict(
                    task=tag,
                    scope=scope,
                    model=key,
                    ref="before",
                    metric="safe_residual",
                    n=take.sum(),
                    series=m,
                    actual=safe[take].mean(),
                    estimate=base[take].mean(),
                    gain=delta.mean(),
                    low=lo[0],
                    high=hi[0],
                    affected=y[take, 0].sum(),
                )
            )


def main():
    d, h, *_ = development()
    g, _ = data()
    z = labels()
    np.testing.assert_array_equal(g["r"], z["r"])
    np.testing.assert_array_equal(g["live"], z["before"])
    e = events(d, g, z)
    tasks = goals(g, z, e)
    x, keys, meta = predictors(h, g, e)
    rows = []
    audit(g, z, e, rows)
    bank = {}
    archive = {key: np.zeros((len(g["r"]), 2, 10, 2), dtype="f") for key in ("full", "radial_step", "vulnerable")}
    for pred in prediction(d, z, g, keys, x, tasks):
        tag = pred[0]
        evaluate(d, g, keys, meta, pred, rows)
        if tag.endswith("_alive"):
            for key, matrix in archive.items():
                matrix[pred[2], int(tag == "plant_alive"), pred[3]] = pred[6][:, list(keys).index(key)]
            factor(d, g, keys, bank.pop(tag.split("_")[0]), pred, rows)
        elif tag == "recorded":
            commentary(d, g, z, keys, e, meta, pred, rows)
            behavior(d, g, keys, meta, pred, rows)
        else:
            bank[tag] = pred
    np.savez(OUT / "rosterhurt-local.npz", r=g["r"], **archive)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "rosterhurt.csv", index=False, float_format="%.10f")
    print(
        table.query(
            "scope=='all' and metric=='hurt' and task=='continuing' "
            "and model in ['radial','after','product_radial','vulnerable','product_vulnerable']"
        )[["model", "ref", "actual", "estimate", "gain", "low", "high"]]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
