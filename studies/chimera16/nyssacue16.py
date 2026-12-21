"""Nyssa. Resolving third-party threats in a live exchange, development only.

Before scoring, primary equal-shooter six-class Brier of which other
enemy kills that shooter by gunfire in 1..192 ticks, or no such killer.
Duel rival's slot always has zero mass. Meranti cohort, one row per side.
Same shooter may appear against different rivals. Forecast at the unique
discharge through the current tick. No opposing firearm damage involving
either actor in the prior 32 ticks including this one. See Laurel for
eligibility. Score all opportunities even through early round termination.

Primary compares Static to Dynamic, strict held series excluding teams,
event and map. Fit a conditional multinomial model for all active choices
against a fixed null logit. Features standardized over training candidates,
ridge 30 except intercept. Static includes shooter and rival state, weapon
cues, third-party risk summaries, firing and the candidate's readiness,
smoke, wall and aim geometry toward the shooter, plus potential support
from allies covering that specific candidate. Dynamic adds analogous
geometry from 16 ticks earlier and a 16-tick extrapolation of all players
using that displacement capped at 250 units per second. Freeze current
stance, heading, vertical position and smoke. Cancel displacements lacking
waist or eye clearance or local floor support. These proxies cannot verify
traversability, player knowledge, intent, communication or causal effects.

History adds only the previous pose to Static. Reverse negates velocity.
Stale uses a 32-tick-old pose and the earlier quarter-second velocity.
Wrong rotates changes among active candidate slots, keeping current state.
Omit drops candidate-specific allied geometry. Alternate rotates that
coverage among candidates at every time, retaining own threat. If only one
candidate is alive it is unchanged. Duel omits individual line geometry.

Secondary Hit is first non-duel enemy to deal gun damage to this shooter.
Block names the first non-duel enemy taking allied gun damage strictly
before outside gun damage to the shooter or shooter death. This need not
be aimed at rescuing the shooter or even nearby. Safe is that conjunction
plus survival through the three seconds. Ties across candidates in first
events are null. These endpoints use their own separate six-state fits.

Response audits the highest-alignment enemy with a currently open static
smoke-adjusted ray to the shooter, excluding the duel opponent. Active and
covered indicate alignment within 20 degrees for that enemy or a shooter
teammate back onto that enemy with an open ray. Incoming and retreat compare
new teammate lines under forward and backward displacement. Newly aimed
counts someone not currently aligned and open who meets both conditions at
the later observation. These and Safe, plus team transfer for Block, are
exploratory follow-ups. They provide no causal identification.

Choice and conditional NLL are descriptive among actual occurrences only.
Odds and ten-bin calibration use the marginal occurrence probability.
Positive gains reduce summed Brier. Intervals resample series at fixed
predictions. Calls name one shooter and one non-duel opponent at the first
threshold crossing per round, maximizing confidence at that clock. Lead
is reported among correct calls. Active threat in Block and Safe calls
requires an open current ray to the shooter, irrespective of aim.
Run extract once following Laurel/Meranti, then run without arguments.
Anonymous poses and predictions are local only, including future labels
for retrospective inspection. No reserve data.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from gaplivecache16 import FIELDS
from history16 import OUT
from laurelcue16 import assemble
from meranticue16 import prepare
from refugeline16 import eye, rays
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats

RAW = OUT / "nyssacue_local"
OFF = np.array([-32, -16, -8, 0, 8, 16, 32, 64])


def extract():
    from fireclock16 import DemoParser, sources

    RAW.mkdir(exist_ok=True)
    z = assemble()
    frame = z["frame"]
    demos = frame.groupby(frame.series.astype(str) + "/" + frame.demo).indices
    files = {k: p for p, k in sources() if k in demos}
    assert len(files) == len(demos)
    for h, k in enumerate(sorted(demos)):
        where = RAW / f"{h}.npz"
        if where.exists():
            continue
        sel = demos[k]
        start = z["start"][sel]
        t = z["tick"][sel, None] + OFF
        bounds = np.load(OUT / "smokecenters_local" / (k.replace("/", "_") + ".npz"))["rounds"]
        end = bounds[frame["round"].to_numpy()[sel] - 1, 1]
        parser = DemoParser(str(files[k]))
        table = parser.parse_ticks(["team_num", *FIELDS], ticks=np.unique(np.r_[start, t[t <= end[:, None]]]).tolist())
        table = table[table.team_num.isin([2, 3])].set_index(["tick", "steamid"]).sort_index()
        roster = {}
        for when in np.unique(start):
            g = table.loc[when]
            g = g[g.health > 0]
            roster[when] = sorted(g.index[g.team_num == 2]) + sorted(g.index[g.team_num == 3])
            assert len(roster[when]) == 10
        ids = np.array([roster[v] for v in start], np.uint64)
        index = pd.MultiIndex.from_arrays(
            [np.repeat(t.ravel(), 10), np.broadcast_to(ids[:, None], (*t.shape, 10)).ravel()]
        )
        x = table.reindex(index)[FIELDS].fillna(0).to_numpy("f").reshape(*t.shape, 10, len(FIELDS))
        x[t > end[:, None]] = 0
        np.testing.assert_allclose(x[:, 3], z["x"][sel])
        np.savez(where, sel=sel, t=t, x=x)
        if h % 10 == 0:
            print("parsed", h, flush=True)
    print("done", len(demos), flush=True)


def poses(z):
    x = np.zeros((len(z["r"]), len(OFF), 10, len(FIELDS)), "f")
    seen = np.zeros(len(x), int)
    f = z["frame"]
    for h in range(f.groupby(["series", "demo"]).ngroups):
        with np.load(RAW / f"{h}.npz") as a:
            ix = a["sel"]
            seen[ix] += 1
            x[ix] = a["x"]
            np.testing.assert_array_equal(a["t"], z["tick"][ix, None] + OFF)
    assert (seen == 1).all()
    np.testing.assert_allclose(x[:, 3], z["x"])
    return x


def geometry(z, h):
    """No later poses enter predictors. Freeze smoke in probes."""
    path = OUT / "nyssacue-rays-local.npz"
    keys = np.c_[z["r"], z["tick"], z["i"], z["j"]]
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["keys"], keys)
            return dict(f)
    f = z["frame"]
    clouds_by_lag = {}
    for k in [0, 1, 3, 5, 6]:
        work = f.copy()
        work["seconds"] = work.seconds + OFF[k] / 64
        clouds_by_lag[k] = clouds(work)
    x = h[:, 3]
    n = len(x)

    # Starting point XYZ and stance are observed. Bound planar motion at 250 u/s.
    def extrapolate(t, u, sign):
        dx = h[:, t, :, :2] - h[:, u, :, :2]
        ok = (h[:, t, :, 5] > 0) & (h[:, u, :, 5] > 0) & (x[:, :, 5] > 0)
        step = sign * dx * ok[..., None] / np.maximum(np.linalg.norm(dx, axis=2, keepdims=True) / 62.5, 1)
        out = x.copy()
        out[..., :2] += step
        return out

    states = [x, h[:, 1], h[:, 0], extrapolate(3, 1, 1), extrapolate(3, 1, -1), extrapolate(1, 0, 1), h[:, 5], h[:, 6]]
    nstate = len(states)
    wall = np.zeros((nstate, n, 10, 10), "i1")
    smoke = np.zeros_like(wall, dtype=bool)
    aim = np.zeros_like(wall, dtype="f")
    dist = np.zeros_like(wall, dtype="f")
    cross = np.arange(10)[None, :] // 5 != np.arange(10)[:, None] // 5
    for arena, ids in f.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for k, state in enumerate(states):
            w = state[ids].copy()
            live = w[..., 5] > 0
            if 3 <= k <= 5:
                u, i = np.where(live)
                a = x[ids[u], i]
                b = w[u, i]
                delta = np.array([0, 0, 28], "f")
                foot = np.array([0, 0, 30], "f")
                move = np.linalg.norm(a[:, :2] - b[:, :2], axis=1) > 1e-2
                free = clear(scene, a[:, :3] + delta, b[:, :3] + delta) & clear(scene, eye(a), eye(b))
                floor = ~clear(scene, b[:, :3] + delta, b[:, :3] - foot)
                reject = move & ~(free & floor)
                w[u[reject], i[reject]] = a[reject]
            u, i, j = np.where(cross & live[:, None, :] & live[:, :, None])
            a = w[u, i]
            b = w[u, j]
            v = (k, ids[u], i, j)
            wall[v] = rays(scene, a, b)
            torso = b[:, :3].copy()
            torso[:, 2] += 45 - 14 * b[:, 11]
            clock = [3, 1, 0, 3, 3, 3, 5, 6][k]
            smoke[v] = obscured(clouds_by_lag[clock], ids[u], eye(a), torso)
            aim[v] = degrees(w)[u, i, j]
            dist[v] = np.linalg.norm(a[:, :3] - b[:, :3], axis=1)
        del mesh, scene, tri
    out = dict(keys=keys, wall=wall, smoke=smoke, aim=aim, dist=dist)
    np.savez(path, **out)
    return out


def events(c):
    """Discharges through cutoff. Later events are outcomes only."""
    log = np.load(OUT / "popfire-local.npz")["events"]
    n = len(c["r"])
    records = np.full((n, 10, 3), 999, int)
    age = np.full((n, 10), 128, int)
    for r, ids in c["frame"].groupby(c["r"]).indices.items():
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, t, a, b, gun, kind, hp = log[lo:hi].T
        shot = (gun == 1) & (a >= 0) & (kind == 2)
        opposed = (gun == 1) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        hit = opposed & (kind == 0) & (hp > 0)
        for row in ids:
            i, j = c["i"][row], c["j"][row]
            lag = t - c["tick"][row]
            fired = shot & (lag <= 0) & (lag > -128)
            np.minimum.at(age[row], a[fired], -lag[fired])
            during = (lag > 0) & (lag <= 192)
            other = hit & during & (b == i) & (a != j)
            friendly = hit & during & (b != j) & (a != i) & (a // 5 == i // 5)
            kill = opposed & during & (kind == 1) & (b == i) & (a != j)
            np.minimum.at(records[row, :, 0], a[kill], lag[kill])
            np.minimum.at(records[row, :, 1], a[other], lag[other])
            np.minimum.at(records[row, :, 2], b[friendly], lag[friendly])
    enemy = 5 * (1 - c["side"][:, None]) + np.arange(5)
    row = np.arange(n)
    c["enemy"] = enemy
    c["age"] = age
    death, hit, helped = records[row[:, None], enemy].transpose(2, 0, 1)
    c.update(kill=death, hit=hit, help=helped)

    def first(t):
        lead = t.min(1)
        one = (lead <= 192) & ((t == lead[:, None]).sum(1) == 1)
        return np.where(one, t.argmin(1), 5)

    def early(t, limit):
        return np.where(t < limit[:, None], t, 999)

    blocked = early(helped, np.minimum(c["lead"], hit.min(1)))
    c["block"] = blocked
    c["lead_help"] = blocked.min(1)
    c["safe"] = np.where(c["lead"][:, None] > 192, blocked, 999)
    return dict(kill=first(death), hit=first(hit), block=first(blocked), safe=first(c["safe"]))


def features(z, c, f, x, h):
    p = c["pair"]
    i = c["i"]
    j = c["j"]
    row = np.arange(len(p))
    swap = c["swap"]
    enemy = c["enemy"]
    live = h[p, 3, :, 5] > 0
    valid = (enemy != j[:, None]) & live[row[:, None], enemy]
    c["valid"] = valid
    mate = (np.arange(10) // 5 == c["side"][:, None]) & live & (np.arange(10) != i[:, None])
    u, w = np.where(valid)
    b = enemy[u, w]
    a = i[u]
    r = p[u]
    c.update(u=u, w=w)
    np.testing.assert_array_equal((f["wall"][0, r, b, a] > 0) & ~f["smoke"][0, r, b, a], c["direct_vis"][u, w])

    # Actor = the shooter under threat. Candidate = a non-duel enemy.
    def state(k):
        ok = f["dist"][k] > 0
        vis = (f["wall"][k] > 0) & ~f["smoke"][k] & ok
        aim = np.exp(-f["aim"][k] / 12) * ok
        weight = vis * (0.25 + 0.75 * aim)
        ally = mate[u]
        cover = ally * weight[r, :, b]
        presence = ally * vis[r, :, b]
        threat = weight[r, b, a]
        sight = vis[r, b, a]
        near = np.exp(-f["dist"][k, r, b, a] / 600) * ok[r, b, a]
        contest = cover.max(1)
        # Can an ally already face the opponent threatening this shooter?
        return np.c_[
            sight,
            threat,
            aim[r, b, a],
            near,
            weight[r, a, b],
            presence.any(1),
            contest,
            threat * contest,
            threat * near,
            (ally * weight[r, b, :]).max(1),
        ]

    s, old, older, advance, back, stale = [state(k) for k in range(6)]
    curr = h[r, 3, b]
    age = c["age"][u, b]
    ammo = np.c_[curr[:, 5:8], curr[:, 8] > 0, curr[:, 9], curr[:, 10], curr[:, 14] > 0, np.exp(-age / 16), age <= 8]

    def situation(v):
        pose = c["now"][v]
        aim = np.exp(-z["angles"].ravel()[v] / 4)
        return np.c_[
            pose[:, 5],
            pose[:, 7],
            pose[:, 11],
            pose[:, 14] > 0,
            live[v].sum(1),
            mate[v].sum(1),
            aim,
            c["age"][v, i[v]],
            c["exposed"][v],
            c["blocked"][v],
            c["threat"][v],
            c["third"][v],
            c["escape"][v].any(1),
            abs(c["movement"][v]),
        ]

    duel = np.c_[c["side"][u], c["distance"][u], c["frame"].seconds.to_numpy()[u], situation(u), situation(swap[u])]
    c["context"] = s
    c["forecast"] = advance
    c["prior"] = old
    c["reverse"] = back
    baseline = np.c_[duel, ammo, f["wall"][0, r, b, a], f["smoke"][0, r, b, a], s]
    base = np.c_[baseline, old, advance]
    # Ignore position shifts for the wrong actor. Static covariates stay assigned.
    delta = advance - s
    changed = old - s
    remap = np.arange(len(u))
    for count in range(2, 5):
        loc = np.flatnonzero(valid.sum(1)[u] == count).reshape(-1, count)
        remap[loc] = np.roll(loc, 1, axis=1)
    models = dict(
        duel=np.c_[duel, ammo],
        static=baseline,
        history=np.c_[baseline, old],
        dynamic=base,
        reverse=np.c_[baseline, old, back],
        stale=np.c_[baseline, older, stale],
        wrong=np.c_[baseline, s + changed[remap], s + delta[remap]],
    )

    # Identity of the supporting line while keeping unopposed threat fixed.
    def erase(q, mode):
        v = q.copy()
        if mode == "omit":
            return v[:, [0, 1, 2, 3, 4, 8]]
        v[:, 5:7] = v[remap, 5:7]
        v[:, 7] = v[:, 1] * v[:, 6]
        v[:, 9] = v[remap, 9]
        return v

    for key in ("omit", "alternate"):
        models[key] = np.c_[baseline[:, : -s.shape[1]], erase(s, key), erase(old, key), erase(advance, key)]
    return models


def law(x, g, t, penalty=30):
    """Variable choice-set softmax with no-kill logit fixed at zero."""
    idx = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    group = np.repeat(np.arange(len(idx)), np.diff(np.r_[idx, len(g)]))
    z = x.T @ t
    beta = np.zeros(x.shape[1])
    beta[0] = np.log(t.sum() / (len(g) - t.sum()))
    reg = np.full(len(beta), penalty, dtype=float)
    reg[0] = 0

    def loss(b):
        logits = x @ b
        top = np.maximum(0, np.maximum.reduceat(logits, idx))
        e = np.exp(logits - top[group])
        denom = np.add.reduceat(e, idx) + np.exp(-top)
        return (np.log(denom) + top).sum() - z @ b + 0.5 * (reg * b) @ b, e / denom[group]

    value, p = loss(beta)
    for _ in range(24):
        gradient = x.T @ p - z + reg * beta
        if abs(gradient).max() < 1e-6:
            break
        weighted = x * p[:, None]
        mean = np.add.reduceat(weighted, idx, axis=0)
        h = x.T @ weighted - mean.T @ mean + np.diag(reg)
        step = np.linalg.solve(h, gradient)
        rate = 1.0
        while rate > 1e-7:
            coef = beta - rate * step
            new, q = loss(coef)
            if new <= value + 1e-10:
                break
            rate *= 0.5
        else:
            raise RuntimeError("Line search failed")
        beta = coef
        value, p = new, q
    return beta


def predict(z, c, y, models, split):
    u = c["u"]
    w = c["w"]
    n = len(c["r"])
    for v in y.values():
        assert np.all((v == 5) | c["valid"][np.arange(n), v.clip(0, 4)])
    out = {}
    for train, held in zip(*z["flags"][split], strict=True):
        train = train.repeat(2)
        held = held.repeat(2)
        assert not (train & held).any()
        ix = train[u]
        test = held[u]
        group = u[ix]
        for name, mat in models.items():
            if split == "teams" and name not in ("static", "dynamic", "reverse", "omit"):
                continue
            raw = mat[ix].astype(float)
            mu = raw.mean(0)
            sd = raw.std(0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            fit = np.c_[np.ones(len(raw)), (raw - mu) / sd]
            target = np.c_[np.ones(test.sum()), (mat[test] - mu) / sd]
            for key, v in y.items():
                if key != "kill" and name not in ("static", "dynamic", "omit", "alternate"):
                    continue
                if key == "hit" and split == "teams":
                    continue
                yes = (w[ix] == v[group]).astype(float)
                coef = law(fit, group, yes)
                pred = out.setdefault(key, {}).setdefault(name, np.zeros((n, 6)))
                pred[held, 5] = 1
                pred[u[test], w[test]] = np.exp((target @ coef).clip(-100, 100))
                pred[held] /= pred[held].sum(1, keepdims=True)
    for models in out.values():
        for p in models.values():
            assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)
            assert (p[:, :5][~c["valid"]] == 0).all()
    return out


def prepare_data():
    z, c, g, x, _ = prepare()
    h = poses(z)
    f = geometry(z, h)
    c["direct_vis"] = (g["vis"] > 0) & ~g["smoke"]
    c["core"] = z["core"][c["pair"]]
    y = events(c)
    models = features(z, c, f, x, h)
    print(
        "shooter rows",
        len(c["r"]),
        "choices",
        len(c["u"]),
        "events",
        {k: (v < 5).sum() for k, v in y.items()},
        flush=True,
    )
    return z, c, f, y, models


def report(c, y, pred, split, rows):
    frame = c["frame"]
    first = ~pd.DataFrame(np.c_[c["r"], c["i"]]).duplicated().to_numpy()
    many = c["valid"].sum(1) >= 2
    scope = dict(
        all=np.ones(len(frame), bool),
        multi=many,
        first=first,
        hidden=~c["third"],
        open=c["third"],
        core=c["core"],
        extra=~c["core"],
    )
    for key, models in pred.items():
        for name, m in scope.items():
            if name != "all" and (key != "kill" or split != "strict"):
                continue
            f = frame.iloc[m]
            label = y[key][m]
            event = label < 5
            lead = c[key][m].min(1)
            target = np.eye(6)[label]
            for ref, b in models.items():
                if ref == "dynamic" or (name != "all" and ref != "static"):
                    continue
                score = models["dynamic"][m]
                base = b[m]

                def metrics(q, t=target, l=label, observed=event):
                    likelihood = (q * t).sum(1)
                    pick = q[:, :5].argmax(1)
                    v = 1 - q[:, 5]
                    return dict(
                        loss=((q - t) ** 2).sum(1),
                        nll=-np.log(likelihood.clip(1e-10)).mean(),
                        aggregate=(v - observed) ** 2,
                        choice=(pick == l).sum() / max(1, observed.sum()),
                        conditional=-np.log((likelihood[observed] / v[observed].clip(1e-10)).clip(1e-10)).mean(),
                        ece=abs(np.bincount((10 * v).astype(int).clip(0, 9), v - observed)).sum() / len(v),
                    )

                old = metrics(base)
                new = metrics(score)
                delta = old["loss"] - new["loss"]
                rows.append(
                    dict(
                        task=key,
                        split=split,
                        scope=name,
                        ref=ref,
                        model="dynamic",
                        n=len(f),
                        series=f.series.nunique(),
                        rounds=len(np.unique(c["r"][m])),
                        events=event.sum(),
                        late=((lead >= 64) & event).sum(),
                        rate=event.mean(),
                        estimate=1 - score[:, 5].mean(),
                        base=old["loss"].mean(),
                        score=new["loss"].mean(),
                        gain=delta.mean(),
                        ref_nll=old["nll"],
                        nll=new["nll"],
                        ref_ece=old["ece"],
                        ece=new["ece"],
                        ref_choice=old["choice"],
                        choice=new["choice"],
                        ref_conditional=old["conditional"],
                        conditional=new["conditional"],
                        base_odds=old["aggregate"].mean(),
                        odds=new["aggregate"].mean(),
                        **stats(f, delta),
                    )
                )
                if ref == "static" and name == "all":
                    print(
                        split,
                        key,
                        len(f),
                        event.sum(),
                        old["loss"].mean(),
                        new["loss"].mean(),
                        rows[-1]["series_low"],
                        rows[-1]["series_high"],
                        flush=True,
                    )


def calls(c, y, pred, rows):
    score = pred["kill"]
    for name in ("static", "dynamic", "reverse", "wrong", "omit", "alternate"):
        p = score[name][:, :5]
        top = p.max(1)
        for level in (0.15, 0.30, 0.5):
            ids = np.flatnonzero(top >= level)
            if len(ids) == 0:
                continue
            ordered = ids[np.lexsort((c["j"][ids], c["i"][ids], -top[ids], c["tick"][ids], c["r"][ids]))]
            ix = ordered[np.unique(c["r"][ordered], return_index=True)[1]]
            pick = p[ix].argmax(1)
            correct = pick == y["kill"][ix]
            lead = c["lead"][ix]
            rows.append(
                dict(
                    task="call",
                    scope="first",
                    model=name,
                    n=len(ix),
                    threshold=level,
                    events=correct.sum(),
                    rate=correct.mean(),
                    estimate=top[ix].mean(),
                    late=((lead >= 64) & correct).sum(),
                    median_lead=np.median(lead[correct]) / 64 if correct.any() else np.nan,
                    wrong_actor=((~correct) & (y["kill"][ix] < 5)).sum(),
                    opponent=(c["who"][ix] == c["j"][ix]).sum(),
                    survived=(lead > 192).sum(),
                )
            )


def response(c, f, y, forecasts, rows):
    """Freeze choice before inspecting later poses or responses."""
    n = len(c["r"])
    idx = np.arange(n)
    score = np.zeros((n, 5))
    score[c["u"], c["w"]] = c["context"][:, 1]
    pick = score.argmax(1)
    available = score.max(1) > 0

    def choice(x, k):
        table = np.zeros((n, 5))
        table[c["u"], c["w"]] = c[x][:, k]
        return table[idx, pick]

    b = c["enemy"][idx, pick]
    p = c["pair"]
    a = c["i"]
    staff = (np.arange(10) // 5 == c["side"][:, None]) & (np.arange(10) != a[:, None])
    align = []
    for k in [1, 0, 6, 7]:
        valid = (f["wall"][k, p, :, b] > 0) & ~f["smoke"][k, p, :, b] & staff
        align.append(valid & (f["aim"][k, p, :, b] <= 20))
    old, now, quarter, half = align
    live = now.any(1)
    open_line = choice("context", 5) > 0
    forward = choice("forecast", 5) > 0
    reverse = choice("reverse", 5) > 0
    active = f["aim"][0, p, b, a] <= 20
    # Changes of any ally to an angle while the nominated threat stays alive.
    fresh = (quarter & ~now).any(1)
    later = (half & ~now).any(1)
    held = (old & now).any(1)
    shot = c["block"][idx, pick] <= 192
    cases = dict(
        any=available,
        active=active,
        covered=live,
        established=held,
        new=live & ~held,
        exposed=~live,
        visible_off=~live & open_line,
        no_line=~open_line,
        incoming=~open_line & forward,
        retreat=~open_line & reverse,
        still=~open_line & ~forward,
        aligned_covered=active & live,
        aligned_exposed=active & ~live,
    )
    c["pick"] = np.where(available, pick, 5)
    c["covered"] = live & available
    for scope, group in cases.items():
        m = group & available
        if not m.any():
            continue
        alive = c["lead"] > 192
        intervene = y["block"] == pick
        kills = y["kill"] == pick
        others = y["kill"] < 5
        risk = forecasts["kill"]["dynamic"][idx, pick]
        assist = forecasts["block"]["dynamic"][idx, pick]
        rows.append(
            dict(
                task="response",
                scope=scope,
                n=m.sum(),
                series=c["frame"].series[m].nunique(),
                events=(m & kills).sum(),
                rate=kills[m].mean(),
                estimate=risk[m].mean(),
                survived=(m & alive).sum(),
                other_killer=(m & others & ~kills).sum(),
                allied_damage=(m & shot).sum(),
                first_ally=(m & intervene).sum(),
                first_and_alive=(m & alive & intervene).sum(),
                pred_support=assist[m].mean(),
                newly_aimed16=(m & fresh).sum(),
                newly_aimed32=(m & later).sum(),
            )
        )
    for endpoint in ("block", "safe"):
        for name, s in forecasts[endpoint].items():
            best = s[:, :5].max(1)
            for cutoff in (0.15, 0.30, 0.50):
                ids = np.flatnonzero(best >= cutoff)
                if not len(ids):
                    continue
                order = ids[np.lexsort((c["j"][ids], a[ids], -best[ids], c["tick"][ids], c["r"][ids]))]
                ix = order[np.unique(c["r"][order], return_index=True)[1]]
                selected = s[ix, :5].argmax(1)
                true = selected == y[endpoint][ix]
                lag = c["lead_help"][ix][true]
                rows.append(
                    dict(
                        task=endpoint + "_call",
                        scope="first",
                        model=name,
                        n=len(ix),
                        events=true.sum(),
                        rate=true.mean(),
                        estimate=best[ix].mean(),
                        late=(lag >= 64).sum(),
                        threshold=cutoff,
                        median_lead=np.median(lag) / 64 if len(lag) else np.nan,
                        survived=(c["lead"][ix] > 192).sum(),
                        first_and_alive=(selected == y["safe"][ix]).sum(),
                        active_threat=(true & c["direct_vis"][ix, selected]).sum(),
                    )
                )


def main():
    z, c, f, y, models = prepare_data()
    rows = []
    for split in ("strict", "teams"):
        scores = predict(z, c, y, models, split)
        report(c, y, scores, split, rows)
        if split == "strict":
            calls(c, y, scores, rows)
            response(c, f, y, scores, rows)
            cache = {
                k: c[k]
                for k in (
                    "r",
                    "tick",
                    "i",
                    "j",
                    "enemy",
                    "valid",
                    "kill",
                    "hit",
                    "help",
                    "block",
                    "safe",
                    "who",
                    "lead",
                    "pick",
                    "covered",
                )
            }
            cache.update({key + "_" + name: v for key, model in scores.items() for name, v in model.items()})
            np.savez(OUT / "nyssacue-local.npz", **cache)
    pd.DataFrame(rows).to_csv(OUT / "nyssacue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        extract()
    else:
        main()
