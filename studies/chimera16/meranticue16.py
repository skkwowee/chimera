"""Meranti. Can a shooter reach safety after firing? Development demos only.

Primary before scoring is strict held binary Brier of an all-cause death
within 192 ticks for each shooter in Laurel's 1847 pre-damage exchanges.
Test static lateral escape geometry relative to the duel opponent over
current line, smoke, angle, health, recent shots, other enemies and free
room. All forecast inputs are available at the discharge tick. No inference
of perception, tactics or intent. Static probes cannot certify a legal move.

Use all Laurel opportunities. Both actors fired by the cutoff, with one
unique shot now and its opponent's latest shot one to eight ticks ago.
The two have not damaged each other with a gun this round, nor dealt
or taken opposing firearm damage in the last half-second. Use the first
qualifying clock per pair. Distinct pairs can overlap. Actors are weighted
equally even if the fight or round ends early. All events stop at round
end. Prior inventory, aim, team resources, firing and movement control
for the current duel. Simple includes free lateral and longitudinal space.
Base adds all other enemies' live lines, aim and smoke-adjusted threat.
Angle adds only aim, Sight only smoke-adjusted static rays. Scramble keeps
the same sight and aim summaries but rotates alignment among living
non-duel enemies when calculating aligned threats. Rotations with at most
one eligible actor are unchanged. These and the additional line-break
controls are exploratory follow-ups.

Escape adds the distance-weighted nearest full and partial wall breaks,
and the option to reach full cover on either side, across ±24,48,96 game
units perpendicular to this duel. Weight = 24 divided by shift distance.
Require clear waist and eye displacement and local floor support, then
test four rays from the rival eye to the moved head and upper body. The
actor's stance stays fixed. This ignores acceleration and path feasibility.
Longitudinal moves along the duel. Reverse substitutes the rival's
opportunities and Both uses both. Allies also uses carried lateral motion,
line openings and static threats from the other opponents after shifting.

Delayed counts deaths from tick 64 through 192. Immediate counts +1..63.
Other includes all deaths except by the paired rival. Convert requires
a gun kill of the rival and survival through the window. Win is own side.
Break labels are alive poses with an initially open line now closed to
the frozen rival at +32 or +64. Actual requires two survivors with this
line closed using their new positions. All other cases count as failures
including ends, deaths or absent poses. Toward and away measure ≥16 units
of lateral displacement by +32 among one-sided cover cases, with sign
chosen by the eligible side. Movement groups use ±8 units in the last 16
ticks. Forecast inputs only use poses through the discharge. Subsequent
poses are used exclusively for evaluating mechanism and follow-through.

Strict excludes event, teams and map. Teams permits map overlap. Models
use train-standardized logistic with penalty 30, unpenalized intercept.
Positive gain means lower binary Brier. Whole series intervals condition
on the fitted predictions. Secondary comparisons are exploratory. Calls
pick highest probability at first qualifying clock per round, and report
median lead only among correct calls. Raw caches stay local and anonymous.
Run extract once after Laurel setup, then run without arguments.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gaplivecache16 import FIELDS
from history16 import OUT
from irokocue16 import logistic
from laurelcue16 import annotate, assemble, names
from refugeline16 import eye, rays
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats

RAW = OUT / "meranticue_local"
OFF = np.array([-16, 0, 16, 32, 64])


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
        table = parser.parse_ticks(
            ["team_num", *FIELDS[:6], FIELDS[11]], ticks=np.unique(np.r_[start, t[t <= end[:, None]]]).tolist()
        )
        table = table[table.team_num.isin([2, 3])].set_index(["tick", "steamid"]).sort_index()
        roster = {}
        for when in np.unique(start):
            g = table.loc[when]
            g = g[g.health > 0]
            roster[when] = sorted(g.index[g.team_num == 2]) + sorted(g.index[g.team_num == 3])
            assert len(roster[when]) == 10
        ids = np.array([roster[v] for v in start], np.uint64)
        slot = np.stack([z["i"][sel], z["j"][sel]], axis=-1)
        users = np.take_along_axis(ids, slot, 1)
        index = pd.MultiIndex.from_arrays(
            [np.repeat(t.ravel(), 2), np.broadcast_to(users[:, None], (*t.shape, 2)).ravel()]
        )
        read = table.reindex(index)[[*FIELDS[:6], FIELDS[11]]].fillna(0).to_numpy("f").reshape(*t.shape, 2, 7)
        x = np.zeros((*read.shape[:-1], 12), "f")
        x[..., [0, 1, 2, 3, 4, 5, 11]] = read
        x[t > end[:, None]] = 0
        np.testing.assert_allclose(x[:, 1, :, :6], z["x"][sel[:, None], slot, :6])
        np.savez(where, sel=sel, t=t, x=x)
        if h % 10 == 0:
            print("parsed", h, flush=True)
    print("done", len(demos), flush=True)


def gather(z):
    n = len(z["r"])
    pair = np.arange(n).repeat(2)
    side = np.tile([0, 1], n)
    actor = np.c_[z["i"], z["j"]].ravel()
    swap = np.arange(2 * n) ^ 1
    rival = actor[swap]
    x = np.zeros((n, len(OFF), 2, 12), "f")
    seen = np.zeros(n, int)
    frame = z["frame"]
    demos = frame.groupby(frame.series.astype(str) + "/" + frame.demo).indices
    for h in range(len(demos)):
        with np.load(RAW / f"{h}.npz") as f:
            sel = f["sel"]
            seen[sel] += 1
            np.testing.assert_array_equal(f["t"], z["tick"][sel, None] + OFF)
            x[sel] = f["x"]
    assert (seen == 1).all()
    pos = x.transpose(0, 2, 1, 3).reshape(2 * n, len(OFF), 12)
    np.testing.assert_allclose(pos[:, 1, :6], z["x"][pair, actor, :6])
    return dict(
        pair=pair,
        side=side,
        swap=swap,
        i=actor,
        j=rival,
        frame=frame.iloc[pair].reset_index(drop=True),
        history=pos,
        now=z["x"][pair, actor],
        r=z["r"][pair],
        tick=z["tick"][pair],
    )


def probes(z, c):
    """Static lateral and longitudinal movement relative to frozen rival."""
    path = OUT / "meranticue-rays-local.npz"
    keys = np.c_[c["r"], c["tick"], c["i"], c["j"]]
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["keys"], keys)
            return dict(f)
    p = c["pair"]
    n = len(p)
    ix = np.arange(n)
    b = c["now"]
    a = b[c["swap"]]
    allx = z["x"][p]
    rival = np.arange(5) + 5 * (1 - c["side"][:, None])
    foe = allx[ix[:, None], rival]
    delta = a[:, :3] - b[:, :3]
    delta[:, 2] = 0
    direction = delta / np.linalg.norm(delta, axis=1, keepdims=True).clip(min=1)
    lateral = np.c_[-direction[:, 1], direction[:, 0], np.zeros(n, "f")]
    steps = np.array([-96, -48, -24, 24, 48, 96], "f")
    free = np.zeros((n, 2, 6), bool)
    line = np.zeros((n, 2, 6, 5), "i1")
    vis = np.zeros((n, 5), "i1")
    live = foe[..., 5] > 0
    held = np.zeros((n, len(OFF)), "i1")
    frozen = held.copy()
    history = c["history"]
    for arena, k in c["frame"].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        ind, j = np.where(live[k])
        r = k[ind]
        vis[r, j] = rays(scene, foe[r, j], b[r])
        for axis, vector in enumerate((lateral, direction)):
            for col, s in enumerate(steps):
                q = b[k].copy()
                q[:, :3] += s * vector[k]

                def mid(h):
                    return np.array([0, 0, h], "f")

                clear_path = clear(scene, b[k, :3] + mid(28), q[:, :3] + mid(28))
                clear_path &= clear(scene, eye(b[k]), eye(q))
                support = ~clear(scene, q[:, :3] + mid(20), q[:, :3] - mid(36))
                free[k, axis, col] = clear_path & support
                line[r, axis, col, j] = rays(scene, foe[r, j], q[ind])
        for t in range(len(OFF)):
            actor = history[k, t]
            mask = actor[:, 5] > 0
            frozen[k[mask], t] = rays(scene, a[k[mask]], actor[mask])
            peer = history[c["swap"][k], t]
            both = mask & (peer[:, 5] > 0)
            held[k[both], t] = rays(scene, peer[both], actor[both])
        del scene, mesh, tri
    slot = c["j"] % 5
    np.testing.assert_allclose(vis[ix, slot], 4 * z["wall"].ravel()[c["swap"]])
    np.testing.assert_array_equal(held[:, 1], vis[ix, slot])
    bank = clouds(z["frame"])
    src = eye(foe).reshape(-1, 3)
    torso = b[:, :3].copy()
    torso[:, 2] += 45 - 14 * b[:, 11]
    smoke = obscured(bank, p.repeat(5), src, torso.repeat(5, axis=0)).reshape(-1, 5)
    info = dict(
        keys=keys,
        free=free,
        line=line,
        vis=vis,
        live=live,
        frozen=frozen,
        held=held,
        steps=steps,
        lateral=lateral,
        direction=direction,
        smoke=smoke,
    )
    np.savez(path, **info)
    return info


def labels(c):
    data = np.load(OUT / "popfire-local.npz")["events"]
    n = len(c["r"])
    lead = np.full(n, 999)
    finish = np.full(n, 999)
    who = np.full(n, -1)
    gun = np.zeros(n, bool)
    for r, ids in c["frame"].groupby(c["r"]).indices.items():
        l, u = np.searchsorted(data[:, 0], [r, r + 1])
        _, clock, source, target, weapon, kind, _ = data[l:u].T
        for h in ids:
            t = clock - c["tick"][h]
            death = (kind == 1) & (t > 0) & (t <= 192)
            hit = np.flatnonzero(death & (target == c["i"][h]))
            if hit.size:
                assert hit.size == 1
                lead[h] = t[hit[0]]
                who[h] = source[hit[0]]
                gun[h] = weapon[hit[0]]
            kill = death & (source == c["i"][h]) & (weapon == 1) & (target == c["j"][h])
            finish[h] = t[kill].min(initial=999)
    c.update(lead=lead, who=who, finish=finish, gun=gun)
    return dict(
        death=lead <= 192,
        delayed=(lead >= 64) & (lead <= 192),
        immediate=lead < 64,
        other=(lead <= 192) & (who != c["j"]),
        pair=(lead <= 192) & (who == c["j"]),
        convert=(lead > 192) & (finish <= 192),
        win=c["frame"].win.to_numpy(int) != c["side"],
    )


def features(z, c, g):
    p = c["pair"]
    n = len(p)
    rev = c["swap"]
    side = c["side"]
    b = c["now"]
    a = b[rev]
    shot = z["ages"].reshape(n, 3)
    count = z["count"].reshape(n, 3)
    period = z["period"].ravel()
    angles = z["angles"].ravel()
    aim = np.exp(-angles / 4)
    wall = z["wall"].ravel()
    veil = z["smoke"].ravel()
    x = z["x"][p]
    live = x[..., 5] > 0
    team = (side[:, None] == np.arange(10) // 5) & live
    dist = np.linalg.norm(b[:, :3] - a[:, :3], axis=-1)
    age = shot[:, 0]
    previous = (shot[:, 2] - shot[:, 1]).clip(0, 17)
    named = np.stack(
        [
            np.isin(z["guns"].ravel(), kind)
            for kind in [
                ["ak47"],
                ["m4a1_silencer", "m4a1"],
                ["mp9", "mac10"],
                ["deagle"],
                ["glock", "usp_silencer"],
                ["awp"],
            ]
        ],
        axis=-1,
    )
    self_ = np.c_[
        b[:, 5:8],
        b[:, 8].clip(0, 20),
        b[:, 9:12],
        b[:, 14] > 0,
        angles,
        aim,
        np.exp(-angles),
        wall,
        veil,
        aim * wall * ~veil,
        count,
        age,
        age == 0,
        period.clip(0, 17),
        previous,
        named,
        team.sum(1),
        (team * x[..., 5]).sum(1),
        (team * x[..., 7]).sum(1),
    ]
    hist = c["history"]
    prev = hist[:, 0, 5] > 0
    movement = (b[:, :3] - hist[:, 0, :3]) * prev[:, None]
    advance = (movement * g["direction"]).sum(1)
    lateral = (movement * g["lateral"]).sum(1)
    vel = np.c_[prev, advance, abs(lateral), np.linalg.norm(movement, axis=1), g["held"][:, 0]]
    self_ = np.c_[self_, vel]
    main = np.c_[
        side, c["frame"].seconds.to_numpy(), dist, np.exp(-dist / 600), abs(a[:, 2] - b[:, 2]), self_, self_[rev]
    ]
    enemy = np.arange(5) + 5 * (1 - side[:, None])
    other = (enemy != c["j"][:, None]) & g["live"]
    error = z["aim"][p[:, None], enemy, c["i"][:, None]]
    threat = np.exp(-error / 12) * other
    visible = (g["vis"] > 0) & ~g["smoke"] & other
    opportunity = visible * np.exp(-error / 12)
    third = np.c_[other.sum(1), threat.max(1), visible.sum(1), opportunity.max(1), opportunity.sum(1)]
    third = np.c_[third, third[rev]]
    aimonly = np.c_[threat.max(1), threat.sum(1)]
    sight = np.c_[visible.sum(1), visible.any(1)]
    # Permute the non-duel opponents cyclically among living slots only.
    shifted = np.zeros_like(threat)
    for m in range(1, 5):
        active = other.sum(1) == m
        source = threat[active][other[active]].reshape(-1, m)
        if len(source):
            shifted[active[:, None] & other] = np.roll(source, 1, axis=1).ravel()
    assert np.allclose(shifted.sum(1), threat.sum(1))
    misplaced = visible * shifted
    fake = np.c_[other.sum(1), threat.max(1), visible.sum(1), misplaced.max(1), misplaced.sum(1)]

    free = g["free"]
    weight = 24 / abs(g["steps"])

    def near(m):
        return (m * weight).max(1)

    room = np.c_[free[:, 0].mean(1), near(free[:, 0]), free[:, 1].mean(1), near(free[:, 1])]
    room = np.c_[room, room[rev]]
    simple = np.c_[main, room]
    base = np.c_[simple, third]
    idx = np.arange(n)
    rival = c["j"] % 5
    line = g["line"][idx, :, :, rival]
    current = g["vis"][idx, rival]
    assert np.array_equal(current, wall[rev] * 4)
    exposed = current > 0
    hidden = free & (line == 0)
    c["exposed"] = exposed
    c["movement"] = lateral
    c["escape"] = hidden[:, 0]
    c["distance"] = dist
    c["third"] = visible.any(1)
    c["threat"] = opportunity.max(1)
    c["blocked"] = veil[rev]
    c["room"] = free[:, 0]

    def cover(axis):
        safe = hidden[:, axis, :]
        near_left = near(safe[:, :] * (g["steps"] < 0))
        near_right = near(safe[:, :] * (g["steps"] > 0))
        partial = (np.maximum(current[:, None] - line[:, axis], 0) * free[:, axis] * weight).max(1) / 4
        return np.c_[near(safe) * exposed, np.minimum(near_left, near_right) * exposed, partial]

    escape = cover(0)
    long = cover(1)
    opening = free[:, 0] & (line[:, 0] > 0)
    carry = hidden[:, 0] & ((lateral[:, None] * g["steps"]) > 0)
    other_lines = ((g["line"][:, 0] > 0) & other[:, None, :]).any(2)
    allsafe = hidden[:, 0] & ~other_lines
    own = np.c_[
        near(carry) * exposed * np.tanh(abs(lateral) / 30),
        near(opening) * (~exposed),
        near(allsafe) * exposed,
        near(hidden[:, 0] & other_lines) * exposed,
        near(other_lines & free[:, 0]),
    ]
    alt = np.c_[base, escape]
    both = np.c_[alt, escape[rev]]
    return dict(
        simple=simple,
        angle=np.c_[simple, aimonly, aimonly[rev]],
        sight=np.c_[simple, sight, sight[rev]],
        scramble=np.c_[simple, fake, fake[rev]],
        base=base,
        escape=alt,
        longitudinal=np.c_[base, long],
        reverse=np.c_[base, escape[rev]],
        both=both,
        allies=np.c_[both, own, own[rev]],
    )


def model(z, design, y, split):
    pred = {}
    for train, test in zip(*z["flags"][split], strict=True):
        train = train.repeat(2)
        test = test.repeat(2)
        assert not (train & test).any()
        for name, mat in design.items():
            raw = mat.astype(float)
            mu = raw[train].mean(0)
            sigma = raw[train].std(0)
            f = np.c_[np.ones(len(mat)), (raw - mu) / np.where(sigma > 1e-7, sigma, 1)]
            for key, t in y.items():
                if name in ("angle", "sight", "scramble") and key not in ("death", "other"):
                    continue
                if name in ("reverse", "longitudinal", "both") and key not in ("death", "actual32", "break32"):
                    continue
                if name in ("simple", "allies") and key in ("actual64", "break64", "immediate", "convert"):
                    continue
                if split == "teams" and key not in ("death", "delayed", "other", "actual32"):
                    continue
                coef = logistic(f[train], t[train], penalty=30.0)
                pred.setdefault(key, {}).setdefault(name, np.full(len(t), np.nan))[test] = expit(f[test] @ coef)
    for models in pred.values():
        for score in models.values():
            assert np.isfinite(score).all()
    return pred


def prepare():
    z = assemble()
    annotate(z)
    from laurelcue16 import design

    design(z)
    names(z)
    c = gather(z)
    g = probes(z, c)
    y = labels(c)
    x = features(z, c, g)
    return z, c, g, x, y


def metrics(c, y, bank, split, rows):
    frame = c["frame"]
    for key, models in bank.items():
        groups = {"all": np.ones(len(frame), bool)}
        if key in ("death", "actual32", "break32") and split == "strict":
            groups.update(
                core=c["core"],
                extra=~c["core"],
                open=c["exposed"] & ~c["blocked"],
                either=c["third"],
                clear=c["exposed"],
                safe=c["escape"].any(1) & c["exposed"],
                first=~pd.DataFrame(np.c_[c["r"], c["i"]]).duplicated().to_numpy(),
            )
        for scope, m in groups.items():
            pairs = [("base", "escape")]
            if scope == "all":
                if "simple" in models:
                    pairs.extend([("simple", "base"), ("base", "allies")])
                if "angle" in models:
                    pairs.extend([(q, "base") for q in ["angle", "sight", "scramble"]])
                if "reverse" in models:
                    pairs.extend(
                        [
                            ("base", "longitudinal"),
                            ("base", "reverse"),
                            ("longitudinal", "escape"),
                            ("reverse", "escape"),
                            ("reverse", "both"),
                        ]
                    )
            state = y[key][m]
            sub = frame.iloc[m]
            for ref, test in pairs:
                b = models[ref][m]
                a = models[test][m]
                delta = (b - state) ** 2 - (a - state) ** 2

                def nll(v, state=state):
                    return -np.log(np.where(state, v, 1 - v).clip(1e-10)).mean()

                def ece(v, state=state):
                    return abs(np.bincount((v * 10).astype(int).clip(0, 9), v - state)).sum() / len(v)

                rows.append(
                    dict(
                        task=key,
                        split=split,
                        scope=scope,
                        ref=ref,
                        model=test,
                        n=len(a),
                        series=sub.series.nunique(),
                        rounds=len(np.unique(c["r"][m])),
                        hits=state.sum(),
                        rate=state.mean(),
                        estimate=a.mean(),
                        base=((b - state) ** 2).mean(),
                        score=((a - state) ** 2).mean(),
                        gain=delta.mean(),
                        ref_nll=nll(b),
                        nll=nll(a),
                        ref_ece=ece(b),
                        ece=ece(a),
                        **stats(sub, delta),
                    )
                )


def audit(c, g, y, pred, rows):
    frame = c["frame"]
    exposed = c["exposed"]
    escape = c["escape"]
    safe = escape.any(1)
    steps = g["steps"]
    room = c["room"]
    near = (escape & (abs(steps) <= 48)).any(1)
    one = escape[:, :3].any(1) ^ escape[:, 3:].any(1)
    sign = np.where(escape[:, 3:].any(1), 1, -1)
    hist = c["history"]
    actual = ((hist[:, 3, :3] - c["now"][:, :3]) * g["lateral"]).sum(1) * sign
    used = (actual >= 16) & (hist[:, 3, 5] > 0)
    away = (actual <= -16) & (hist[:, 3, 5] > 0)
    moving = c["movement"] * sign
    cases = dict(
        all=exposed | ~exposed,
        exposed=exposed,
        near=exposed & near,
        far=exposed & safe & ~near,
        none=exposed & ~safe,
        room_no_cover=exposed & ~safe & room.any(1),
        unique=exposed & one,
        atrest=exposed & one & (abs(moving) < 8),
        inward=exposed & one & (moving >= 8),
        outward=exposed & one & (moving <= -8),
        extra=exposed & c["third"],
        duel=exposed & ~c["third"],
    )
    for name, m in cases.items():
        rows.append(
            dict(
                task="geometry",
                scope=name,
                n=m.sum(),
                series=frame.series[m].nunique(),
                hits=y["death"][m].sum(),
                rate=y["death"][m].mean(),
                estimate=pred["death"]["base"][m].mean(),
                forecast=pred["death"]["escape"][m].mean(),
                fast=y["immediate"][m].sum(),
                late=y["delayed"][m].sum(),
                others=y["other"][m].sum(),
                converted=y["convert"][m].sum(),
                won=y["win"][m].sum(),
                lost_ray=y["break32"][m].sum(),
                lost_ray_1s=y["break64"][m].sum(),
                both_hidden=y["actual32"][m].sum(),
                toward=(m & used & one).sum(),
                away=(m & away & one).sum(),
                single=(m & one).sum(),
            )
        )
    for key, threshold in (("death", 0.5), ("delayed", 0.2), ("other", 0.15)):
        for name, score in pred[key].items():
            ids = np.flatnonzero(score >= threshold)
            if len(ids) == 0:
                continue
            order = ids[np.lexsort((c["i"][ids], -score[ids], c["tick"][ids], c["r"][ids]))]
            pick = order[np.unique(c["r"][order], return_index=True)[1]]
            hits = y[key][pick]
            lead = c["lead"][pick][hits]
            rows.append(
                dict(
                    task=key + "_call",
                    scope="first",
                    model=name,
                    n=len(pick),
                    hits=hits.sum(),
                    rate=hits.mean(),
                    estimate=score[pick].mean(),
                    late=(lead >= 64).sum(),
                    median_lead=np.median(lead) / 64 if len(lead) else np.nan,
                    others=y["other"][pick].sum(),
                    fast=y["immediate"][pick].sum(),
                    threshold=threshold,
                )
            )


def main():
    z, c, g, x, y = prepare()
    c["core"] = z["core"][c["pair"]]
    for step, col in ((32, 3), (64, 4)):
        alive = c["history"][:, col, 5] > 0
        y["break" + str(step)] = c["exposed"] & alive & (g["frozen"][:, col] == 0)
        y["actual" + str(step)] = c["exposed"] & alive & alive[c["swap"]] & (g["held"][:, col] == 0)
        print("poses", step, alive.sum(), "missing", (~alive & (c["lead"] > step)).sum(), flush=True)
    rows = []
    for split in ("strict", "teams"):
        pred = model(z, x, y, split)
        metrics(c, y, pred, split, rows)
        if split == "strict":
            audit(c, g, y, pred, rows)
            cache = {
                k: c[k]
                for k in (
                    "r",
                    "tick",
                    "i",
                    "j",
                    "lead",
                    "who",
                    "finish",
                    "gun",
                    "exposed",
                    "escape",
                    "movement",
                    "third",
                    "distance",
                )
            }
            cache.update({task + "_" + name: v for task, b in pred.items() for name, v in b.items()})
            np.savez(OUT / "meranticue-local.npz", **cache)
            f = pd.DataFrame(rows)
            print(
                f.query("scope=='all' and ref=='base' and model=='escape'")[
                    ["task", "base", "score", "gain", "series_low", "series_high"]
                ].to_string(index=False),
                flush=True,
            )
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "meranticue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        extract()
    else:
        main()
