"""Salal. At the first damage tick, who has an opening to punish the shooter?

Development only. Fixed primary: binary Brier for a different living
teammate of the victim killing the shooter at +1..128 ticks, comparing
Motion to Static on strict held series. Take every fresh qualifying
Refugegrid opposing firearm injury. No other gun injury to that victim
in the preceding 64 ticks, no tie at impact, at least a second since
freeze and still preplant. Require a living shooter and a living ally
of the victim at the end of the tick. A victim may die at impact.
Use the victim's last pre-impact pose if dead. Retain early round ends,
later plants, repeated episodes and overlapping windows. Count kills
by any means. Trade requires the shooter to kill the victim first
(including at the impact tick). Delayed requires at least 64 ticks
between forecast and response, including earlier responses as negatives.

The spectator knows which shooter just landed the hit. No later poses,
events or elapsed round duration enter forecasts. Static includes
resources, roster, current movement speed, distance, weapon status, aim,
smoke-adjusted clear rays and recent firearm events. Freeze stance, aim
and active smoke while extending the last 16 ticks of planar movement
at up to 250 units/s for 16, 32 and 48 ticks. Stop when eye or torso
would cross a wall or a local floor probe lacks support. No dynamics,
navigation, player collisions or predictive turning. These are geometric
opportunities only. Clip and reload and the reported flash duration are
proxies for readiness. They cannot verify what anyone saw or heard.

Reverse flips the helper velocity only. Prior uses earlier velocities
from ticks -32..-16, initiated at the current pose. Hold freezes helper
movement. Anchor freezes the shooter. Wrong cycles helper velocities
among alive helpers, unchanged if only one. Alternate contacts describe
the strongest current engagement with a different enemy. Timing and
other controls are exploratory. Positive gain lowers Brier. Training
standardizes inside each fold, clips at six standard deviations and
uses ridge logistic regression with penalty 80. Strict excludes teams,
event and map. Overlapping panel refits are separate checks. Intervals
resample whole series with fixed predictions.

Spacing adds teammate and shooter proximity to Role's count, damage and
duel information. Heading extends Static with signed and transverse
velocities plus projected aim ignoring obstacles. Trajectory includes
Heading and Motion. Attention uses Static plus the clearest competing
angle to any other enemy. Both combines Attention and Motion. In
response to elevated response rates with a reversed-only opening,
Aperture pools projected lines by taking the better of forward and
backward helper probes at every time, discarding which direction.
Two_way includes Motion and Aperture, an exploratory follow-up.

Blocked uses no current helper ray to the shooter. Quiet means no
opposing gun hit in either direction between helpers and shooter in
ticks -32..0. Redbud restricts to qualifying Quince incoming hits
on matching absolute round, impact time, shooter and victim. In Opening,
forward_only requires a newly clear line to the shooter at projected
aim error under 20 degrees for Motion but none under Reverse. Residual
gain there is observed rate minus Static forecast. Correct_actor is
the actual killer having the strongest projected alignment. Earlier
warning diagnostics do not receive credit for later roster information.

Choice ranks a helper among actual responder cases, a separate
identification check. Static uses current alignment times visibility
plus a quarter of current alignment. Motion substitutes peak alignment
on current or projected clear rays in the first term. Alignment equals
exp(-error_degrees/16). Close chooses the nearest ally to the victim.
Weighted multiplies .25 plus the corresponding score by exp(-distance
to victim/400). Positive gains there raise accuracy. This rule followed
inspection of unweighted ranks. Calibration uses bins of width .10 with
the highest pooled above .70. Trade and Delayed use separate refits.

Alerts select the first qualifying clock in each round. All lead times
are from the actual damage tick and only among correct calls. None of
these estimates establish intentional trades or the causal benefit of
a movement. Anonymous raw observations remain local.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from quincecue16 import odds
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats


def read():
    d = development()[0]
    with np.load(OUT / "refugegrid-local.npz") as f:
        z = {k: f[k] for k in ("r", "tick", "start", "i", "j", "dmg")}
        o = np.flatnonzero(f["off"] == 0).item()
        x = f["x"][:, : o + 1]
        np.testing.assert_array_equal(f["off"][: o + 1], [-64, -32, -16, -8, -1, 0])
    i, j = z["i"], z["j"]
    slot = np.arange(10)
    live = x[:, -1, :, 5] > 0
    ally = live & (j[:, None] // 5 == slot // 5) & (j[:, None] != slot)
    q = np.arange(len(j))
    use = live[q, i] & ally.any(1)
    z = {k: v[use] for k, v in z.items()}
    live = live[use]
    x = x[use].copy()
    i, j = z["i"], z["j"]
    n = len(i)
    row = np.arange(n)
    died = ~live[row, j]
    assert (x[row, -2, j, 5] > 0).all()
    # Retain the last live position for hit victims, keeping health at zero.
    x[row[died], -1, j[died], :5] = x[row[died], -2, j[died], :5]
    missing = (x[..., 5] <= 0) & live[:, None, :]
    x[missing] = np.broadcast_to(x[:, -1:], x.shape)[missing]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    frame["seconds"] = (z["tick"] - z["start"]) / 64
    with np.load(OUT / "islegrid-local.npz") as f:
        idx = np.searchsorted(f["r"], z["r"])
        np.testing.assert_array_equal(f["r"][idx], z["r"])
        folds = {
            key: (f[key + "_train"][:, idx], f[key + "_test"][:, idx]) for key in ("strict", "maps", "teams", "extra")
        }
    # Directly align the original Redbud clocks where the actual injury
    # is still preplant and meets the stricter eligibility requirements.
    with np.load(OUT / "quincecue-strict-local.npz") as f:
        incoming = f["incoming"]
        first = incoming.min(1)
        who = incoming.argmin(1)
        keep = (
            (first >= 64)
            & (first <= 192)
            & ((incoming == first[:, None]).sum(1) == 1)
            & f["valid"][np.arange(len(first)), who]
        )
        r = d.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
        ticks = d.seconds.to_numpy()[f["r"]] * 64 + first
        rows = list(zip(r[f["r"]], ticks, f["enemy"][np.arange(len(first)), who], f["i"], strict=True))
        wanted = {rows[k] for k in np.flatnonzero(keep)}
        assert len(wanted) == 1149
        current = zip(r[z["r"]], z["tick"] - z["start"], i, j, strict=True)
        redbud = np.array([k in wanted for k in current])
    print("fresh", len(z["r"]), "fatal", died.sum(), "missing", missing.sum(), "redbud", redbud.sum(), flush=True)
    z.update(x=x, ally=ally[use], live=live, frame=frame, folds=folds, died=died, redbud=redbud)
    return z


def events(z):
    with np.load(OUT / "popfire-local.npz") as f:
        assert len(f["done"]) == 83
        t = f["events"]
    t = t[t[:, 5] <= 2]
    n = len(z["r"])
    when = np.full(n, 129)
    killer = np.full(n, -1)
    fatal = np.full(n, 129)
    hist = np.zeros((n, 10, 4), bool)
    for k, (r, clock, i, j) in enumerate(zip(z["r"], z["tick"], z["i"], z["j"], strict=True)):
        a, b = np.searchsorted(t[:, 0], [r, r + 1])
        _, tick, src, dst, gun, kind, amount = t[a:b].T
        dt = tick - clock
        shot = (kind == 2) & (gun == 1) & (src >= 0)
        gunhit = (kind == 0) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (amount > 0)
        assert ((dt == 0) & gunhit & (src == i) & (dst == j)).any()
        pre = (dt >= -32) & (dt <= 0)
        hist[k, src[pre & shot], 0] = True
        hist[k, src[pre & gunhit & (dst == i)], 1] = True
        hist[k, dst[pre & gunhit & (src == i)], 2] = True
        hist[k, src[pre & gunhit & (dst != i)], 3] = True
        lost = (kind == 1) & (dst == j) & (src == i) & (dt >= 0) & (dt <= 128)
        fatal[k] = dt[lost].min(initial=129)
        answer = (kind == 1) & (dst == i) & (src >= 0) & (src // 5 == j // 5) & (src != j) & (dt > 0) & (dt <= 128)
        if answer.any():
            who = src[answer].item()
            if z["ally"][k, who]:
                when[k] = dt[answer].item()
                killer[k] = who
    assert (z["died"] == (fatal == 0)).all()
    z.update(history=hist, when=when, killer=killer, fatal=fatal)
    print("response", sum(when <= 128), "trade", sum((when <= 128) & (fatal < when)), flush=True)


def geometry(z):
    x = z["x"]
    current = x[:, -1]
    n = len(current)
    i = z["i"]
    eye = current[..., :3].copy()
    eye[..., 2] += 64 - 18 * current[..., 11]
    torso = current[..., :3].copy()
    torso[..., 2] += 45 - 14 * current[..., 11]
    yaw, pitch = np.deg2rad(current[..., 3]), np.deg2rad(current[..., 4])
    aim = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)

    def velocity(a, b):
        v = x[:, a, :, :3] - x[:, b, :, :3]
        v[..., 2] = 0
        v *= np.minimum(1, 62.5 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
        return v

    move = velocity(-1, 2)
    lag = velocity(2, 1)
    # Four possible allies, stored by absolute slot.
    peer = np.tile(np.arange(10), (n, 1))
    for count in range(2, 5):
        a, b = np.where(z["ally"] & (z["ally"].sum(1)[:, None] == count))
        peer[a, b] = np.roll(b.reshape(-1, count), 1, axis=1).ravel()
    smoke = clouds(z["frame"])
    bank = {k: np.zeros((n, 10, 3, 3), "f") for k in ("motion", "reverse", "prior", "hold", "anchor", "wrong")}
    now = np.zeros((n, 10, 10, 3), "f")
    for name, ix in z["frame"].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)

        def ray(r, a, b, da=0, db=0, scene=scene):
            start = eye[r, a] + da
            end = torso[r, b] + db
            high = eye[r, b] + db
            ok = clear(scene, start, end) | clear(scene, start, high)
            v = np.flatnonzero(ok)
            if len(v):
                ok[v] &= ~obscured(smoke, r[v], start[v], end[v])
            dp = end - start
            theta = np.sum(aim[r, a] * dp, 1) / np.linalg.norm(dp, axis=1).clip(min=1)
            focus = np.exp(-np.degrees(np.arccos(theta.clip(-1, 1))) / 16)
            return np.c_[ok, focus, ok * focus]

        enemy = (np.arange(10) // 5 == i[ix, None] // 5) & z["live"][ix]
        rr, a, b = np.where(z["ally"][ix, :, None] & enemy[:, None, :])
        r = ix[rr]
        now[r, a, b] = ray(r, a, b)
        now[r, b, a] = ray(r, b, a)
        rr, a = np.where(z["ally"][ix])
        r = ix[rr]
        b = i[r]

        def walk(src, v, r=r, scene=scene):
            step = np.zeros_like(v)
            active = (v * v).sum(1) > 0
            result = []
            for _ in range(3):
                q = np.flatnonzero(active)
                if len(q):
                    head = eye[r[q], src[q]] + step[q]
                    mid = torso[r[q], src[q]] + step[q]
                    feet = current[r[q], src[q], :3] + step[q] + v[q]
                    safe = clear(scene, head, head + v[q]) & clear(scene, mid, mid + v[q])
                    safe &= ~clear(scene, feet + np.array([0, 0, 18], "f"), feet - np.array([0, 0, 42], "f"))
                    active[q] = safe
                    step[active] += v[active]
                result.append(step.copy())
            return result

        fwd = walk(a, move[r, a])
        threat = walk(b, move[r, b])
        no = [0] * 3
        for key, du, dv in [
            ("motion", fwd, threat),
            ("reverse", walk(a, -move[r, a]), threat),
            ("hold", no, threat),
            ("prior", walk(a, lag[r, a]), walk(b, lag[r, b])),
            ("anchor", fwd, no),
            ("wrong", walk(a, move[r, peer[r, a]]), threat),
        ]:
            for l in range(3):
                bank[key][r, a, l] = ray(r, a, b, du[l], dv[l])
        del mesh, scene, tri
    z.update(now=now, bank=bank, move=move, aim=aim, eye=eye, torso=torso)


def call(rows, z, p, test, y, split, task):
    frame = z["frame"]
    group = frame.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
    trade = (z["when"] <= 128) & (z["fatal"] < z["when"])

    def first(candidates, v):
        use = np.flatnonzero(test & candidates)
        key = np.lexsort((z["j"][use], z["i"][use], -v[use], z["tick"][use], group[use]))
        a = use[key]
        return a[np.unique(group[a], return_index=True)[1]]

    def report(name, ids, level, scope):
        if not len(ids):
            return
        q = p[name][ids]
        marked = ids[y[ids]]
        lead = z["when"][marked]
        rows.append(
            dict(
                task=task + "_alert",
                split=split,
                scope=scope,
                model=name,
                threshold=level,
                n=len(ids),
                events=len(marked),
                rate=y[ids].mean(),
                forecast=q.mean(),
                median_lead=np.median(lead) / 64 if len(lead) else np.nan,
                late=(lead >= 64).sum(),
                trades=trade[marked].sum(),
                prior_fight=(~z["quiet"][marked]).sum(),
                visible=z["visible"][marked].sum(),
                recipient_dead=z["died"][marked].sum(),
            )
        )

    levels = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8) if split == "strict" else (0.3,)
    if task == "delayed":
        levels = (0.10, 0.15, 0.20) if split == "strict" else (0.10,)
    for level in levels:
        for key in [k for k in ("static", "motion", "aperture", "two_way") if k in p]:
            v = p[key]
            report(key, first(v >= level, v), level, "first")
            if split == "strict" and task == "answer":
                report(key, first((v >= level) & ~z["visible"], v), level, "blocked")
                report(key, first((v >= level) & z["redbud"], v), level, "redbud")
    if task != "answer" or split != "strict":
        return
    for key in ("static", "motion"):
        v = p[key]
        for n in range(8):
            m = (v >= n * 0.1) & test
            if n < 7:
                m &= v < (n + 1) * 0.1
            if m.any():
                rows.append(
                    dict(
                        task="calibration",
                        split=split,
                        scope="all",
                        model=key,
                        threshold=n * 0.1,
                        n=m.sum(),
                        events=y[m].sum(),
                        rate=y[m].mean(),
                        forecast=v[m].mean(),
                    )
                )
    for scope, mask in [
        ("all", test),
        ("blocked", ~z["visible"]),
        ("quiet", z["quiet"]),
        ("redbud", z["redbud"]),
        ("multiple", z["ally"].sum(1) > 1),
    ]:
        v = test & mask & y
        rank = {k: np.where(z["ally"], a, -1).argmax(1)[v] == z["killer"][v] for k, a in z["ranks"].items()}
        for key, right in rank.items():
            if key == "motion" or key.startswith("weighted"):
                continue
            gain = rank["motion"].astype(float) - right
            rows.append(
                dict(
                    task="choice",
                    split=split,
                    scope=scope,
                    model="motion",
                    ref=key,
                    n=v.sum(),
                    events=rank["motion"].sum(),
                    base=right.mean(),
                    score=rank["motion"].mean(),
                    gain=gain.mean(),
                    **stats(frame.iloc[v], gain),
                )
            )
        for key in ("close", "weighted_static", "weighted_reverse", "motion", "weighted_prior"):
            right = rank[key]
            gain = rank["weighted"].astype(float) - right
            rows.append(
                dict(
                    task="choice",
                    split=split,
                    scope=scope,
                    model="weighted",
                    ref=key,
                    n=v.sum(),
                    events=rank["weighted"].sum(),
                    base=right.mean(),
                    score=rank["weighted"].mean(),
                    gain=gain.mean(),
                    **stats(frame.iloc[v], gain),
                )
            )
    # No ally has a line to the shooter, but one could become exposed
    # with frozen aim within 20 degrees.
    for scope, mask in [
        ("forward_only", z["advance"] & ~z["retreat"]),
        ("reverse_only", z["retreat"] & ~z["advance"]),
        ("both", z["advance"] & z["retreat"]),
        ("neither", ~z["advance"] & ~z["retreat"]),
    ]:
        m = test & mask & ~z["visible"]
        right = z["actor"] == z["killer"]
        residual = y[m].astype(float) - p["static"][m]
        rows.append(
            dict(
                task="opening",
                split=split,
                scope=scope,
                model="motion",
                ref="static",
                n=m.sum(),
                events=y[m].sum(),
                rate=y[m].mean(),
                forecast=p["motion"][m].mean(),
                ref_forecast=p["static"][m].mean(),
                gain=residual.mean(),
                late=(m & y & (z["when"] >= 64)).sum(),
                trades=trade[m].sum(),
                correct_actor=right[m].sum() if scope in ("forward_only", "both") else np.nan,
                **stats(frame.iloc[m], residual),
            )
        )
        if scope == "forward_only":
            ix = first(m, p["motion"])
            for k in ix[np.argsort(-p["motion"][ix])][:6]:
                print(
                    "opening",
                    z["r"][k],
                    z["tick"][k],
                    z["i"][k],
                    z["j"][k],
                    z["actor"][k],
                    round(p["motion"][k], 4),
                    round(p["static"][k], 4),
                    z["killer"][k],
                    z["when"][k],
                    z["fatal"][k],
                    flush=True,
                )


def features(z):
    c = z["x"][:, -1]
    i, j = z["i"], z["j"]
    row = np.arange(len(i))
    ally = z["ally"]
    a = c[row, i]
    b = c[row, j]

    def best(v):
        return np.max(v * ally, axis=1)

    def total(v):
        return np.sum(v * ally, axis=1)

    def distance_to(p):
        return np.linalg.norm(c[:, :, :3] - p[:, None, :3], axis=2)

    ds = distance_to(a)
    dv = distance_to(b)
    close = np.exp(-dv / 400)
    near = np.exp(-ds / 600)
    z["distance"] = np.where(ally, dv, np.inf).min(1)
    speed = np.linalg.norm(z["move"], axis=2)
    dry = (c[:, :, 8] > 0) & (c[:, :, 9] == 0)
    ready = dry * (0.35 + 0.65 * (c[:, :, 14] <= 0))
    busy = z["history"].astype(float)
    hp = c[:, :, 5]
    gear = c[:, :, 7]
    base = np.c_[
        i < 5,
        z["frame"].seconds,
        ally.sum(1),
        z["live"].sum(1),
        z["died"],
        z["dmg"],
        np.exp(-ds[row, j] / 650),
        a[:, [5, 6, 7, 8, 9, 10, 11, 14]],
        b[:, 5],
        speed[row, i],
        total(hp),
        total(gear),
    ]
    spacing = np.c_[
        base,
        best(close),
        total(close),
        best(near),
        total(near),
        best(close * dry),
        best(near * ready),
        best(close * (np.abs(c[:, :, 2] - b[:, None, 2]) < 70)),
        best(close * gear),
        best(close * speed),
        best(near * speed),
    ]
    now = z["now"]
    sight, align, focus = now[row, :, i].transpose(2, 0, 1)
    rev, enemy_aim, face = now[row, i].transpose(2, 0, 1)
    static = np.c_[
        spacing,
        best(sight),
        best(rev),
        total(sight),
        best(align),
        best(align * near),
        best(close * align),
        best(focus),
        best(focus * ready),
        best(focus * near),
        best(face),
        best(face * align),
        best(enemy_aim * near),
        best(near * sight),
        best(sight * ready),
        best(near * busy[:, :, 0]),
        best(busy[:, :, 1]),
        best(busy[:, :, 2]),
        best(near * busy[:, :, 3]),
    ]
    z.update(
        visible=best(sight) > 0, aligned=best(focus) > np.exp(-20 / 16), quiet=best(busy[:, :, 1] + busy[:, :, 2]) == 0
    )
    # The same helper may be looking at, or exposed to, a different enemy.
    other = np.arange(10) != i[:, None]
    alternative = (now[:, :, :, 2] * other[:, None, :]).max(2)
    incoming = (now[:, :, :, 2] * other[:, :, None]).max(1)
    engaged = np.c_[
        best(alternative),
        best(alternative * near),
        best(incoming),
        best(incoming * align),
        best(alternative * close),
        best(incoming * close),
    ]
    # Non-ray control. Compare raw trajectory headings with impact
    # geometry, without conditioning on whether a new line is clear.
    line = z["torso"][row, i, None, :] - z["eye"]
    norm = np.linalg.norm(line, axis=2).clip(min=1)
    move = z["move"]

    def toward(v, axis):
        return (v * axis).sum(2) / np.linalg.norm(axis, axis=2).clip(min=1)

    toward_attacker = toward(move, line) / 62.5
    toward_victim = toward(move, b[:, None, :3] - c[:, :, :3]) / 62.5
    relative = move - move[row, i, None, :]
    projected = line - relative * 2
    aligned = np.exp(-np.degrees(np.arccos(toward(z["aim"], projected).clip(-1, 1))) / 16)
    transverse = np.maximum(0, (speed / 62.5) ** 2 - toward_attacker**2) ** 0.5
    race = (norm - np.linalg.norm(projected, axis=2)) / 125
    run = np.c_[
        best(toward_attacker),
        best(toward_victim),
        best(toward_attacker * close),
        best(toward_victim * close),
        best(transverse * close),
        best(toward_attacker * align),
        best(-toward_attacker * align),
        best(transverse * align),
        best(race * align),
        best(race * near),
        best(aligned),
        best(aligned * close),
        best(aligned * near),
    ]
    z["ranks"] = {"close": close, "direct": align, "static": focus + 0.25 * align}
    out = dict(heading=np.c_[static, run], role=base, spacing=spacing, static=static, attention=np.c_[static, engaged])
    paths = dict(z["bank"])
    paths["aperture"] = np.maximum(paths["motion"], paths["reverse"])
    for name, bank in paths.items():
        apparent = bank[:, :, :, 0]
        exposure = apparent.max(2)
        strongest = bank[:, :, :, 2].max(2)
        new = exposure * (1 - sight)
        fresh = new * strongest
        dwells = apparent.mean(2)
        late = apparent[:, :, 2]
        dynamic = np.c_[
            best(exposure),
            best(new),
            best(fresh),
            best(strongest),
            best(fresh * ready),
            best(exposure * near),
            best(new * close),
            best(dwells),
            best(dwells * align),
            best(apparent[:, :, 0] * align),
            best(late * align),
            best((1 - late) * focus),
            total(strongest),
        ]
        out[name] = np.c_[static, dynamic]
        z["ranks"][name] = np.maximum(focus, strongest) + 0.25 * align
        if name == "motion":
            z["advance"] = best(fresh) > np.exp(-20 / 16)
            z["actor"] = np.where(ally, fresh, -1).argmax(1)
            out["trajectory"] = np.c_[static, run, dynamic]
            out["both"] = np.c_[static, dynamic, engaged]
        elif name == "reverse":
            z["retreat"] = best(fresh) > np.exp(-20 / 16)
    out["two_way"] = np.c_[out["motion"], out["aperture"][:, static.shape[1] :]]
    for key, label in [
        ("weighted", "motion"),
        ("weighted_static", "static"),
        ("weighted_reverse", "reverse"),
        ("weighted_prior", "prior"),
    ]:
        z["ranks"][key] = close * (0.25 + z["ranks"][label])
    return {name: x.astype(float) for name, x in out.items()}


def fit(z, design, split, target, models):
    tr, te = z["folds"][split]
    assert not (tr & te).any() and (te.sum(0) <= 1).all()
    p = {}
    for name in models:
        x = design[name]
        q = np.zeros(len(target))
        for a, b in zip(tr, te, strict=True):
            if b.any():
                q[b] = odds(x, a, b, target)
        p[name] = q
    return p, te.any(0)


def assess(rows, z, p, test, target, split, task):
    frame = z["frame"]

    def loss(ref, model, m, scope):
        if not m.any():
            return
        truth = target[m]
        a = p[ref][m]
        b = p[model][m]
        base = (a - truth) ** 2
        score = (b - truth) ** 2

        def ece(q):
            bins = (q * 10).astype(int).clip(0, 9)
            return abs(np.bincount(bins, q - truth)).sum() / len(truth)

        def nll(q):
            return -np.log(np.where(truth, q, 1 - q).clip(min=1e-12)).mean()

        rows.append(
            dict(
                task=task,
                split=split,
                scope=scope,
                ref=ref,
                model=model,
                n=m.sum(),
                events=truth.sum(),
                rate=truth.mean(),
                forecast=b.mean(),
                ref_forecast=a.mean(),
                score=score.mean(),
                base=base.mean(),
                gain=(base - score).mean(),
                ece=ece(b),
                ref_ece=ece(a),
                nll=nll(b),
                ref_nll=nll(a),
                **stats(frame.iloc[m], base - score),
            )
        )

    for ref, model in [
        ("aperture", "motion"),
        ("static", "aperture"),
        ("motion", "two_way"),
        ("aperture", "two_way"),
        ("heading", "trajectory"),
        ("heading", "motion"),
        ("motion", "trajectory"),
        ("role", "spacing"),
        ("spacing", "static"),
        ("spacing", "motion"),
        ("static", "motion"),
        ("static", "attention"),
        ("attention", "both"),
        ("motion", "both"),
        ("prior", "motion"),
        ("hold", "motion"),
        ("anchor", "motion"),
        ("reverse", "motion"),
        ("wrong", "motion"),
    ]:
        if ref not in p or model not in p:
            continue
        loss(ref, model, test, "all")
        if (
            split == "strict"
            and task == "answer"
            and model == "motion"
            and ref in ("static", "reverse", "spacing", "hold")
        ):
            for name, mask in [
                ("redbud", z["redbud"]),
                ("quiet", z["quiet"]),
                ("blocked", ~z["visible"]),
                ("fatal", z["died"]),
                ("survived", ~z["died"]),
                ("multiple", z["ally"].sum(1) >= 2),
                ("close", z["distance"] <= 250),
            ]:
                loss(ref, model, test & mask, name)
    t = pd.DataFrame(rows)
    print(
        t[(t.split == split) & (t.scope == "all") & (t.task == task)][
            ["task", "split", "ref", "model", "n", "events", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False),
        flush=True,
    )


def main():
    z = read()
    events(z)
    geometry(z)
    design = features(z)
    when = z["when"]
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        for task, y in [
            ("answer", when <= 128),
            ("delayed", (when <= 128) & (when >= 64)),
            ("trade", (when <= 128) & (when > z["fatal"])),
        ]:
            models = (
                tuple(design)
                if task == "answer" and split == "strict"
                else ("spacing", "static", "motion", "reverse", "hold", "heading", "trajectory", "aperture", "two_way")
                if task == "answer"
                else ("spacing", "static", "motion", "reverse", "hold")
            )
            p, test = fit(z, design, split, y, models)
            assess(rows, z, p, test, y, split, task)
            call(rows, z, p, test, y, split, task)
    pd.DataFrame(rows).to_csv(OUT / "salalcue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
