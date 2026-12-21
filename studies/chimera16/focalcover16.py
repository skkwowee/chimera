"""Who opens an incoming line, who forms a crossfire, and who covers it?

Development pre- and postplant, one record per living player with at
least one opposing observer whose eye-to-body static segment is clear
at the pause. Four sight16 segments per observer. New means none clear
at -0.5 s, sustained means clear at both endpoints, not necessarily
continuously. Cross the two endpoint poses to isolate geometrical
sufficiency of observer motion, subject motion, both, or either. These
include stance changes. For 8 Hz intermediate samples use the historical
poseprior XYZ and interpolate crouch between sampled endpoints. Neither
bleed through moving props nor exact smoke shape is known.

At each pause rank threats by visibility proxy, loaded gun, facing and
proximity. Count pressure only when a loaded non-reloading opponent has a
possible unflashed view. Cover asks whether another such ally has a line
to the primary opponent. Controls reassign the cover target and exchange
the orientations of living secondary opponents. No forecasts use actual
killers or observations beyond the pause. All follow-up clocks are labels.

Geometry includes only primary strength, equipment, positional and team
context and marginal counts of static openings. Ordinary adds 0.5 s
line status and historical ready sight. Current adds mixed endpoint
tests and 8 Hz history. Pressure and cover add the respective block
to current. Full uses both. Count adds only the two binary flags.
Stale uses previous aim, view and readiness with current static lines.
Dry ignores smoke and flash for additional threats and cover, never for
the primary observer. Swap cycles secondary aim and view only. Wrong
tests coverage directed at another living opponent. Pincer means at
least two ready threats. Wide means a ready threat at least 60 degrees
from the strongest as viewed from the subject in 3D. Angle tests add
separation only after controlling for secondary strength and distance.
Wrong_width cycles bearings among living non-primary rivals. Old_width
uses previous bearings but the same observers. Threshold sensitivities
and subgroups are exploratory. Clean requires no own recent 0.5-second
gunfire or recorded incoming opposing damage across two seconds.
Distant requires every ready observer farther than 250 game units.
Angles are from subject to observers using character origins.

Hit is first incoming opposing gun damage before outgoing by one second.
Death uses all causes at one and five seconds. Trade follows strandcover16
and permits up to two seconds after death. Lost is an eventual team loss.
Cohort rows are event counts. Predictive gain is lower Brier for the
second listed model. Contrast residuals subtract the reference model's
predicted group difference from the observed difference. They can reflect
model error and confounding. Each strict fold excludes either team's
appearances and the held map and tournament. Series and event intervals
resample whole clusters, keeping fitted predictions fixed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from exactbridge16 import partners
from history16 import DEST, OUT, development, load_forecasts
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from strandcover16 import labels


def norm(x):
    return np.linalg.norm(x, axis=-1)


def cast(scene, a, b):
    start = a[:, :3].copy()
    start[:, 2] += 64 - 18 * a[:, 11]
    end = b[:, :3].copy()
    end[:, 2] += 45 - 14 * b[:, 11]
    head = b[:, :3].copy()
    head[:, 2] += 64 - 18 * b[:, 11]
    delta = end - start
    offset = np.column_stack([-delta[:, 1], delta[:, 0], np.zeros(len(a), dtype="f")])
    offset *= 12 / norm(offset)[:, None].clip(min=1)
    return np.column_stack([clear(scene, start, p) for p in (end, head, end + offset, end - offset)])


def mix(d, h, r, i, j, rays):
    # Compact results for the preselected primary edge only.
    fine = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    crossed = np.zeros((len(r), 2), bool)
    hist = np.zeros((len(r), 5), bool)
    for name, ix in d.iloc[r].groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        q, a, b = r[ix], i[ix], j[ix]
        pre = h[q, -2, a]
        now = h[q, -1, a]
        before = h[q, -2, b]
        after = h[q, -1, b]
        for age, u, v in [(-2, pre, before), (-1, now, after)]:
            test = cast(scene, u, v)
            np.testing.assert_array_equal(test, rays[q, age, a, b])
            hist[ix, 0 if age == -2 else 4] = test.any(1)
        crossed[ix, 0] = cast(scene, now, before).any(1)
        crossed[ix, 1] = cast(scene, pre, after).any(1)
        for t in (1, 2, 3):
            u, v = pre.copy(), before.copy()
            for x, s, z in [(u, a, now), (v, b, after)]:
                x[:, :3] = fine[q, t - 5, s, :3]
                x[:, 11] += (z[:, 11] - x[:, 11]) * (t / 4)
            hist[ix, t] = cast(scene, u, v).any(1)
        del mesh, scene, tri
    assert hist[:, -1].all()
    return crossed, hist


def data(d, h):
    live = h[:, -1, :, 5] > 0
    side = np.arange(10) // 5
    foe = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    rays = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    kit = np.load(OUT / "readystate-local.npy", mmap_mode="r")
    with np.load(OUT / "pastview-local.npz") as z:
        smoke = z["smoke"][:, -2:]
        flash = z["flash"][:, -2:] > 0
        view = z["view"][:, -2:]
        possible = z["possible"][:, -2:]

    def state(k):
        geom = rays[:, k].any(3) & foe
        gun = (kit[:, k, :, 0] >= 4) & (kit[:, k, :, 1] > 0) & (kit[:, k, :, 2] == 0)
        see = possible[:, k] & foe
        ready = gun[:, :, None] & see
        deg = degrees(h[:, k])
        close = np.exp(-norm(h[:, k, :, None, :3] - h[:, k, None, :, :3]) / 1000)
        aim = np.exp(-deg / 15)
        rate = (0.2 + 0.8 * aim) * (0.5 + 0.5 * close)
        score = geom * (4.0 * ready + 2.0 * see + rate)
        return dict(geom=geom, gun=gun, see=see, ready=ready, deg=deg, aim=aim, score=score, close=close, rate=rate)

    now, prior = state(-1), state(-2)
    r, j = np.where(now["geom"].any(1))
    i = now["score"][r, :, j].argmax(1)
    assert now["geom"][r, i, j].all()
    mixed, hist = mix(d, h, r, i, j, rays)
    new = ~hist[:, 0]
    source, target = mixed.T
    recent = ~hist[:, -2]
    lost = ~hist.all(1) & ~new
    n = len(r)
    q = np.arange(n)
    allslots = np.arange(10)
    enemies = foe[r, j, :]
    allies = live[r] & (side == side[j, None]) & (allslots != j[:, None])
    other = enemies & (allslots != i[:, None])

    def rotate(mask, slot):
        trial = np.broadcast_to(slot[:, None], mask.shape)
        return np.where(mask, (allslots - trial - 1) % 5, 10).argmin(1)

    wrong = np.where(other.any(1), rotate(other, i), i)
    power = now["ready"][r, :, j]
    multiple = power.sum(1) >= 2
    solo = power.sum(1) == 1
    coverage = (now["ready"][r, :, i] & allies).any(1)
    print("exposed,new,late,pincer,cover", n, new.sum(), recent.sum(), multiple.sum(), coverage.sum(), flush=True)

    def stack(*a):
        return np.column_stack(a).astype(float)

    x = h[:, -1]
    move = x[:, :, :3] - h[:, -2, :, :3]
    speed = norm(move)
    shots = np.load(OUT / "fireclock-local.npz")["counts"]
    hurt = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].any(1)
    size = live.reshape(len(d), 2, 5).sum(2)
    own = size[r, side[j]]
    opposing = size[r, side[i]]
    post = x[r, :, 13].any(1)
    direction = x[r, i, :3] - x[r, j, :3]
    direction /= norm(direction)[:, None].clip(min=1)
    dist = now["close"][r, i, j]

    def person(a, b, flow):
        aim = now["aim"][r, a, b]
        near = now["see"][r, a, b]
        fire = shots[r, :, a]
        return stack(
            x[r, a, 5] / 100,
            x[r, a, 6] / 100,
            x[r, a, 7] / 5000,
            x[r, a, 11],
            speed[r, a],
            (move[r, a] * flow).sum(1),
            flash[r, -1, a],
            fire[:, -1] > 0,
            fire.any(1),
            hurt[r, a, b],
            kit[r, -1, a, 0] == 4,
            kit[r, -1, a, 1] < 3,
            now["gun"][r, a],
            near,
            now["ready"][r, a, b],
            view[r, -1, a, b],
            aim,
            aim**4,
            aim * near,
            aim * now["ready"][r, a, b],
            aim * dist,
            prior["aim"][r, a, b],
            rays[r, -1, a, b].sum(1),
        )

    baseline = stack(
        j < 5,
        d.seconds.to_numpy()[r],
        post,
        post * (j < 5),
        own,
        opposing,
        own == 1,
        opposing == 1,
        dist,
        dist**2,
        smoke[r, -1, i, j],
        now["geom"][r, :, j].sum(1),
        now["geom"][r, j, :].sum(1),
        (now["close"][r, j, :] * allies).max(1),
        (now["close"][r, j, :] * other).max(1),
        now["aim"][r, i, j] * now["aim"][r, j, i],
        person(j, i, direction),
        person(i, j, -direction),
    )
    primary = now["ready"][r, i, j]
    assert np.array_equal(primary, solo | multiple)
    opening = stack(
        new,
        new * primary,
        new * now["aim"][r, i, j],
        new * now["aim"][r, j, i],
        prior["see"][r, i, j],
        prior["see"][r, j, i],
        prior["ready"][r, i, j],
        prior["ready"][r, j, i],
    )
    history = stack(
        source & new,
        target & new,
        source & target & new,
        lost,
        recent,
        hist[:, 1:4],
        recent * primary,
        recent * now["aim"][r, i, j],
        recent * now["aim"][r, j, i],
    )
    subsets = dict(
        all=q >= 0,
        new=new,
        sustained=~new,
        continuous=hist.all(1),
        interrupted=lost,
        observer_only=new & source & ~target,
        subject_only=new & ~source & target,
        either=new & target & source,
        joint=new & ~source & ~target,
        fresh125=recent,
        ready=primary,
        single=solo,
        pincer=multiple,
        blocked=smoke[r, -1, i, j],
        flashed=flash[r, -1, i],
        matched=allies.any(1) & other.any(1),
    )

    # Freeze the strongest edge for all controls, including lagged.
    # Candidate secondary shooters are other live rivals with a current
    # line. Move their orientation only, holding the real angles of the
    # strongest observer fixed. When only one secondary enemy lives
    # there is no alternative identity, so also score a lag control.
    perm = np.broadcast_to(allslots, (n, 10)).copy()
    for lag in (4, 3, 2, 1):
        alt = 5 * side + (allslots + lag) % 5
        perm = np.where(other[:, alt], alt, perm)
    perm = np.where(other, perm, allslots)
    assert (np.sort(perm, axis=1) == allslots).all()
    angles = x[r, :, :3] - x[r, j, None, :3]
    angles /= norm(angles)[:, :, None].clip(min=1)
    cross = 1 - (angles * direction[:, None, :]).sum(2)
    spread = (cross * power * other).max(1)
    wide = spread >= 0.5
    allowed = other & now["geom"][r, :, j]

    def pincer(k=-1, swap=False, dry=False):
        state = now if k == -1 else prior
        mask = allowed & state["gun"][r]
        if not dry:
            mask &= ~flash[r, k] & ~smoke[r, k, :, j]
        col = perm if swap else allslots[None, :]
        effective = mask & view[r[:, None], k, col, j[:, None]]
        quality = state["aim"][r[:, None], col, j[:, None]] * effective
        mass = quality.max(1)
        close = now["close"][r, :, j]
        threat = (effective * (0.2 + quality) * close).max(1)
        width = (cross * effective).max(1)
        return stack(
            effective.sum(1),
            effective.any(1),
            mass,
            mass**3,
            threat,
            width,
            width * mass,
            (effective * speed[r]).max(1),
            (effective * shots[r, -1]).max(1),
        )

    def guard(opp, k=-1, dry=False):
        state = now if k == -1 else prior
        # Current static geometry even in lagged state.
        available = allies & now["geom"][r, :, opp]
        effective = available & state["gun"][r] & view[r, k, :, opp]
        if not dry:
            effective &= ~smoke[r, k, :, opp] & ~flash[r, k]
        quality = effective * state["aim"][r, :, opp]
        return stack(
            available.sum(1),
            effective.any(1),
            quality.max(1),
            quality.max(1) * primary,
            (quality * now["close"][r, j, :]).max(1),
            (quality * shots[r, -1]).max(1),
            (effective & ~prior["geom"][r, :, opp]).any(1),
        )

    assert np.array_equal(pincer()[:, 1] > 0, multiple)
    assert np.array_equal(guard(i)[:, 1] > 0, coverage)
    # Marginal pressure from any teammate toward any live opponent
    # is held fixed in every model. Wrong assigns the same potential
    # helpers to the next living opponent instead of the strongest.
    avail = now["ready"][r] & allies[:, :, None]
    guns = (now["aim"][r] * avail).max((1, 2))
    baseline = stack(
        baseline,
        avail.any((1, 2)),
        guns,
        allowed.any(1),
        allowed.sum(1),
        (allowed * now["close"][r, :, j]).max(1),
        (allowed * cross).max(1),
        (allowed * now["gun"][r]).sum(1),
        (allowed * speed[r]).max(1),
        (now["close"][r, :, i] * allies).max(1),
        x[r, j, 5] < 30,
    )
    ordinary = stack(baseline, opening)
    current = stack(ordinary, history)
    pressure = pincer()
    help_block = guard(i)
    full = stack(current, pressure, help_block)
    features = dict(
        geometry=baseline,
        ordinary=ordinary,
        current=current,
        pressure=stack(current, pressure),
        cover=stack(current, help_block),
        full=full,
        count=stack(current, multiple, coverage),
        stale=stack(current, pincer(-2), guard(i, -2)),
        swap=stack(current, pincer(swap=True), help_block),
        wrong=stack(current, pressure, guard(wrong)),
        dry=stack(current, pincer(dry=True), guard(i, dry=True)),
    )
    # Stronger checks preserve secondary range, motion, aim, firing
    # and readiness plus return-facing by the exposed subject.
    secondary = power & other

    def peak(value):
        return (value * secondary).max(1)

    caliber = stack(
        current,
        help_block,
        np.delete(pressure, [5, 6], axis=1),
        peak(now["close"][r, :, j]),
        peak(now["aim"][r, j, :]),
        peak(now["ready"][r, j, :]),
        peak(x[r, :, 7]) / 5000,
        peak(x[r, :, 5]) / 100,
        peak(kit[r, -1, :, 0] == 4),
        peak(prior["ready"][r, :, j]),
        peak(hurt[r, :, j]),
        peak(new[:, None] & ~prior["geom"][r, :, j]),
        peak(aim_to_primary := now["aim"][r, i, j, None]),
        peak(aim_to_primary * now["aim"][r, :, j]),
    )

    def separation(width):
        return stack(caliber, width, width * pressure[:, 2])

    previous = h[r, -2, :, :3] - h[r, -2, j, None, :3]
    previous /= norm(previous)[:, :, None].clip(min=1)
    old_cross = 1 - (previous * previous[q, i, None]).sum(2)
    features.update(
        caliber=caliber,
        separation=separation(spread),
        old_width=separation(peak(old_cross)),
        wrong_width=separation(peak(cross[q[:, None], perm])),
    )
    radial = np.linalg.norm(x[r, :, :3] - x[r, j, None, :3], axis=2)
    distant = np.where(power, radial, np.inf).min(1) > 250
    armed = now["gun"][r, j]
    clean = ~shots[r, -1, j].astype(bool) & ~hurt[r, :, j].any(1)
    spread_deg = np.rad2deg(np.arccos((1 - spread).clip(-1, 1)))
    for level in [30, 45, 90]:
        subsets[f"wide{level}"] = multiple & (spread_deg >= level)
        subsets[f"aligned{level}"] = multiple & (spread_deg < level)
    for key, mask in dict(pair=power.sum(1) == 2, distant=distant, armed=armed, clean=clean, pre=~post).items():
        subsets[f"wide_{key}"] = wide & mask
        subsets[f"aligned_{key}"] = multiple & ~wide & mask
    subsets.update(
        wide_new=wide & new,
        wide_sustained=wide & ~new,
        wide_no_prior=wide & ~(prior["ready"][r, :, j] & power).any(1),
        wide_new_second=wide & ((prior["ready"][r, :, j] & power).sum(1) < 2),
        wide_cover=wide & coverage,
        wide_none=wide & ~coverage,
        covered=primary & coverage,
        unsupported=primary & ~coverage & allies.any(1),
        single_guarded=solo & coverage,
        single_alone=solo & ~coverage & allies.any(1),
        multi_guarded=multiple & coverage,
        multi_alone=multiple & ~coverage & allies.any(1),
        aligned=multiple & ~wide,
        wide=multiple & wide,
        ready_new=primary & new,
        ready_old=primary & ~new,
        ready_observer=new & source & ~target & primary,
        ready_subject=new & ~source & target & primary,
        ready_joint=new & ~source & ~target & primary,
        ready_either=new & source & target & primary,
        primary_other=primary & allowed.any(1),
        can_rotate=primary & allowed.any(1) & (other.sum(1) >= 2),
        single_plus=solo & allowed.any(1),
        see_no_ready=now["see"][r, i, j] & ~primary,
        smoke_or_flash=smoke[r, -1, i, j] | flash[r, -1, i],
        dry_changes=(pincer(dry=True)[:, 1] > 0) != multiple,
        new_preplant=new & ~post,
        new_postplant=new & post,
    )
    assert np.array_equal(wide, multiple & wide)
    return features, subsets, r, i, j


def endpoints(d, h, r, i, j):
    y, when, _ = labels(d, h[:, -1, :, 5] > 0)
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    gun = np.where(gun > 0, gun, 999)
    q = np.arange(len(r))
    incoming = gun[q, :, j].min(1)
    outgoing = gun[q, j, :].min(1)
    with np.load(OUT / "outcomes-local.npz") as f:
        killer = f["who"][r, j]
    dead = when[r, j]
    return dict(
        hit=(incoming <= 64) & (incoming < outgoing),
        death1=dead <= 64,
        death5=dead <= 320,
        untraded=y["untraded"][r, j],
        trade=y["trade"][r, j],
        lost=d.win.to_numpy()[r] != (j < 5),
    ), dict(
        primary_death=(dead <= 64) & (killer == i),
        other_death=(dead <= 64) & (killer != i),
        very_fast=dead <= 16,
        lead_half=(dead >= 32) & (dead <= 64),
        delayed=(dead > 64) & (dead <= 320),
    )


def estimate(d, r, features, truth):
    # Foldwise penalized Bernoulli regression. Precondition by an
    # approximate information matrix shared by all output heads.
    groups = list(partners(d, r, len(load_forecasts()[0]), "both", True))
    y = np.column_stack(list(truth.values())).astype(float)

    def train(key):
        x = features[key]
        p = np.full(y.shape, np.nan)
        from scipy.optimize import minimize

        for tr, te in groups:
            mean = x[tr].mean(0)
            sd = x[tr].std(0).clip(min=0.05)
            z = np.column_stack([np.ones(len(x)), (x - mean) / sd])
            a = z[tr]
            t = y[tr]
            prior = np.log(t.mean(0) / (1 - t.mean(0)))
            penalty = np.eye(a.shape[1]) * 90
            penalty[0, 0] = 0
            pre = np.linalg.inv(np.linalg.cholesky(a.T @ a * 0.12 + penalty)).T
            phi = a @ pre
            reg = pre.T @ penalty @ pre

            def objective(weight, phi=phi, reg=reg, t=t, prior=prior):
                w = weight.reshape(phi.shape[1], -1)
                value = phi @ w + prior
                rw = reg @ w
                loss = np.logaddexp(0, value).sum() - (t * value).sum() + 0.5 * (w * rw).sum()
                grad = phi.T @ (expit(value) - t) + rw
                return loss, grad.ravel()

            result = minimize(
                objective,
                np.zeros(phi.shape[1] * t.shape[1]),
                jac=True,
                method="L-BFGS-B",
                options=dict(maxiter=70, ftol=1e-8, gtol=1e-5),
            )
            assert result.success and abs(result.jac).max() < 0.08, (result.message, abs(result.jac).max())
            p[te] = expit(z[te] @ pre @ result.x.reshape(phi.shape[1], -1) + prior)
        assert np.isfinite(p).all()
        print(key, ((p - y) ** 2).mean(0), flush=True)
        return key, dict(zip(truth, p.T))

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as workers:
        return dict(workers.map(train, features))


def report(d, r, truth, extra, pred, masks):
    records = []
    frame = d.iloc[r].reset_index(drop=True)
    for name, sel in masks.items():
        stats = {key: int(y[sel].sum()) for key, y in {**truth, **extra}.items()}
        records.append(
            dict(
                section="cohort",
                scope=name,
                n=sel.sum(),
                series=frame.series[sel].nunique(),
                maps=frame["map"][sel].nunique(),
                rounds=frame[sel].groupby(["series", "demo", "round"]).ngroups,
                **stats,
            )
        )

    def score(mask, endpoint, a, b):
        sel = masks[mask]
        y = truth[endpoint][sel]
        left = pred[a][endpoint][sel]
        right = pred[b][endpoint][sel]
        err_a = (left - y) ** 2
        err_b = (right - y) ** 2
        diff = err_a - err_b
        records.append(
            dict(
                section="brier",
                scope=mask,
                outcome=endpoint,
                n=len(diff),
                rate=y.mean(),
                reference=a,
                model=b,
                before=err_a.mean(),
                after=err_b.mean(),
                expected=right.mean(),
                gain=diff.mean(),
                **compare(frame[sel], diff, np.full(len(diff), 1 / len(diff))),
            )
        )

    for endpoint in truth:
        for a, b in [
            ("geometry", "ordinary"),
            ("ordinary", "current"),
            ("geometry", "full"),
            ("current", "full"),
            ("current", "pressure"),
            ("current", "cover"),
            ("pressure", "full"),
            ("cover", "full"),
            ("count", "full"),
            ("swap", "full"),
            ("stale", "full"),
            ("dry", "full"),
            ("wrong", "full"),
        ]:
            score("all", endpoint, a, b)
        for scope in ("all", "pincer", "wide"):
            for ref in ("caliber", "wrong_width", "old_width"):
                score(scope, endpoint, ref, "separation")
        for scope in ("new", "sustained", "ready", "matched"):
            score(scope, endpoint, "geometry", "full")
        if endpoint in ("hit", "death1", "untraded"):
            for scope in ("pincer", "primary_other", "can_rotate"):
                for ref in ["cover", "swap", "stale", "count"]:
                    score(scope, endpoint, ref, "full")
            score("dry_changes", endpoint, "dry", "full")
            score("new", endpoint, "ordinary", "current")
        if endpoint in ("death1", "trade", "untraded"):
            score("covered", endpoint, "wrong", "full")
            score("covered", endpoint, "pressure", "full")

    # Contrast observed frequencies and residual differences under
    # a reference excluding the tested block, with all labels held out.
    # No matching on later behavior or on who actually got the kill.
    contrasts = [
        ("new", "sustained", "geometry"),
        ("ready_new", "ready_old", "geometry"),
        ("ready_observer", "ready_subject", "geometry"),
        ("observer_only", "subject_only", "geometry"),
        ("pincer", "single", "cover"),
        ("pincer", "single_plus", "cover"),
        ("wide", "aligned", "count"),
        ("covered", "unsupported", "pressure"),
        ("single_guarded", "single_alone", "pressure"),
        ("multi_guarded", "multi_alone", "pressure"),
    ]
    for suffix in ("", "30", "45", "90", "_pair", "_armed", "_distant", "_clean", "_pre"):
        contrasts.append(("wide" + suffix, "aligned" + suffix, "caliber"))
    for left, right, ref in contrasts:
        a = masks[left]
        b = masks[right]
        assert not (a & b).any()
        for key, v in truth.items():
            if left.startswith("wide") and ref == "caliber" and key not in ("death1", "untraded", "lost"):
                continue
            p = pred[ref][key]
            delta = v - p
            raw = v[a].mean() - v[b].mean()
            expected = p[a].mean() - p[b].mean()
            row = dict(
                section="contrast",
                scope=left,
                against=right,
                n=a.sum(),
                controls=b.sum(),
                outcome=key,
                reference=ref,
                rate=v[a].mean(),
                control_rate=v[b].mean(),
                observed_gap=raw,
                predicted_gap=expected,
                residual_gap=raw - expected,
            )
            for cluster in ("series", "event"):
                code = pd.factorize(frame[cluster])[0]
                z = np.random.default_rng(16)
                m = int(code.max() + 1)
                draws = z.multinomial(m, np.full(m, 1 / m), size=4000)

                def effect(u, draws=draws, code=code, m=m, delta=delta):
                    mass = draws @ np.bincount(code[u], minlength=m)
                    return (draws @ np.bincount(code[u], delta[u], minlength=m)) / np.where(mass == 0, np.nan, mass)

                row[cluster + "_low"], row[cluster + "_high"] = np.nanquantile(effect(a) - effect(b), [0.025, 0.975])
            records.append(row)
    return pd.DataFrame(records)


def main():
    d, h = development()[:2]
    features, subsets, r, i, j = data(d, h)
    truth, aux = endpoints(d, h, r, i, j)
    # One illustrative event with half a second or more warning.
    sample = np.flatnonzero(subsets["wide_clean"] & aux["lead_half"])
    if len(sample):
        q = sample[0]
        print(
            "Example",
            d.iloc[r[q]][["series", "demo", "round", "seconds"]].tolist(),
            "primary and exposed slots",
            int(i[q]),
            int(j[q]),
        )
    pred = estimate(d, r, features, truth)
    np.savez(OUT / "focalcover-local.npz", r=r, i=i, j=j, wide=subsets["wide"], prob=pred["separation"]["death1"])
    df = report(d, r, truth, aux, pred, subsets)
    df.to_csv(OUT / "focalcover.csv", index=False, float_format="%.9g")
    print(
        df.query('section=="brier" and outcome=="death1" and scope=="all"')[
            ["reference", "model", "before", "after", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )
    print(
        df.query('section=="contrast" and outcome=="death1"')[
            ["scope", "against", "n", "controls", "rate", "control_rate", "residual_gap", "series_low", "series_high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
