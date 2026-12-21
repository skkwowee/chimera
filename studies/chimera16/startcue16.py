"""Where do slow players go relative to a recent opposing cue?

Spectator study on both development pools. Forecast 1- and 5-second horizontal
travel in the listener's cutoff yaw frame. Divide by max(scale, distance)
with scales of 120u and 300u respectively
so long moves indicate direction, short moves count less, and death or
absent endpoints contribute zero. This is a surviving-movement endpoint,
not a measure of attention. Also forecast +1s change in unit facing
direction. Toward/away cutoffs are 60/150u signed projected displacement
at +1/+5s and a 0.15 change in cosine alignment for turning. The +1s
endpoint is read from the next 5s anchor's history: absent +5s rows
always score zero, even if still living at +1s. A bearing uses the nearest still-live source
at its last qualifying location, with cyclic reassignment to an opponent
alive at cutoff. Step coordinates use the reported event, gunfire the
end of its half-second bin, sight the respective half-second pose.
Visibility, step radius, and the 1500u gunfire neighborhood
are proxies; the demo does not tell us who heard or noticed anything.

Exclude test teams, tournament and map together. Series bootstrap intervals
condition on fixed held predictions. Cue subsets overlap and are exploratory.
Vector gains equal baseline minus model error. Projection gains equal
observed minus predicted alignment, with a positive residual indicating
a stronger turn or move toward the source than expected. Fire_off and
its sensitivity rows restrict to 60-120 degrees relative to cutoff yaw.
Fire_clean allows one qualifying gun source with no concurrent qualifying
step or sight, no own firing or health loss in the most recent second.
"""

import numpy as np
import pandas as pd
from commitwave16 import data, player
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from rotateroute16 import bootstrap
from stagekit16 import kit, still

KINDS = ("step", "fire", "sight")


def length(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / length(x)[..., None].clip(min=1)


def heading(x):
    a = np.deg2rad(x)
    return np.stack((np.cos(a), np.sin(a)), axis=-1)


def design(h, g, t, side, now):
    i, j, room, forms = player(g, side)
    use = room & still(g)[i, j]
    i, j = i[use], j[use]
    r = t["r"][i]
    q = np.arange(len(i))
    k = 5 * (1 - side) + np.arange(5)[None, :]
    live = g["live"][i[:, None], k]
    # Every bearing uses the same cutoff origin and basis.
    x = h[r, -1, j]
    u = heading(x[:, 3])
    basis = np.stack((u, np.c_[-u[:, 1], u[:, 0]]), axis=-1)

    def rotate(v):
        return np.einsum("n...i,nij->n...j", v, basis)

    move = h[t["after"][i].clip(min=0), -1, j, :2] - x[:, :2]
    survived = t["survives"][i, j]
    delta = rotate(move) * survived[:, None]
    target = delta / length(delta)[:, None].clip(min=300)
    short = h[t["after"][i].clip(min=0), -9, j]
    available = (t["after"][i] >= 0) & (short[:, 5] > 0)
    small = rotate(short[:, :2] - x[:, :2]) * available[:, None]
    turn = rotate(heading(short[:, 3]) - u) * available[:, None]
    target = np.c_[target, small / length(small)[:, None].clip(min=120), turn]
    outcomes = ((survived, delta, 150), (available, small, 60), (available, turn, 0.15))
    prev = h[r, -5:, j]
    speed = rotate(np.diff(prev[:, :, :2], axis=1)) / 125
    face = rotate(heading(prev[:, :-1, 3]))
    motion = np.c_[forms["full"][use], now[i, j], speed.reshape(len(i), -1), face.reshape(len(i), -1)]
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r, -5:, j]
    np.testing.assert_allclose(pose[:, -1, :3], x[:, :3], atol=0.01)
    drift = rotate(np.diff(pose[:, :, :2], axis=1)) / 31.25
    yaw = rotate(heading(pose[:, :-1, 3]))
    motion = np.c_[motion, drift.reshape(len(i), -1), yaw.reshape(len(i), -1)]
    # Include the geometry even of enemies with no qualifying activity.
    # Add the nearest moving and stationary enemy, and the whole cloud.
    state = []
    for allies in (False, True):
        slots = 5 * (side if allies else 1 - side) + np.arange(5)[None, :]
        active = g["live"][i[:, None], slots] & (slots != j[:, None])
        other = h[r[:, None], -1, slots]
        rel = other[:, :, :3] - x[:, None, :3]
        dist = length(rel)
        ray = unit(rotate(rel[:, :, :2]))
        vel = rotate(other[:, :, :2] - h[r[:, None], -3, slots, :2]) / 250
        look = rotate(heading(other[..., 3]))
        weight = np.exp(-dist / 900)
        attrs = np.concatenate(
            [ray, ray * weight[..., None], vel, look, weight[..., None], (ray * look).sum(2, keepdims=True)], 2
        )
        for allowed in (active, active & (length(vel) > 0.4), active & (length(vel) <= 0.4)):
            nearest = np.where(allowed, dist, np.inf).argmin(1)
            state.append(attrs[q, nearest] * allowed.any(1)[:, None])
        state.append((attrs * active[..., None]).sum(1) / active.sum(1, keepdims=True).clip(min=1))

    step = np.load(OUT / "demosound-local.npz")["events"]
    shots = np.load(OUT / "fireclock-local.npz")["counts"]
    sight = np.load(OUT / "pastview-local.npz")["possible"]
    # Last qualifying sampled location per opponent, in each second.
    seen = np.zeros((len(i), 2, 3, 5), bool)
    pos = np.zeros((*seen.shape, 3), np.float32)
    wrong = np.zeros_like(pos)
    alt = np.tile(np.arange(5), (len(i), 1))
    for offset in range(4, 0, -1):
        cand = (np.arange(5) + offset) % 5
        alt = np.where(live[:, cand], cand, alt)
    assert ((alt != np.arange(5)) | (live.sum(1, keepdims=True) <= 1)).all()
    for b in range(4):
        start = h[r, b - 5, j, :3][:, None]
        end = h[r, b - 4, j, :3][:, None]
        p = h[r[:, None], b - 4, k, :3]
        e = step[r[:, None], b - 4, k, 1]
        f = e[..., 1, None] / 32
        listener = start * f + end * (1 - f)
        checks = (
            (e[..., 0] > 0) & (length(listener - e[..., 3:]) <= e[..., 2]),
            (shots[r[:, None], b, k] > 0) & (length(end - p) <= 1500),
            sight[r[:, None], b - 4, j[:, None], k],
        )
        for c, flag in enumerate(checks):
            mask = live & flag.astype(bool)
            source = e[..., 3:] if c == 0 else p
            seen[:, b // 2, c] |= mask
            pos[:, b // 2, c][mask] = source[mask]
            alternative = p[q[:, None], alt]
            if c == 0:
                alternative = (1 - f) * alternative + f * h[r[:, None], b - 5, k[0][alt], :3]
            wrong[:, b // 2, c][mask] = alternative[mask]
    # Cue counts and range are given to all geometry models; only bearing varies.
    rel = pos - x[:, None, None, None, :3]
    radius = np.where(seen, length(rel), np.inf)
    ids = radius.argmin(3)
    rr, tt, cc = np.indices(ids.shape)

    def bearings(loc):
        v = loc[rr, tt, cc, ids, :2] - x[:, None, None, :2]
        return unit(rotate(v)) * seen.any(3)[..., None]

    true = bearings(pos)
    extra = side_turns(h, r, j, k, live, x, seen, true, pos, ids, rotate, shots)
    fake = bearings(wrong)
    near = np.exp(-radius.min(3) / 1000)
    geom = np.c_[motion, *state, seen.sum(3).reshape(len(i), -1), near.reshape(len(i), -1)]

    def block(ray, b, c):
        v = ray[:, b, c]
        return np.c_[v, v * near[:, b, c, None], v * abs(v[:, :1])]

    specs = dict(motion=motion, geometry=geom)
    for label, ray, b in (("recent", true, 1), ("wrong", fake, 1), ("prior", true, 0)):
        blocks = [block(ray, b, c) for c in range(3)]
        specs[label] = np.c_[geom, *blocks]
    specs["both"] = np.c_[specs["prior"], specs["recent"][:, geom.shape[1] :]]
    return (
        i,
        target,
        specs,
        outcomes,
        extra,
        dict(r=r, true=true, fake=fake, seen=seen.any(3), multi=live.sum(1) >= 2),
    )


def side_turns(h, r, j, k, live, x, seen, true, pos, ids, rotate, shots):
    """Off-axis T gunfire signal was noticed after the broad screen.
    Stress-test on both sides. Use a living, cue-free rival within
    a factor of two in range and 0.3 in initial yaw cosine as control.
    Require a bearing separation >=30 degrees for that comparison.
    """
    q = np.arange(len(r))
    src = ids[:, 1, 1]
    foe = k[0][src]
    ray = true[:, 1, 1]
    off = seen[:, 1, 1].any(1) & (abs(ray[:, 0]) <= 0.5)
    near = length(pos[q, 1, 1, src] - x[:, :3])
    old = rotate(heading(h[r, -2, j, 3]))
    prior = ((np.array([1, 0]) - old) * ray).sum(1)
    age = np.load(OUT / "fireclock-local.npz")["age"][r, foe]
    assert ((age[off] >= 0) & (age[off] < 64)).all()
    clean = off & (seen[:, 1].sum((1, 2)) == 1) & (shots[r, -2:, j].sum(1) == 0) & (h[r, -3, j, 5] == x[:, 5])
    # Require the same still-live shooter not to have fired in the prior second.
    new = off & (shots[r, :2, foe].sum(1) == 0)
    alt = h[r[:, None], -1, k, :3] - x[:, None, :3]
    bearing = unit(rotate(alt[..., :2]))
    cost = np.abs(bearing[:, :, 0] - ray[:, None, 0])
    gap = abs(np.log(length(alt).clip(min=1) / near[:, None].clip(min=1)))
    silent = live & ~seen[:, 1].any(1) & (shots[r[:, None], -2:, k].sum(2) == 0)
    good = silent & (gap <= np.log(2)) & (cost <= 0.3) & ((bearing * ray[:, None]).sum(2) <= np.cos(np.pi / 6))
    mate = np.where(good, cost + gap, np.inf).argmin(1)
    matched = off & good.any(1)
    # Independent of cue: closest living opponent in the sector, current range <=1500u.
    candidates = live & (abs(bearing[:, :, 0]) <= 0.5) & (length(alt) <= 1500)
    anchor = np.where(candidates, length(alt), np.inf).argmin(1)
    idfoe = k[0][anchor]
    fresh = shots[r, -2:, idfoe].sum(1) > 0
    stale = shots[r, :2, idfoe].sum(1) > 0
    sector = bearing[q, anchor]
    align = sector[:, 0]
    match = np.c_[
        align,
        align - (sector * old).sum(1),
        align - (sector * rotate(heading(h[r, -3, j, 3]))).sum(1),
        np.log(length(alt[q, anchor]).clip(min=1)),
    ]
    return dict(
        match=match,
        ray=ray,
        prior=prior,
        quiet=bearing[q, mate],
        sector=bearing[q, anchor],
        groups=dict(
            off=off,
            clean=clean,
            new=new,
            clean_new=clean & new,
            last_half=off & (age < 32),
            earlier_half=off & (age >= 32),
            last_quarter=off & (age < 16),
            no_prior_turn=off & (abs(prior) < 0.1),
            matched=matched,
            sector_new=candidates.any(1) & fresh & ~stale,
            sector_stale=candidates.any(1) & ~fresh & stale,
            sector_repeat=candidates.any(1) & fresh & stale,
            sector_none=candidates.any(1) & ~fresh & ~stale,
        ),
    )


def matched_rounds(d, r, label, extra, y, base):
    """Match each newly firing sector case to the closest other round
    with a nonfiring enemy in the same sector, demo and side. Calipers
    constrain yaw alignment now, changes over .5 and 1s, range and clock.
    Allow reuse within demo; resample series. Not an intervention."""
    output = []
    a = extra["groups"]["sector_new"]
    b = extra["groups"]["sector_none"]
    ray = extra["sector"]
    rows = d.iloc[r]
    ids = rows.groupby(["series", "demo"]).ngroup().to_numpy()
    rnd = rows["round"].to_numpy()
    x = np.c_[extra["match"], rows.seconds]
    thresholds = np.array([0.25, 0.15, 0.25, np.log(2), 45])
    ia = []
    ib = []
    for j in np.flatnonzero(a):
        options = np.flatnonzero(b & (ids == ids[j]) & (rnd != rnd[j]))
        diff = abs(x[j] - x[options]) / thresholds
        good = (diff <= 1).all(1)
        if good.any():
            ia.append(j)
            ib.append(options[good][length(diff[good]).argmin()])
    ia = np.asarray(ia, dtype=int)
    ib = np.asarray(ib, dtype=int)
    if len(ia) < 20:
        return output
    stats = bootstrap(d, r[ia])
    for metric, target in (("turn", (y * ray).sum(1)), ("residual", ((y - base) * ray).sum(1)), ("pretrend", x[:, 1])):
        output.append(
            dict(
                endpoint="turn1",
                side=label,
                group="fire_sector_matches",
                n=len(ia),
                metric=metric,
                model="sector_new",
                baseline="sector_none",
                score=target[ia].mean(),
                base=target[ib].mean(),
                **stats(target[ia] - target[ib]),
            )
        )
    return output


def sensitivity(d, n, r, label, extra, y, p, valid):
    rows = []
    y = y[:, 4:]
    base = p["geometry"][:, 4:]
    rows.extend(matched_rounds(d, r, label, extra, y, base))
    for name, mask in extra["groups"].items():
        sector = name.startswith("sector")
        ray = extra["sector" if sector else "ray"]
        for pool, m in (("both", mask), ("core", mask & (r < n)), ("extra", mask & (r >= n))):
            if m.sum() < 20 or (pool != "both" and name not in {"off", "clean", "sector_new"}):
                continue
            stats = bootstrap(d, r[m])
            info = dict(
                endpoint="turn1", side=label, group="fire_" + name + "_" + pool, n=m.sum(), survival=valid[m].mean()
            )
            a = (y[m] * ray[m]).sum(1)
            b = (base[m] * ray[m]).sum(1)
            rows.append(
                dict(
                    **info,
                    metric="projection",
                    model="sector" if sector else "recent",
                    baseline="geometry",
                    toward=(a >= 0.15).mean(),
                    away=(a <= -0.15).mean(),
                    score=a.mean(),
                    base=b.mean(),
                    pretrend=np.nan if sector else extra["prior"][m].mean(),
                    **stats(a - b),
                )
            )
            if name == "matched":
                control = ((y[m] - base[m]) * extra["quiet"][m]).sum(1)
                rows.append(
                    dict(
                        **info,
                        metric="paired_residual",
                        model="recent",
                        baseline="silent",
                        score=(a - b).mean(),
                        base=control.mean(),
                        **stats(a - b - control),
                    )
                )
            if name == "off":
                err = {z: ((y[m] - v[m, 4:]) ** 2).sum(1) for z, v in p.items()}
                for a, b in [
                    ("recent", "geometry"),
                    ("recent", "wrong"),
                    ("recent", "prior"),
                    ("lateral", "geometry"),
                    ("lateral", "lateral_wrong"),
                    ("lateral", "lateral_prior"),
                ]:
                    rows.append(
                        dict(
                            **info,
                            metric="vector_mse",
                            model=a,
                            baseline=b,
                            score=err[a].mean(),
                            base=err[b].mean(),
                            **stats(err[b] - err[a]),
                        )
                    )
    return rows


def forecast(d, n, t, i, y, specs):
    # Folds are constant within demo. Cache sums of outer products,
    # recombining training demos only in each ridge fit.
    X = np.c_[np.ones(len(i)), specs["both"], specs["wrong"][:, -18:]].astype(float)
    assert np.isfinite(X).all()
    b = 1 + specs["geometry"].shape[1]
    common = np.arange(b)
    ix = dict(
        motion=common[: 1 + specs["motion"].shape[1]],
        geometry=common,
        prior=np.arange(b + 18),
        both=np.arange(b + 36),
        recent=np.r_[common, b + 18 : b + 36],
        wrong=np.r_[common, b + 36 : b + 54],
    )
    for c, name in enumerate(KINDS):
        ix["omit_" + name] = np.delete(ix["recent"], np.s_[b + 6 * c : b + 6 * c + 6])
    # Single directional feature: sine of the gunfire bearing in each block.
    for name, offset in (("lateral", 18), ("lateral_wrong", 36), ("lateral_prior", 0)):
        ix[name] = np.r_[common, b + offset + 7]
    meta = d.iloc[t["r"]]
    demo = meta.groupby(["series", "demo"]).ngroup().to_numpy()
    uniq = np.unique(demo)
    cross = np.c_[X, y]

    def gram(m):
        a = cross[m]
        return a.T @ a

    sums = np.stack([gram(demo[i] == z) for z in uniq])
    pred = {k: np.zeros_like(y, dtype=float) for k in ix}
    count = np.zeros(len(i), int)
    for a, test in partners(d, t["r"], n, "both", True):
        train = np.isin(uniq, demo[a])
        np.testing.assert_array_equal(a, train[demo])
        hold = test[i]
        count[hold] += 1
        if not hold.any():
            continue
        mat = sums[train].sum(0)
        mat[np.arange(1, X.shape[1]), np.arange(1, X.shape[1])] += 25
        for key, ids in ix.items():
            beta = np.linalg.solve(mat[np.ix_(ids, ids)], mat[ids, -y.shape[1] :])
            pred[key][hold] = X[hold][:, ids] @ beta
    assert (count == 1).all()
    return pred


def summarize(d, side, y, p, survived, delta, threshold, r, true, fake, seen, multi):
    rows = []
    loss = {k: ((v - y) ** 2).sum(1) for k, v in p.items()}
    common = dict(all=np.ones(len(r), bool), exposed=seen[:, 1].any(1), multiple_opponents=seen[:, 1].any(1) & multi)
    for c, name in enumerate(KINDS):
        common[name] = seen[:, 1, c]
    for group, m in common.items():
        if m.sum() < 20:
            continue
        stats = bootstrap(d, r[m])
        info = dict(side=side, group=group, n=m.sum(), survival=survived[m].mean())
        for k, l in (
            ("geometry", "motion"),
            ("recent", "geometry"),
            ("recent", "wrong"),
            ("recent", "prior"),
            ("both", "prior"),
        ):
            rows.append(
                dict(
                    **info,
                    metric="vector_mse",
                    model=k,
                    baseline=l,
                    score=loss[k][m].mean(),
                    base=loss[l][m].mean(),
                    **stats(loss[l][m] - loss[k][m]),
                )
            )
    for c, name in enumerate(KINDS):
        for when, b in (("recent", 1), ("prior", 0)):
            ray = true[:, b, c]
            wrong = fake[:, b, c]
            exposed = seen[:, b, c]
            for label, m in dict(
                all=exposed,
                alone=exposed & (seen[:, b].sum(1) == 1),
                multiple_opponents=exposed & multi,
                front=exposed & (ray[:, 0] > 0.5),
                behind=exposed & (ray[:, 0] < -0.5),
                off_axis=exposed & (abs(ray[:, 0]) <= 0.5),
            ).items():
                if m.sum() < 20:
                    continue
                stats = bootstrap(d, r[m])
                along = (ray[m] * delta[m]).sum(1)

                def dot(v, m=m, ray=ray):
                    return (v[m] * ray[m]).sum(1)

                raw = dot(y)
                base = dot(p["geometry"])
                miss = (wrong[m] * y[m]).sum(1)
                info = dict(side=side, group=name + "_" + label, n=m.sum(), survival=survived[m].mean())
                rows.append(
                    dict(
                        **info,
                        metric="projection",
                        model=when,
                        baseline="geometry",
                        toward=(along >= threshold).mean(),
                        away=(along <= -threshold).mean(),
                        yaw=ray[m, 0].mean(),
                        score=raw.mean(),
                        base=base.mean(),
                        wrong=miss.mean(),
                        wrong_resid=((y[m] - p["geometry"][m]) * wrong[m]).sum(1).mean(),
                        **stats(raw - base),
                    )
                )
                if b == 1 and label in ("all", "alone"):
                    l = "omit_" + name
                    rows.append(
                        dict(
                            **info,
                            metric="vector_mse",
                            model="recent",
                            baseline=l,
                            score=loss["recent"][m].mean(),
                            base=loss[l][m].mean(),
                            **stats(loss[l][m] - loss["recent"][m]),
                        )
                    )
    return rows


def main():
    d, h, _, _ = development()
    g, t = data()
    n = len(load_forecasts()[0])
    now, _ = kit(g)
    rows = []
    for side, label in enumerate(["T", "CT"]):
        i, y, specs, outcomes, extra, view = design(h, g, t, side, now)
        pred = forecast(d, n, t, i, y, specs)
        for m, endpoint in enumerate(["move5", "move1", "turn1"]):
            subset = slice(2 * m, 2 * m + 2)
            preds = {k: v[:, subset] for k, v in pred.items()}
            records = summarize(d, label, y[:, subset], preds, *outcomes[m], **view)
            rows.extend(dict(endpoint=endpoint, **w) for w in records)
        rows.extend(sensitivity(d, n, view["r"], label, extra, y, pred, outcomes[-1][0]))
        print(label, len(i), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "startcue.csv", index=False, float_format="%.9g")
    print(df[df.group.eq("exposed") & df.model.eq("recent")].to_string(index=False))


if __name__ == "__main__":
    main()
