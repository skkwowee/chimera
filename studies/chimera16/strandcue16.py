"""Strict development forecasts of first firearm damage 1–3 s ahead.

At a preplant snapshot no current opposing pair has a clear sampled
static line and at least two players live on each side. An earlier first
hit, no hit, or a round ending before any hit all map to no qualifying
contact. A first-tick tie splits unit mass. Quiet means no currently live
player discharged a firearm in 0..31 ticks, including the cutoff tick.
Select clocks from demos with player_sound support as in demosound16.

A shared hazard model predicts any qualifying contact. Each ranking is
fit on clocks with qualifying contact and scores all clocks, including
misses. Model inputs are identical except for the named cue features.
Each fit omits test teams, tournament and map. Use fixed prediction
series bootstrap intervals. The development tests are exploratory.

Top1/3 are conditional on the first hit 1–3 seconds ahead. one_pair
credits first-pair accuracy across ALL selected clocks, including those
without contact. The stricter output also requires no gunfire anywhere
in the first 63 future ticks. Alert rows retain the earliest eligible
clock per round at a shared hazard threshold. No alert is retroselected.

The shared occurrence forecast includes total step and gun counts in
every comparison. Motion and closing refer to pair ranks alone.
Earshot adds in-range flags, distance and listener orientation terms
at ages 0..63 ticks. Early takes 64..127, wrong rotates listeners,
range substitutes all opponents at each bin midpoint. Specific and
its delayed and swapped controls also include endpoint histories.
Positive gain favors the named model. The alternatives were explored
on the same development series, without multiplicity adjustment.

Step events are the latest step-tagged player_sound per 32 ticks with
radius and source position, tested against the last strictly preceding
8 Hz listener pose. They are not listener receipts. Gunfire counts are
weapon_fire proxies without an audibility radius. Rotating cue histories
among live peers tests source identity. Rotating listener exposures
retains source event times and per-source counts of in-range opponents.
"""

import numpy as np
import pandas as pd
from edgepick16 import pool, read, sides
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development
from rotateroute16 import bootstrap
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from triggercue16 import refit


def build(d, h):
    z, t = read()
    a, b = sides(z["state"])
    valid = sides(z["valid"])[0]
    allrows = z["r"]
    live = h[allrows, -1, :, 5] > 0
    multi = live.reshape(-1, 2, 5).sum(2).min(1) > 1
    sound = np.load(OUT / "demosound-local.npz")
    take = multi & ~z["state"][:, :, 13].any(1) & sound["available"][allrows]
    r = allrows[take]
    x = pool(z)
    # Remove endpoint firing, potential hearing and cue x turning from
    # edgepick base, retaining recent possible sight and damage.
    geom = np.concatenate([x["base"][:, :, [*range(13), 14, 15]], x["velocity"], x["side"]], 2)[take]
    valid = valid[take]
    live = live[take]
    peer = rotate(live)
    shots = np.load(OUT / "fireclock-local.npz")["counts"][r]
    events = sound["events"][r, -4:, :, 1]
    poses = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r]
    a, b = a[take], b[take]
    step = events[..., 0]
    q = np.arange(len(r))[:, None]
    i = np.repeat(np.arange(5), 5)
    j = np.tile(np.arange(5, 10), 5)
    near = a[:, :, 0]
    # Baseline includes each endpoint's last four observed speeds,
    # projected and lateral lines, bearing, stance, and recent activity.
    loc = h[r, -5:, :, :3]
    speed = np.linalg.norm(np.diff(loc, axis=1), axis=-1) / 125
    motion = [u[:, i] + u[:, j] for u in speed.transpose(1, 0, 2)]
    motion.extend([a[:, :, k] + b[:, :, k] for k in (18, 20, 24)])
    base = np.dstack([geom, *motion]).astype("f")

    def history(counts, swap=False):
        slots = peer if swap else np.broadcast_to(np.arange(10), live.shape)
        out = []
        for u in counts.transpose(1, 0, 2):
            g = u[q, slots]
            p = g[:, i]
            w = g[:, j]
            fired = (p > 0).astype(float) + (w > 0)
            out.append(fired)
        out.extend([(out[-1] + out[-2]) * near, (out[0] + out[1]) * near])
        return np.dstack(out).astype("f")

    gun = history(shots)
    foot = history(step)

    def unite(*arrays):
        return np.concatenate(arrays, axis=2).astype("f", copy=False)

    active = unite(base, gun, foot)

    # Directed events then sum the two directions. Control substitutes
    # another live listener's opportunity, preserving current pair geometry.
    def exposure(k, swap=False):
        results = []
        for listener, src, theta in ((i, j, a), (j, i, b)):
            msg = events[:, k][:, src]
            pre = 15 - 4 * (3 - k) - msg[:, :, 1].astype(int) // 8
            idx = peer[q, listener] if swap else listener
            seat = poses[q, pre, idx, :3]
            reach = (msg[:, :, 0] > 0) & (np.linalg.norm(msg[:, :, 3:6] - seat, axis=2) <= msg[:, :, 2])
            results.append(
                np.dstack([reach, reach * theta[:, :, 2], reach * (theta[:, :, 2] - theta[:, :, 7]), reach * near])
            )
        return sum(results).astype("f")

    now, old, other = [
        unite(exposure(k, swap), exposure(k + 1, swap)) for k, swap in [(2, False), (0, False), (2, True)]
    ]
    np.testing.assert_array_equal(
        (valid * (now[:, :, 0] + now[:, :, 4])).sum(1), (valid * (other[:, :, 0] + other[:, :, 4])).sum(1)
    )
    models = dict(
        motion=base,
        gun=unite(base, gun),
        step=unite(base, foot),
        activity=active,
        swap_step=unite(base, gun, history(step, True)),
        swap_gun=unite(base, history(shots, True), foot),
        reach=unite(active, now),
        peer=unite(active, other),
        lag=unite(active, old),
    )
    # Distinguish the hard 1100-unit range boundary from the event.
    # An invented footstep at the midpoint of each bin from every opponent
    # provides geometry alone, controlling for the range threshold.
    assert (events[..., 2][step > 0] == 1100).all()

    def invented(frame):
        delta = poses[:, frame, i, :3] - poses[:, frame, j, :3]
        reaches = np.linalg.norm(delta, axis=2) <= 1100
        return np.dstack(
            [
                reaches,
                reaches * (a[:, :, 2] + b[:, :, 2]),
                reaches * (a[:, :, 2] - a[:, :, 7] + b[:, :, 2] - b[:, :, 7]),
                reaches * near,
            ]
        ).astype("f")

    radius = unite(invented(10), invented(14))
    models["boundary"] = unite(active, radius)
    models["detail"] = unite(models["boundary"], now)

    # Alternate motion null. Does a step just indicate two players will
    # close the gap? Predict range under constant velocity, not a claim
    # that this is a feasible path through walls. The reversed test uses
    # exactly the opposite displacement from the same observed history.
    def approach(sign):
        out = []
        for lag in [4, 8]:
            rel = poses[:, 16, i, :3] - poses[:, 16, j, :3]
            old = poses[:, 16 - lag, i, :3] - poses[:, 16 - lag, j, :3]
            v = sign * (rel - old) * 8 / lag
            at = (-np.sum(rel * v, axis=2) / (v**2).sum(2).clip(min=1)).clip(0, 2)
            gap = np.linalg.norm(rel + at[..., None] * v, axis=2)
            future = np.linalg.norm(rel + 1.5 * v, axis=2)
            close = np.exp(-gap / 500)
            prox = np.exp(-future / 700)
            out.extend([close, prox, close * (a[:, :, 2] + b[:, :, 2]), prox * geom[:, :, 15], close * geom[:, :, 20]])
        return np.dstack(out).astype("f")

    models["closing"] = unite(base, approach(1))
    models["reverse"] = unite(base, approach(-1))
    # Shrink the complete sound block to reduce overfitting vs motion.
    models["quieted"] = unite(models["closing"], 0.12 * gun, 0.12 * foot, 0.12 * now)
    models["control"] = unite(models["closing"], 0.12 * gun, 0.12 * foot, 0.12 * other)
    # All five comparisons hold the closing model fixed in form and
    # refit jointly on training clocks with unchanged regularization.
    models["events"] = unite(models["closing"], gun, foot)
    models["specific"] = unite(models["events"], now)
    models["delayed"] = unite(models["events"], old)
    models["swapped"] = unite(models["events"], other)
    models["earshot"] = unite(models["closing"], now)
    models["early"] = unite(models["closing"], old)
    models["wrong"] = unite(models["closing"], other)
    models["range"] = unite(models["closing"], radius)
    block = response(r, valid, peer, events, poses, j, i)
    models["pose"] = unite(models["reach"], block["pose"])
    for key in ("after", "before", "other"):
        models[key] = unite(models["pose"], block[key])
    # One common hazard; cue assignment cannot alter the total predicted
    # probability of contact. Generic movement and team event totals only.
    hazards = np.c_[
        d.seconds.to_numpy()[r] / 100,
        live.sum(1),
        valid.sum(1) / 25,
        ((base * valid[..., None]).sum(1) / valid.sum(1)[:, None]),
        (base * valid[..., None]).max(1),
        shots.sum(2),
        step.sum(2),
    ]
    quiet = ~(shots[:, -1] * live).any(1)
    timely = (t["first"][take] >= 64) & (t["first"][take] <= 192)
    y = sum(sides(t["y"]))[take] * timely[:, None]
    assert np.isfinite(base[valid]).all()
    mask = dict(
        blocked=r >= 0, quiet=quiet, quiet_step=quiet & ((now[:, :, 0] + now[:, :, 4]) * valid).any(1), shots=~quiet
    )
    return r, valid, y, models, hazards, mask


def response(r, valid, peer, events, poses, j, i):
    # Latest step per half second or latest discharge within one second.
    # Compare listener change through cutoff (at most four 8 Hz samples)
    # with the equal-length interval before that exact cue. Hold the
    # bearing fixed, aligned to the source at the last pre-event pose.
    gun_age = np.load(OUT / "fireclock-local.npz")["age"][r]
    indices = np.where(valid)
    rows, e = indices
    blocks = {k: [] for k in ["pose", "after", "before", "other"]}

    def degree(view, unit):
        yaw, pitch = np.deg2rad(view[:, 3:5]).T
        gaze = np.column_stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
        return np.exp(20 * ((gaze * unit).sum(1).clip(-1, 1) - 1))

    for mode in ("step", "gun"):
        buf = {k: np.zeros((*valid.shape, 4), dtype="f") for k in blocks}
        for listener, source in [(i[e], j[e]), (j[e], i[e])]:
            if mode == "step":
                msg = events[rows, 3, source]
                prev = msg[:, 0] == 0
                msg[prev] = events[rows[prev], 2, source[prev]]
                delay = 32 * prev + msg[:, 1].astype(int)
                k = 15 - delay // 8
                ok = (msg[:, 0] > 0) & (np.linalg.norm(poses[rows, k, listener, :3] - msg[:, 3:6], axis=1) <= msg[:, 2])
            else:
                delay = gun_age[rows, source]
                ok = (delay >= 0) & (delay < 64)
            u = rows[ok]
            p = listener[ok]
            q = source[ok]
            k = 15 - delay[ok] // 8
            a = poses[u, k, p]
            b = poses[u, k, q]
            v = b[:, :3] - a[:, :3]
            unit = v / np.linalg.norm(v, axis=1)[:, None].clip(min=1)
            aim = degree(a, unit)
            back = degree(b, -unit)
            idx = (u, e[ok])
            buf["pose"][idx] += np.c_[np.ones(len(u)), aim, back, aim * back]
            dt = np.minimum(4, 16 - k)
            for name, who, start in [("after", p, k), ("before", p, k - dt), ("other", peer[u, p], k)]:
                lo = poses[u, start, who]
                hi = poses[u, start + dt, who]
                delta = degree(hi, unit) - degree(lo, unit)
                close = ((hi[:, :3] - lo[:, :3]) * unit).sum(1) / 125
                buf[name][idx] += np.c_[delta, close, abs(close), delta * back]
        for name in blocks:
            blocks[name].append(buf[name])
    return {k: np.concatenate(v, axis=2) for k, v in blocks.items()}


def forecasts(d, r, valid, y, models, hazards):
    from concurrent.futures import ThreadPoolExecutor

    folds = list(partners(d, r, 0, "both", True))
    np.testing.assert_array_equal(sum(b.astype(int) for _, b in folds), np.ones(len(r)))
    hit = y.sum(1) > 0
    prob = np.zeros(len(r))
    for a, b in folds:
        m = LogisticRegression(C=0.1, solver="newton-cholesky").fit(hazards[a], hit[a])
        prob[b] = m.predict_proba(hazards[b])[:, 1]

    def predict(name):
        x = models[name]
        p = np.zeros_like(y)
        cache = {}
        for a, b in folds:
            train = a & hit
            key = np.packbits(train).tobytes()
            if key not in cache:
                cache[key] = refit(x[train], valid[train], y[train])
            p[b] = softmax(np.where(valid[b], x[b] @ cache[key], -np.inf), 1)
        np.testing.assert_allclose(p.sum(1), 1)
        print(name, ((p[hit] - y[hit]) ** 2).sum(1).mean(), flush=True)
        return p

    with ThreadPoolExecutor(max_workers=2) as workers:
        estimates = dict(zip(models, workers.map(predict, models)))
    return prob, estimates


def score(d, r, y, prob, estimates, masks):
    rows = []
    yes = y.sum(1) > 0
    tests = [
        ("activity", "motion"),
        ("activity", "step"),
        ("activity", "gun"),
        ("activity", "swap_step"),
        ("activity", "swap_gun"),
        ("reach", "activity"),
        ("reach", "motion"),
        ("boundary", "activity"),
        ("detail", "boundary"),
        ("closing", "motion"),
        ("closing", "reverse"),
        ("quieted", "closing"),
        ("quieted", "control"),
        ("specific", "events"),
        ("specific", "closing"),
        ("specific", "delayed"),
        ("specific", "swapped"),
        ("earshot", "closing"),
        ("earshot", "early"),
        ("earshot", "wrong"),
        ("earshot", "range"),
        ("reach", "lag"),
        ("reach", "peer"),
        ("pose", "reach"),
        ("after", "pose"),
        ("after", "before"),
        ("after", "other"),
        ("after", "motion"),
    ]
    # Fixed shared gate, first qualifying quiet/blocked call per round.
    # No future timing restriction in the gate. top1 and top3 here as
    # throughout measure conditional precision among qualifying hits.
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    for threshold in (0.25, 0.40):
        candidates = np.flatnonzero(masks["quiet"] & (prob >= threshold))
        chronological = candidates[np.argsort(d.seconds.to_numpy()[r[candidates]], kind="stable")]
        keep = chronological[np.unique(rounds[chronological], return_index=True)[1]]
        masks[f"alert{int(100 * threshold)}"] = np.isin(np.arange(len(r)), keep)
    conditional = {k: ((p - y) ** 2).sum(1) for k, p in estimates.items()}
    prospective = {k: ((p * prob[:, None] - y) ** 2).sum(1) + (prob - yes) ** 2 for k, p in estimates.items()}
    fire = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r]
    speaking = np.where(fire > 0, fire, 193).min(1) >= 64
    for name, take in masks.items():
        hit = take & yes
        top = {}
        precision = {}
        for k, p in estimates.items():
            truth = np.take_along_axis(y[hit], (-p[hit]).argsort(1), axis=1)
            top[k] = [truth[:, 0].mean(), truth[:, :3].sum(1).mean()]
            precision[k] = [truth[:, 0].sum() / take.sum(), truth[:, 0] @ speaking[hit] / take.sum()]
        for task, sel, loss in [("rank", hit, conditional), ("joint", take, prospective)]:
            compare = bootstrap(d, r[sel])
            for model, ref in tests:
                p, q = loss[model][sel], loss[ref][sel]
                rows.append(
                    dict(
                        scope=name,
                        target=task,
                        model=model,
                        ref=ref,
                        n=len(p),
                        hits=hit.sum(),
                        calls=take.sum(),
                        one_pair=precision[model][0],
                        one_pair_ref=precision[ref][0],
                        one_pair_no_early_fire=precision[model][1],
                        brier=p.mean(),
                        baseline=q.mean(),
                        top1=top[model][0],
                        ref1=top[ref][0],
                        top3=top[model][1],
                        ref3=top[ref][1],
                        **compare(q - p),
                    )
                )
    return pd.DataFrame(rows)


def main():
    d, h = development()[:2]
    r, valid, y, models, hazards, masks = build(d, h)
    prob, estimates = forecasts(d, r, valid, y, models, hazards)
    table = score(d, r, y, prob, estimates, masks)
    np.savez(OUT / "strandcue-local.npz", r=r, prob=prob, y=y, **estimates, **masks)
    table.to_csv(OUT / "strandcue.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
