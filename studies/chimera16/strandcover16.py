"""Does a particular opponent have another target or another gun covering them?

At every five-second pause in development, score all living players.
A death within 320 ticks of any cause counts. A trade additionally needs
a live enemy killer, then a distinct live teammate killing that enemy
within 128 ticks of the death. Use full round logs through +448 to avoid
a penalty for deaths late in the window. Both killers must survive their
kill tick. Untraded here includes deaths without an eligible opponent.
No extension past round end. Future labels never select predictors.

Baseline includes individual history, pressure, team state and marginal
teammate threat peaks. For each possible enemy, compute the strongest
other teammate's potential return line and the enemy's best alternative
target. Test matching these to the enemy threatening the focal player.
Shift cycles those pairings among living opponents while preserving their
maxima. Back uses negative rather than positive velocity projections.
Dry ignores smoke only in teammate features. Geometry and flash indicate
replay opportunity rather than actual perception or tactical intent.

Guard and compete include the respective pair blocks. Full includes
both. Strong adds nonlinear individual pressure and proximity terms to
marginal. Strong_full adds both pair blocks to strong. Late counts
untraded deaths in ticks 64..320, retaining earlier deaths as negatives.
The factorized forecasts multiply death risk by conditional trade (or
no trade) risk fitted on training deaths only. Frozen holds the strong
death estimate fixed to isolate the conditional term. First alerts name
the maximum-risk player at the first threshold crossing per round.
Lead is to the initial death, including in trade alerts. Unseen uses
no rival with a possible incoming line, no_wall rules out static lines
both ways, quiet excludes recent firing by or gun/other injury to the
player. All subset labels involving outcomes are retrospective.
Separate clipped ridge probability estimates share the training design.
Normal equations accumulate by series-map. Each fold excludes both teams,
event and map. Every live player-pause has equal scoring weight. Series
and event intervals resample fixed predictions. Repeated players and
rounds within series can be dependent. Positive gain means lower Brier.
"""

from itertools import pairwise

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from exactbridge16 import partners
from firstrike16 import I, J
from gapfresh16 import rotate
from history16 import DEST, OUT, development, load_forecasts


def labels(d, live):
    log = np.load(OUT / "popfire-local.npz")["events"]
    log = log[(log[:, 5] == 1) & (log[:, 3] >= 0)]
    lag = np.full(live.shape, 999, int)
    killer = np.full(live.shape, -1, int)
    for (s, name), ix in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{s}_{name}.npz")["rounds"]
        for k, sub in d.iloc[ix].groupby("round").indices.items():
            z = ix[sub]
            start, end = bounds[k - 1]
            when = start + d.seconds.to_numpy()[z] * 64
            a, b = np.searchsorted(log[:, 0], [z.min(), z.min() + 1])
            _, tick, src, dst, *_ = log[a:b].T
            dt = tick - when[:, None]
            i, j = np.where((dt > 0) & (dt <= 448))
            assert (tick[j] <= end).all()
            lag[z[i], dst[j]] = dt[i, j]
            killer[z[i], dst[j]] = src[j]
    with np.load(OUT / "outcomes-local.npz") as f:
        np.testing.assert_array_equal(np.where(lag <= 320, lag, 0), f["when"])
    q = np.arange(len(d))[:, None]
    slot = np.arange(10)
    dead = lag <= 320
    assert not (dead & ~live).any()
    back = lag[q, killer]
    partner = killer[q, killer]
    hostile = (killer >= 0) & (killer // 5 != slot // 5) & live[q, killer] & (back > lag)
    ack = (partner >= 0) & (partner // 5 == slot // 5) & (partner != slot) & live[q, partner] & (lag[q, partner] > back)
    trade = dead & hostile & ack & (back <= lag + 128)
    print("dead/trade/trade after next pause", dead.sum(), trade.sum(), (trade & (back > 320)).sum())
    return dict(death=dead, trade=trade, untraded=dead & ~trade, late=dead & ~trade & (lag >= 64)), lag, back


def features(d, h):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    side = np.arange(10) // 5
    ally = live[:, :, None] & live[:, None] & (side[:, None] == side) & ~np.eye(10, dtype=bool)
    foe = live[:, :, None] & live[:, None] & (side[:, None] != side)
    sec = d.seconds.to_numpy()[:, None]
    kit = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1]
    with np.load(OUT / "pastview-local.npz") as z:
        smoke = z["smoke"][:, -1].astype(bool)
        blind = z["flash"][:, -1] > 0
        seen = z["possible"][:, -1] & foe
        recently = z["possible"][:, -4:-1].any(1) & foe
    wall = np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1].any(3) & foe
    clear = wall & ~smoke
    shots = np.load(OUT / "fireclock-local.npz")["counts"]
    hits = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].any(1) & foe
    obs = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -1]
    carrier = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :, 0] > 0
    ready = (kit[:, :, 0] >= 4) & (kit[:, :, 1] > 0) & (kit[:, :, 2] == 0) & ~blind
    hp = x[:, :, 5] / 100
    gear = x[:, :, 7] / 4500
    motion = x[:, :, :3] - h[:, -2, :, :3]
    speed = np.linalg.norm(motion, axis=2)
    delta = x[:, None, :, :3] - x[:, :, None, :3]
    dist = np.linalg.norm(delta, axis=3)
    close = np.exp(-dist / 900)
    approach = (delta * motion[:, :, None]).sum(3) / dist.clip(min=1) / 125
    approach += approach.transpose(0, 2, 1).copy()
    angle = degrees(x)
    aim = np.exp(-angle / 20) * foe
    fine = np.exp(-angle / 4) * foe
    post = x[:, :, 13].any(1)[:, None]
    prev = np.exp(-degrees(h[:, -2]) / 20) * foe
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")

    def lift(a):
        out = np.zeros_like(aim, dtype="f")
        out[:, I, J] = a
        return out * foe

    projected = lift(grid[:, :, 0, :, :, :].mean((2, 3, 4)))
    reverse = lift(grid[:, :, 1].mean((2, 3, 4)))
    direct = lift(grid[:, :, 0, :, 1, 1].any(2))
    lateral = lift(grid[:, :, 0].any((2, 3, 4)))

    def count(v):
        return (v * live).reshape(len(d), 2, 5).sum(2)

    size = count(live)
    own = size[:, side]
    rivals = size[:, 1 - side]

    def peak(a):
        return a.max(2)

    def both(a):
        return [a.max(1), a.max(2)]

    def block(*v):
        return np.stack(np.broadcast_arrays(*v), axis=2).astype("f")

    pair = close * foe
    risk = aim.transpose(0, 2, 1)
    friend = close * ally
    group = block(
        own,
        rivals,
        side,
        own == 1,
        rivals == 1,
        count(hp)[:, side],
        count(hp)[:, 1 - side],
        count(gear)[:, side],
        count(gear)[:, 1 - side],
        hp,
        hp < 0.3,
        gear,
        x[:, :, 6] / 100,
        post,
        post * side,
        sec,
        sec * post,
        carrier,
        obs[:, :, 3],
        obs[:, :, 2],
        ready,
        kit[:, :, 0] == 4,
        kit[:, :, 1] < 2,
        blind,
        speed,
        x[:, :, 11],
        shots[:, -1] > 0,
        shots.any(1),
        *both(hits),
        hp - h[:, -3, :, 5] / 100,
        peak(friend),
        friend.sum(2),
        peak(pair),
        peak(pair) ** 2,
        pair.sum(2),
        peak(pair * approach),
    )
    personal = block(
        *both(seen),
        *both(recently),
        *both(wall),
        *both(clear),
        *both(aim),
        *both(fine),
        *both(aim * pair),
        *both(prev),
        *both(clear * aim),
        *both(clear * fine),
        *both(projected),
        *both(direct),
        *both(lateral * aim),
        *both(projected * aim),
        peak(aim * risk),
        peak(clear.transpose(0, 2, 1) * pair),
        seen.sum(1),
        seen.sum(2),
        peak(risk * ready[:, None, :]),
        peak(risk * projected.transpose(0, 2, 1)),
        peak(fine.transpose(0, 2, 1) * clear.transpose(0, 2, 1)) * (1 - hp),
        peak(pair) * (1 - hp),
        peak(pair) * post,
    )

    # Order each row by focal, then opponent. Excluding focal from a
    # column maximum asks which teammate could help against this enemy.
    def exclude(v):
        mx = v.max(1, keepdims=True)
        alt = np.partition(v, -2, axis=1)[:, -2:-1]
        return np.where(v == mx, alt, mx) * foe

    def power(paths, dry=False):
        projection = paths if dry else paths * ~smoke
        visible = wall if dry else clear
        return (
            (0.10 + 0.9 * aim)
            * (0.20 + 0.8 * ready[:, :, None])
            * (0.3 + 0.7 * close)
            * (0.20 + 0.4 * visible + 0.4 * projection)
            * foe
        )

    def rev(v):
        return v.transpose(0, 2, 1)

    actual = power(projected)
    threat = rev(actual)
    extra = exclude(actual)
    instead = exclude(threat)
    marg = block(
        *both(actual),
        actual.sum(1),
        actual.sum(2),
        peak(extra),
        peak(instead),
        extra.sum(2),
        instead.sum(2),
        peak(close * extra),
        peak(close * instead),
    )
    idx = rotate(live)

    def triads(v, swap=False):
        guard = exclude(v)
        distract = exclude(rev(v))
        if swap:
            guard = np.take_along_axis(guard, idx[:, None, :], axis=2)
            distract = np.take_along_axis(distract, idx[:, None, :], axis=2)

        # Contrast a threat shared with others versus a threat that singles
        # out one player. The danger score itself never changes in controls.
        def links(other):
            share = other / (other + threat + 0.01)
            return block(
                peak(threat * other),
                peak(threat * share),
                peak(threat * (1 - share)),
                (threat * other).sum(2),
                peak(pair * risk * other),
                peak(nearby * other),
            )

        nearby = pair * (0.25 + 0.75 * risk)
        return links(guard), links(distract)

    guard, compete = triads(actual)
    blocks = [
        group,
        personal,
        marg,
        guard,
        compete,
        *triads(actual, True),
        *triads(power(reverse)),
        *triads(power(projected, True)),
    ]
    bounds = np.cumsum([0] + [b.shape[2] for b in blocks])

    def pick(*parts):
        return np.concatenate([np.arange(bounds[k], bounds[k + 1]) for k in parts])

    models = dict(
        solo=pick(0, 1),
        marginal=pick(0, 1, 2),
        guard=pick(0, 1, 2, 3),
        compete=pick(0, 1, 2, 4),
        full=pick(0, 1, 2, 3, 4),
        shift=pick(0, 1, 2, 5, 6),
        back=pick(0, 1, 2, 7, 8),
        dry=pick(0, 1, 2, 9, 10),
    )
    masks = dict(
        all=live,
        pre=live & ~post,
        post=live & post,
        unseen=live & ~seen.any(1),
        visible=live & seen.any(1),
        quiet=live & ~shots.any(1) & ~hits.any(1),
        multiple=live & (rivals >= 2) & (own >= 2),
        smoke=live & (smoke & foe).any(1),
        crowded=live & (instead.max(2) > 0.15),
        support=live & (extra.max(2) > 0.15),
    )
    # Stress test the plain linear baseline with nonlinear personal risk.
    pressure = peak(threat)
    proximity = peak(pair)
    slope = block(
        pressure**2,
        pressure**0.5,
        pressure * hp,
        pressure * ready,
        pressure * speed,
        pressure * proximity,
        pressure * seen.any(1),
        pressure * (own == 1),
        pressure * post,
        peak(actual) * pressure,
        pressure * peak(friend),
        pressure * recently.any(1),
        pressure * shots.any(1),
        pressure * gear,
        pressure * (rivals == 1),
        (threat > 0.05).sum(2),
        (threat > 0.20).sum(2),
        peak(threat * projected),
        proximity**0.5,
        proximity * speed,
        proximity * ready,
        proximity * seen.any(1),
        proximity * recently.any(1),
        proximity * shots.any(1),
        proximity * peak(friend),
        peak(fine) * pressure,
        peak(risk) * pressure,
    )
    add = np.arange(bounds[-1], bounds[-1] + slope.shape[2])
    models["strong"] = np.r_[models["marginal"], add]
    models["strong_full"] = np.r_[models["full"], add]
    models["strong_shift"] = np.r_[models["shift"], add]
    masks["same_risk"] = live & (pressure > 0.05)
    masks["no_wall"] = live & ~(wall | rev(wall)).any(1)
    return np.concatenate([*blocks, slope], axis=2), models, masks


def estimate(d, features, models, live, labels, subset=None):
    n = len(d)
    folds = list(partners(d, np.arange(n), len(load_forecasts()[0]), "both", True))
    code = d.groupby(["series", "map"]).ngroup().to_numpy()
    kinds, first = np.unique(code, return_index=True)
    target = np.stack(list(labels.values()), axis=-1)
    stats = []
    for k in kinds:
        a = live & (code[:, None] == k)
        if subset is not None:
            a &= subset
        u = np.c_[np.ones(a.sum()), features[a], target[a]]
        stats.append(u.T @ u)
    total = np.array(stats)
    size = features.shape[-1] + 1
    result = {k: np.zeros(target.shape, float) for k in models}
    seen = np.zeros(n, bool)
    calibrate = subset is None
    if calibrate:
        buckets = np.array(
            [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        )
        for k in ("strong", "strong_full"):
            result[k + "_cal"] = np.zeros(target.shape, float)
        index = np.r_[0, models["strong_full"] + 1]
        cases = features[live][:, index[1:] - 1].astype(float)
        positions = np.where(live)[0]
        obs = target[live]
    for tr, te in folds:
        np.testing.assert_array_equal(tr, tr[first][code])
        assert not seen[te].any()
        seen[te] = True
        mat = total[tr[first]].sum(0)
        variance = (mat.diagonal() - mat[0] ** 2 / mat[0, 0]) / mat[0, 0]
        penalty = 400 * variance.clip(min=1.0e-6)
        penalty[0] = 0
        regular = mat + np.diag(penalty)
        beta = np.zeros((size, len(models), target.shape[-1]))
        for j, cols in enumerate(models.values()):
            ix = np.r_[0, 1 + cols]
            beta[ix, j] = np.linalg.solve(regular[np.ix_(ix, ix)], mat[ix, size:])
        p = features[te].astype(float) @ beta[1:].reshape(size - 1, -1)
        p = p.reshape(*p.shape[:2], len(models), target.shape[-1]) + beta[0]
        for j, k in enumerate(models):
            result[k][te] = np.clip(p[:, :, j], 0, 1) * live[te, :, None]
        if calibrate:
            # Training-score bin means. Shrink each bin toward the raw
            # probability with 100 pseudo-observations. Never use a held label.
            select = tr[positions]
            for k in ("strong", "strong_full"):
                a = beta[index, list(models).index(k)]
                score = cases @ a[1:] + a[0]
                for j in range(score.shape[1]):
                    b = np.searchsorted(buckets, score[select, j])
                    mass = np.bincount(b, minlength=len(buckets) + 1)
                    hits = np.bincount(b, weights=obs[select, j], minlength=len(mass))
                    value = p[:, :, list(models).index(k), j]
                    test = np.searchsorted(buckets, value)
                    result[k + "_cal"][te, :, j] = (hits[test] + 100 * value.clip(0, 1)) / (mass[test] + 100) * live[te]
    assert seen.all()
    return {k: dict(zip(labels, v.transpose(2, 0, 1))) for k, v in result.items()}


def reporting(d, rows, labels, masks, pred):
    core = np.arange(len(d)) < len(load_forecasts()[0])
    live = masks["all"]
    masks.update(core=live & core[:, None], extra=live & ~core[:, None])
    for endpoint, truth in labels.items():
        error = {k: (v[endpoint] - truth) ** 2 for k, v in pred.items()}
        for stage, select in masks.items():
            tests = [("marginal", "full"), ("shift", "full"), ("strong", "strong_full")]
            if stage == "all":
                tests.extend(
                    [
                        ("solo", "full"),
                        ("solo", "marginal"),
                        ("marginal", "guard"),
                        ("marginal", "compete"),
                        ("compete", "full"),
                        ("guard", "full"),
                        ("dry", "full"),
                        ("back", "full"),
                        ("strong_shift", "strong_full"),
                        ("strong_full", "strong_full_cal"),
                        ("strong_cal", "strong_full_cal"),
                    ]
                )
            ix = select.any(1)
            count = select[ix].sum(1)
            w = count / count.sum()
            f = d[ix]
            for ref, model in tests:
                total = select.sum()
                delta = ((error[ref] - error[model]) * select).sum(1)[ix] / count
                gain = w @ delta
                row = dict(
                    test="strict",
                    stage=stage,
                    task=endpoint,
                    model=model,
                    control=ref,
                    n=total,
                    hits=truth[select].sum(),
                    expected=pred[model][endpoint][select].sum(),
                    base=error[ref][select].mean(),
                    brier=error[model][select].mean(),
                    gain=gain,
                    contribution=gain * total / live.sum(),
                    **compare(f, delta, w),
                )
                rows.append(row)
                if stage == "all" and ref in ("strong", "strong_shift", "marginal"):
                    print(
                        endpoint,
                        stage,
                        ref,
                        model,
                        np.round([row["base"], gain, row["series_low"], row["series_high"]], 7),
                        flush=True,
                    )


def cache(x, m, live):
    b = m["marginal"]
    path = OUT / "strandcover-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["cover"], x[:, :, m["full"][len(b) :]])
        return
    np.savez_compressed(
        path, base=x[:, :, b], cover=x[:, :, m["full"][len(b) :]], shift=x[:, :, m["shift"][len(b) :]], live=live
    )


def conditional(d, rows, x, models, live, y, p):
    keys = {k: v for k, v in models.items() if k in ("strong", "strong_full", "strong_shift")}
    # Death filters training only. Holdout rows always get predictions.
    cond = estimate(d, x, keys, live, {"given": y["trade"]}, subset=y["death"])
    poss = live.reshape(len(live), 2, 5).sum(2).repeat(5, 1) > 1
    for k in cond:
        cond[k]["given"] *= poss
    for name in ["given", "trade", "untraded"]:
        valid = y["death"] if name == "given" else live
        truth = y["trade"] if name == "given" else y[name]
        forecasts = {}
        for k in cond:
            q = cond[k]["given"]
            if name == "given":
                forecasts[k] = q
            else:
                forecasts[k] = p[k]["death"] * (q if name == "trade" else 1 - q)
                forecasts[k + "_direct"] = p[k][name]
                forecasts[k + "_frozen"] = p["strong"]["death"] * (q if name == "trade" else 1 - q)
        for ref in ["strong", "strong_shift"] + ([] if name == "given" else ["strong_full_direct", "strong_frozen"]):
            key = "strong_full_frozen" if ref == "strong_frozen" else "strong_full"
            diff = (forecasts[ref] - truth) ** 2 - (forecasts[key] - truth) ** 2
            a = valid.any(1)
            v = (diff * valid).sum(1)[a] / valid.sum(1)[a]
            w = valid.sum(1)[a] / valid.sum()
            stats = compare(d[a], v, w)
            print(name, ref, key, round(w @ v, 7), round(stats["series_low"], 7), round(stats["series_high"], 7))
            rows.append(
                dict(
                    test="factor",
                    task=name,
                    control=ref,
                    model=key,
                    n=valid.sum(),
                    hits=truth[valid].sum(),
                    expected=forecasts[key][valid].sum(),
                    gain=w @ v,
                    base=((forecasts[ref] - truth) ** 2)[valid].mean(),
                    brier=((forecasts[key] - truth) ** 2)[valid].mean(),
                    **stats,
                )
            )
        if name != "given":
            p["product" if name == "trade" else "product_loss"] = {name: forecasts["strong_full"]}
    return cond["strong_full"]["given"]


def diagnostics(d, rows, p, masks, y, lag, back, q):
    from startcover16 import bootstrap

    r = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    live = masks["all"]
    sec = d.seconds.to_numpy()
    slot = np.arange(len(d))
    for name, truth in y.items():
        methods = ["strong", "strong_full", "strong_full_cal"]
        if name in ("trade", "untraded"):
            methods.append("product" if name == "trade" else "product_loss")
        for k in methods:
            score = p[k][name]
            # A single name per round, break simultaneous ties by slot.
            chosen = np.where(live, score, -1).argmax(1)
            cuts = [0.03, 0.05, 0.1] if name == "trade" else [0.20, 0.30, 0.40]
            for cutoff in cuts:
                u = np.flatnonzero(score[slot, chosen] >= cutoff)
                u = u[np.lexsort((sec[u], r[u]))]
                a = u[~pd.Series(r[u]).duplicated().to_numpy()]
                b = chosen[a]
                if not len(a):
                    continue
                hit = truth[a, b]
                lead = lag[a, b]
                ci = bootstrap(d.series.to_numpy()[a])(hit.astype(float))
                rows.append(
                    dict(
                        test="first",
                        task=name,
                        model=k,
                        threshold=cutoff,
                        n=len(a),
                        hits=hit.sum(),
                        expected=score[a, b].sum(),
                        second=(hit & (lead >= 64)).sum(),
                        two=(hit & (lead >= 128)).sum(),
                        tail_trade=(hit & y["trade"][a, b] & (back[a, b] > 320)).sum(),
                        precision=hit.mean(),
                        low=ci["low"],
                        high=ci["high"],
                        rounds=len(np.unique(r)),
                    )
                )
            bins = [0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 1.01]
            for lo, hi in pairwise(bins):
                m = live & (score >= lo) & (score < hi)
                if m.any():
                    rows.append(
                        dict(
                            test="calibration",
                            task=name,
                            model=k,
                            threshold=lo,
                            n=m.sum(),
                            hits=truth[m].sum(),
                            expected=score[m].sum(),
                        )
                    )
        # Break down total gain by realized event delay. No label enters
        # prediction, and denominators remain all live player observations.
        old = p["strong"][name]
        new = p["strong_full"][name]
        delta = (old - truth) ** 2 - (new - truth) ** 2
        for lo, hi in [(1, 32), (33, 64), (65, 128), (129, 192), (193, 320), (321, 999)]:
            m = live & (lag >= lo) & (lag <= hi)
            rows.append(
                dict(
                    test="death_lag",
                    task=name,
                    threshold=lo,
                    n=m.sum(),
                    hits=truth[m].sum(),
                    contribution=delta[m].sum() / live.sum(),
                )
            )
        for tag, sel in dict(up=new - old >= 0.03, down=new - old <= -0.03).items():
            m = live & sel
            rows.append(
                dict(
                    test="large_shift",
                    task=name,
                    stage=tag,
                    n=m.sum(),
                    hits=truth[m].sum(),
                    expected=new[m].sum(),
                    old_expected=old[m].sum(),
                    trades=y["trade"][m].sum(),
                    deaths=y["death"][m].sum(),
                    conditional=q[m].sum(),
                    contribution=delta[m].sum() / live.sum(),
                )
            )


def main():
    d, h = development()[:2]
    y, lag, back = labels(d, h[:, -1, :, 5] > 0)
    x, models, masks = features(d, h)
    live = masks["all"]
    cache(x, models, live)
    p = estimate(d, x, models, live, y)
    rows = []
    reporting(d, rows, y, masks, p)
    q = conditional(d, rows, x, models, live, y, p)
    diagnostics(d, rows, p, masks, y, lag, back, q)
    pd.DataFrame(rows).to_csv(OUT / "strandcover.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
