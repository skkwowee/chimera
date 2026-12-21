"""A step, an early responder, and a later teammate turn.

Development preplant snapshots only. Select the final step-tagged sound
per emitter at ages 64..95 ticks. Estimate listener range from the latest
8 Hz pose strictly before that sound. The event origin stays fixed.
At +4 samples (24..31 ticks after the message), which live opponents
subsequently turn or move toward the event over the next half second?
Require emitter and receiver still alive at +4 samples. A receiver who
dies during the next half second contributes zero late change. All model
inputs stop at +4. This is retrospective sampling at regular clocks,
so rounds ending or planting before the clock are not represented.

The designated ally is the other living teammate nearest the source at
the pre-event pose. For receivers outside 1100, this distinguishes cases
where another teammate was within radius. Source and listener receipt,
communications and intent are unknown. Steps are demo player_sound
messages. Gunfire is a separate weapon_fire proxy. No effect is causal.

Fit shared ridge regressions, holding out both teams, tournament and
map. Turn is the change in cosine of horizontal alignment. Approach is
signed travel along the same initial bearing divided by 125. Start is
advance of at least 40 units, scored as clipped linear probability.
The formation comparison projects ally actions onto the receiver's
initial bearing. Adjacent uses the receiver's closest teammate. Second
uses the next closest if present, else the same ally. Nearest_source
uses the ally closest to the step. Stale takes the preceding interval.
The other comparison projects movement onto each ally's own bearing.
There, early uses that source-nearest teammate, wrong substitutes the
second closest to the step where possible, and prior changes the time.

N counts listener-event rows, not independent observations. Equal
pause rows give each represented snapshot one vote. Confidence limits
resample series holding forecasts fixed and are pointwise. Gain is
reference minus model squared error, except in radius rows where it
means the inside minus outside discontinuity estimated within 200 units.
Clean boundary events require one step after an empty bin from this
source, no gunfire in those two bins, and no potential listener sight
of the source at the two bin edges. Second_bin_clean repeats this test
at ages 32..63 in the same development pool. Other clean rows also
require a receiver outside radius with unchanged HP and an ally inside.
"""

import numpy as np
import pandas as pd
from edgepick16 import read
from exactbridge16 import partners
from history16 import OUT, development
from rotateroute16 import bootstrap


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / norm(v)[..., None].clip(min=1)


def face(v):
    phi = np.deg2rad(v[..., 3])
    return np.stack([np.cos(phi), np.sin(phi)], axis=-1)


def dot(a, b):
    return (a * b).sum(-1)


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def data(bin_index=5):
    assert bin_index in (5, 6)
    z, _ = read()
    r = z["r"]
    step = np.load(OUT / "demosound-local.npz")["events"][r, :, :, 1]
    shots = np.load(OUT / "fireclock-local.npz")["counts"][r]
    view = np.load(OUT / "pastview-local.npz")["possible"][r]
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r]
    row, src = np.where(step[:, bin_index, :, 0] > 0)
    e = step[row, bin_index, src]
    assert (e[:, 2] == 1100).all()
    k = 7 + 4 * (bin_index - 5) - e[:, 1].astype(int) // 8
    slots = (1 - src[:, None] // 5) * 5 + np.arange(5)
    x = pose[row[:, None], k[:, None], slots]
    near = norm(e[:, None, 3:6] - x[:, :, :3])
    live = (pose[row[:, None], k[:, None] + 4, slots, 5] > 0) & (pose[row, k + 4, src, 5] > 0)[:, None]
    event, w = np.where(live)
    i = slots[event, w]
    candidates = live[event] & (slots[event] != i[:, None])
    rank = np.argsort(np.where(candidates, near[event], np.inf), axis=1, kind="stable")
    first = slots[event, rank[:, 0]]
    valid = candidates.any(1)
    runner = np.where(candidates.sum(1) >= 2, slots[event, rank[:, 1]], first)
    first = np.where(valid, first, i)
    runner = np.where(valid, runner, i)
    u = row[event]
    s = src[event]
    offset = k[event]
    xyz = e[event, 3:6]
    age = e[event, 1]
    idx = r[u]
    pre = pose[u, offset, i]
    now = pose[u, offset + 4, i]
    assert (pre[:, 5] > 0).all()
    # Fixed bearings, measured from the pre-event position. Scores
    # measure the change in cosine alignment or displacement /125.
    aim = unit(xyz[:, :2] - pre[:, :2])
    dist = norm(xyz - pre[:, :3])
    source = pose[u, offset + 4, s]
    fresh = step[u, bin_index, s, 0] == 1
    onset = fresh & (step[u, bin_index - 1, s, 0] == 0)
    # The bin end is always reached by the forecast pose.
    quiet = ~shots[u, bin_index - 5 : bin_index - 3].any((1, 2))
    gun = shots[u, bin_index - 4, s] > 0
    hidden = ~view[u, bin_index : bin_index + 2, i, s].any(1)
    unfired = ~shots[u, bin_index - 5 : bin_index - 3, i].any(1)
    simple = quiet & hidden & onset
    health = now[:, 5]
    smooth = health == pre[:, 5]
    before = pose[u, offset - 4, i]

    # Independent summary of pre-, early and late directional change.
    def response(a, b):
        delta = (b[:, :2] - a[:, :2]) / 125
        return np.c_[dot(face(b) - face(a), aim), dot(delta, aim)]

    trend = response(before, pre)
    early = response(pre, now)
    if bin_index == 6:
        return dict(idx=idx, event=event, trend=trend, early=early, dist=dist, simple=simple)
    late = pose[u, offset + 8, i]
    survivor = late[:, 5] > 0
    target = response(now, late) * survivor[:, None]

    def state(p):
        f = face(p)
        return np.c_[dot(f, aim), cross(f, aim), dot(f, aim) ** 2, p[:, 5] / 100]

    def change(a, b):
        v = (b[:, :2] - a[:, :2]) / 125
        return np.c_[dot(v, aim), cross(v, aim), norm(v), dot(face(a), face(b)), abs(cross(face(a), face(b)))]

    stepdist = np.exp(-dist / 1000)
    direct = dist <= 1100
    # Include most recent own yaw and momentum, plus emitter movement.
    mid = pose[u, offset + 2, i]
    own = np.c_[
        np.ones(len(i)),
        i >= 5,
        age / 32,
        dist / 3000,
        stepdist,
        stepdist**2,
        direct,
        onset,
        quiet,
        gun,
        hidden,
        unfired,
        smooth,
        fresh,
        state(before),
        state(pre),
        state(mid),
        state(now),
        change(before, pre),
        change(pre, mid),
        change(mid, now),
        change(pre, now),
        early,
        trend,
        dot(face(now), aim) * stepdist,
        early * stepdist[:, None],
        early * direct[:, None],
        dot(face(source), aim),
        change(pose[u, offset, s], source),
        view[u, 6, s, i],
        view[u, 5, s, i],
        shots[u, 1, i] > 0,
        shots[u, 1].sum(1).clip(max=8) / 8,
        step[u, 5, :, 0].sum(1) / 10,
    ]

    def buddy(j):
        p = pose[u, offset, j]
        a = pose[u, offset - 4, j]
        b = pose[u, offset + 4, j]
        v = unit(xyz[:, :2] - p[:, :2])
        distance = norm(xyz - p[:, :3])
        ear = distance <= 1100
        strength = np.exp(-norm(pre[:, :3] - p[:, :3]) / 700)
        static = np.c_[
            valid,
            ear,
            np.exp(-distance / 1000),
            strength,
            dot(face(p), v),
            dot(v, aim),
            view[u, 5, j, s],
            view[u, 6, j, s],
            shots[u, 1, j] > 0,
            (p[:, 5] - b[:, 5]) / 100,
        ]

        def delta(lo, hi):
            turn = dot(face(hi) - face(lo), v)
            motion = dot(hi[:, :2] - lo[:, :2], v) / 125
            return np.c_[
                turn,
                turn.clip(min=0),
                turn * strength,
                turn * ear,
                turn * ear * (~direct),
                turn * dot(v, aim),
                motion,
                motion * strength,
                motion * ear,
                motion * ear * (~direct),
                turn * gun,
                turn * onset,
            ]

        return static * valid[:, None], delta(p, b) * valid[:, None], delta(a, p) * valid[:, None], ear & valid

    geo, moved, old, exposed = buddy(first)
    alt, wrong, _, alternate = buddy(runner)
    motion = np.c_[own, geo, alt]
    start = np.arange(motion.shape[1])
    a = np.arange(moved.shape[1]) + len(start)
    b = a + len(a)
    c = b + len(b)
    models = dict(
        all=np.c_[motion, moved, old, wrong],
        own=np.arange(own.shape[1]),
        state=start,
        early=np.r_[start, a],
        prior=np.r_[start, b],
        wrong=np.r_[start, c],
        both=np.r_[start, a, b],
        movement=np.r_[start, a[6:10]],
        yaw=np.r_[start, a[:6], a[10:]],
    )

    # A competing explanation is that a close formation moves together,
    # irrespective of who could hear which step. Project any ally's
    # motion onto the receiver's fixed bearing rather than the ally's.
    # Common context covers the adjacent and next-nearest teammates.
    sep = norm(x[event, :, :3] - pre[:, None, :3])
    order = np.argsort(np.where(candidates, sep, np.inf), axis=1, kind="stable")
    close = np.where(valid, slots[event, order[:, 0]], i)
    next_close = np.where(candidates.sum(1) > 1, slots[event, order[:, 1]], close)

    def follow(j):
        p = pose[u, offset, j]
        a = pose[u, offset - 4, j]
        b = pose[u, offset + 4, j]
        rel = p[:, :2] - pre[:, :2]
        spacing = np.exp(-norm(p[:, :3] - pre[:, :3]) / 500)
        axis = unit(rel)
        direction = dot(axis, aim)
        cosine = dot(face(p), face(pre))
        in_range = norm(p[:, :3] - xyz) <= 1100
        context = np.c_[
            spacing,
            direction,
            direction * spacing,
            cosine,
            dot(face(p), aim),
            in_range,
            shots[u, 1, j] > 0,
            view[u, 6, j, s],
            (p[:, 5] - b[:, 5]) / 100,
        ]

        def shift(lo, hi):
            displacement = (hi[:, :2] - lo[:, :2]) / 125
            step = dot(displacement, aim)
            turn = dot(face(hi) - face(lo), aim)
            return np.c_[
                step,
                step * spacing,
                step * direction,
                step * cosine,
                turn,
                turn * spacing,
                turn * direction,
                norm(displacement),
                norm(displacement) * direction,
                dot(displacement, axis) * direction,
                step * in_range,
                turn * in_range,
            ]

        return [part * valid[:, None] for part in (context, shift(p, b), shift(a, p))]

    fixed, advance, stale = follow(close)
    backup, swap, _ = follow(next_close)
    _, source_move, _ = follow(first)
    compact = np.c_[fixed, backup]
    local = np.arange(compact.shape[1]) + c[-1] + 1
    v = np.arange(advance.shape[1]) + local[-1] + 1
    lag = v + len(v)
    other = lag + len(v)
    same = other + len(v)
    basis = np.r_[start, local]
    models["all"] = np.c_[models["all"], compact, advance, stale, swap, source_move]
    models.update(
        adjacent=np.r_[basis, v],
        second=np.r_[basis, other],
        formation=basis,
        stale=np.r_[basis, lag],
        nearest_source=np.r_[basis, same],
        combined=np.r_[basis, v, same],
    )
    # Forecast starts toward the source when the receiver stayed
    # within 12 units over the first interval. The nearest teammate
    # began within 350 units. A start covers 40+ units along the
    # receiver's pre-event bearing, within the subsequent half second.
    relay = ~direct & exposed
    close_still = valid & (fixed[:, 0] >= np.exp(-350 / 500)) & (norm(now[:, :2] - pre[:, :2]) < 12)
    starts = close_still & (advance[:, 0] >= 40 / 125)
    stopped = close_still & (advance[:, 7] < 12 / 125)

    scopes = dict(
        all_steps=valid,
        close_still=close_still,
        teammate_forward=starts,
        teammate_steady=stopped,
        teammate_back=close_still & (advance[:, 0] <= -40 / 125),
        neither_forward=starts & (~direct) & (~exposed),
        distant_forward=starts & relay,
        outside=relay,
        clean=relay & simple & smooth,
        gun=relay & gun,
        neither=valid & (~direct) & (~exposed),
        distinct=valid & (close != first),
        indirect=relay & (close != first),
        inside=direct & exposed,
        outside_turn=relay & (moved[:, 0] > 0.15),
        two_inside=relay & alternate & (candidates.sum(1) >= 2),
    )
    tables = dict(
        dist=dist,
        idx=idx,
        trend=trend,
        early=early,
        target=np.c_[target, target[:, 1] >= 40 / 125],
        onset=onset,
        quiet=quiet,
        simple=simple,
        hidden=hidden,
        event=event,
        direct=direct,
        exposed=exposed,
        turn=moved[:, 0],
        gun=gun,
        survivor=survivor,
    )
    return tables, models, scopes


def predict(d, t, models):
    # Exact ridge sufficient statistics per demo. All held series
    # exclude both teams, event and map from every fit.
    y = t["target"]
    r = t["idx"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, first, g = np.unique(demo, return_index=True, return_inverse=True)
    blocks = [np.flatnonzero(g == k) for k in range(len(first))]
    folds = list(partners(d, r[first], 0, "both", True))
    slots = np.zeros(len(first), int)
    for _, b in folds:
        slots += b
    assert (slots == 1).all()
    # Designs reuse the same columns with differing masks.
    x = models["all"]
    mom = np.stack([x[idx].T @ x[idx] for idx in blocks])
    rhs = np.stack([x[idx].T @ y[idx] for idx in blocks])
    bank = {}
    for key, cols in models.items():
        if key == "all":
            continue
        p = np.zeros_like(y)
        for train, test in folds:
            stat = mom[train].sum(0)[np.ix_(cols, cols)]
            target = rhs[train].sum(0)[cols]
            ridge = np.eye(len(cols)) * 35
            ridge[0, 0] = 0
            beta = np.linalg.solve(stat + ridge, target)
            which = np.concatenate([blocks[j] for j in np.flatnonzero(test)])
            p[which] = x[np.ix_(which, cols)] @ beta
        p[:, 2] = p[:, 2].clip(0, 1)
        bank[key] = p
    return bank


def comparison(d, t, bank, scopes):
    rows = []
    for scope, keep in scopes.items():
        idx = t["idx"][keep]
        compare = bootstrap(d, idx)
        for k, task in enumerate(["turn", "approach", "start"]):
            y = t["target"][keep, k]
            costs = {key: (v[keep, k] - y) ** 2 for key, v in bank.items()}
            for model, ref in [
                ("state", "own"),
                ("early", "state"),
                ("early", "prior"),
                ("early", "wrong"),
                ("early", "movement"),
                ("early", "yaw"),
                ("both", "prior"),
                ("both", "early"),
                ("adjacent", "formation"),
                ("adjacent", "second"),
                ("adjacent", "stale"),
                ("adjacent", "nearest_source"),
                ("combined", "adjacent"),
            ]:
                if (
                    scope
                    in (
                        "close_still",
                        "teammate_forward",
                        "teammate_steady",
                        "teammate_back",
                        "neither_forward",
                        "distant_forward",
                    )
                ) != (task == "start"):
                    continue
                if task == "start" and model != "adjacent":
                    continue
                old = costs[ref]
                loss = costs[model]
                rows.append(
                    dict(
                        task=task,
                        scope=scope,
                        model=model,
                        ref=ref,
                        n=len(idx),
                        windows=len(np.unique(idx)),
                        events=len(np.unique(t["event"][keep])),
                        mean=y.mean(),
                        base=old.mean(),
                        mse=loss.mean(),
                        residual=(y - bank[ref][keep, k]).mean(),
                        forecast=bank[model][keep, k].mean(),
                        **compare(old - loss),
                    )
                )
    return rows


def sensitivity(d, t, bank, scopes):
    # Equalize snapshots, rather than emphasizing many simultaneous cues.
    # These are the unchanged forecasts fit on listener-event rows.
    rows = []
    for scope in ("all_steps", "outside", "neither", "indirect"):
        keep = scopes[scope]
        idx, g = np.unique(t["idx"][keep], return_inverse=True)
        compare = bootstrap(d, idx)
        weight = np.bincount(g)

        def average(x, g=g, weight=weight):
            return np.bincount(g, x) / weight

        for k, task in enumerate(("turn", "approach")):
            y = t["target"][keep, k]
            errors = {key: average((v[keep, k] - y) ** 2) for key, v in bank.items()}
            for ref in ("formation", "second", "stale", "nearest_source"):
                p, q = errors["adjacent"], errors[ref]
                rows.append(
                    dict(
                        task=task,
                        scope=scope + "_equal_pause",
                        model="adjacent",
                        ref=ref,
                        n=keep.sum(),
                        windows=len(idx),
                        events=len(np.unique(t["event"][keep])),
                        mean=average(y).mean(),
                        base=q.mean(),
                        mse=p.mean(),
                        **compare(q - p),
                    )
                )
    return rows


def boundary(d, t):
    # Separate linear trends either side within 200 units, triangular
    # weights. Gain in these rows is the estimated inside-minus-outside
    # jump (a signed change, not an improvement in error).
    rows = []
    repeat = "target" not in t
    selections = (
        {"second_bin_clean": t["simple"]}
        if repeat
        else dict(all_steps=t["idx"] >= 0, onset=t["onset"], clean=t["simple"], gun=t["gun"])
    )
    for scope, select in selections.items():
        for threshold in (800, 1100, 1400):
            z = (t["dist"] - threshold) / 200
            keep = select & (abs(z) < 1)
            x = z[keep]
            idx = t["idx"][keep]
            group = pd.factorize(d.series.iloc[idx])[0]
            n = group.max() + 1
            if n < 15:
                continue
            inside = x <= 0
            design = np.c_[np.ones(len(x)), x, inside, inside * x]
            w = 1 - abs(x)
            outcomes = dict(
                before=t["trend"][keep], early=t["early"][keep], early_minus_before=t["early"][keep] - t["trend"][keep]
            )
            if not repeat:
                outcomes["late"] = t["target"][keep, :2]
            truth = np.column_stack(list(outcomes.values()))
            pieces = np.array(
                [design[group == i].T @ (w[group == i, None] * np.c_[design, truth][group == i]) for i in range(n)]
            )
            boot = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=2000)
            result = (np.vstack([np.ones(n), boot]) @ pieces.reshape(n, -1)).reshape(-1, 4, pieces.shape[-1])
            effect = np.linalg.solve(result[:, :, :4], result[:, :, 4:])[:, 2, :]
            lo, hi = np.quantile(effect[1:], [0.025, 0.975], axis=0)
            for j, task in enumerate(("turn", "approach")):
                for k, bin_name in enumerate(outcomes):
                    c = 2 * k + j
                    rows.append(
                        dict(
                            task=task,
                            scope=scope,
                            model=bin_name,
                            ref=f"radius{threshold}",
                            n=len(idx),
                            windows=len(np.unique(idx)),
                            events=len(np.unique(t["event"][keep])),
                            mean=truth[:, c].mean(),
                            gain=effect[0, c],
                            low=lo[c],
                            high=hi[c],
                            series=n,
                        )
                    )
    return rows


def main():
    d = development()[0]
    t, m, s = data()
    bank = predict(d, t, m)
    rows = comparison(d, t, bank, s)
    rows.extend(sensitivity(d, t, bank, s))
    rows.extend(boundary(d, t))
    del m
    rows.extend(boundary(d, data(6)))
    pd.DataFrame(rows).to_csv(OUT / "braidcue.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
