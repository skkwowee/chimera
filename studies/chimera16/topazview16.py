"""Topaz. Ordered two-person pressure on a common opponent from quiet clocks.

Development-only Sapphire pauses at one and two seconds after a gun
kill, with unchanged live roster and a one-player difference. Keep each
friendly side with at least two survivors and neither a friendly gun
discharge nor a possible gun report on any ally in the past half second.
No conditioning on future activity, contact, survival or time remaining.

First contact is the next unique opposing gun HP pair by five seconds.
The second role goes to the first other ally exchanging gun HP with the
same opponent, strictly after that event and within 128 ticks. Count
both support and further injury, including after first player's death.
A tie among several partners has no unique second role. Only outcomes
use opponent identity. Predictions take friendly telemetry, shared
screens and anonymous acoustic estimates using Sapphire assumptions.
An additional data quality check excludes team histories with a living
friend missing HP, near-zero coordinates or >100 units travel in 8 ticks.
This can miss corruption on unobserved emitters. Acoustic approximations
do not demonstrate perception or intent, nor do shots establish support.

Primary outcome is a 31-class summed Brier loss on every eligible pause,
including distinct first-only actors and no unique first pair. Refit
ridge rates (40), centered first-role shares (35), then second-role
probabilities conditional on the hypothetical first actor (30). Center
against uniform, floor first-role weights at .005 then normalize. Clip
rates and conditional second probabilities to [0,1], cap total second
mass at one for each hypothetical actor. Only training labels select
conditional training cases. Distance controls HP, gear, readiness proxies,
friendly status, current screen flags and spacing. Motion adds relative
movement and turn over a quarter second. Actual adds common access to
points 300, 750 and 1300 units along the first player's sightline using
static rays and the partner's aim. Stale repeats the rays 16 ticks ago.
Wrong cycles common access among possible partners, fixed if only one.
Steps adds shared and individual anonymous step flags in the last 32
ticks to the second-role model. Old steps uses the previous half second,
peer steps rotates assigned pairs. All first-role models use Sapphire
step, screen, motion and team information.

Secondary outcomes. Clean replaces the rate target with first contact
at least a second ahead and no prior gun discharge before one second,
using the same role shares. Early events count as negatives. Shot uses
the first other friendly discharger within two seconds after first HP
regardless of direction or target. Either sums both HP pair orders.
Pairloss collapses singletons and no contact. Oracle asks for the second
actor given both that they exist and who was first, with two or more
possible partners. Ties split credit. Reveal asks who follows given the
first actor only. These two evaluations use retrospective information,
not legal early alerts. First is one threshold call per round and side,
unchanged prediction clock. Lead times are seconds among hits, win counts
are friendly victories among hits. Trade counts a gun kill by the named
partner on that opponent after the opponent killed the first actor,
within two seconds of first HP. Hurt and dealt may overlap.

Strict excludes event, both teams and map, teams relaxes map, maps holds
out map alone. Gains are reductions in Brier, accuracy over uniform for
oracle, differences in accuracy for oracle contrasts, and observed minus
predicted for first and reveal. Intervals resample series with forecasts
held fixed. Exploratory development comparisons, no multiplicity correction.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from history16 import OUT
from rotateroute16 import bootstrap
from sapphireview16 import cohort, development, outcomes, signals
from sapphireview16 import features as personal
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import gaze


def labels(t, h, k):
    events = np.load(OUT / "popfire-local.npz")["events"]
    a = h // 2
    side = h % 2
    r = t["r"][a]
    lo, hi = np.searchsorted(events[:, 0], [r, r + 1])
    lag = t["case"][a]
    first_actor = np.where(t["actor"][a] // 5 == side, t["actor"][a], t["victim"][a])
    rival = np.where(t["actor"][a] // 5 == side, t["victim"][a], t["actor"][a])
    n = len(r)
    partner = np.full(n, -1)
    age = np.full(n, 999)
    died, reply, injury, trade, tie, shoot, lethal = np.zeros((7, n), bool)
    gunpartner = np.full(n, -1)
    for b in np.flatnonzero(first_actor >= 0):
        _, tick, i, j, fire, kind, dmg = events[lo[b] : hi[b]].T
        u, v = first_actor[b], rival[b]
        dt = tick - t["tick"][a[b]] - lag[b]
        window = (dt > 0) & (dt <= 128)
        valid = window & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (fire == 1)
        ally = (i // 5 == side[b]) & (i != u) & (j == v)
        enemy = (i == v) & (j != u)
        link = valid & (kind == 0) & (dmg > 0) & (ally | enemy)
        when = dt[link].min(initial=999)
        shoots = window & (kind == 2) & (fire == 1) & (i >= 0) & (i // 5 == side[b]) & (i != u)
        shot = dt[shoots].min(initial=999)
        helpers = np.unique(i[shoots & (dt == shot)])
        if len(helpers) == 1:
            gunpartner[b] = helpers[0]
        shoot[b] = len(helpers) > 0
        if when == 999:
            continue
        dst = np.unique(np.where(ally, i, j)[link & (dt == when)])
        if len(dst) != 1:
            tie[b] = True
            continue
        partner[b] = dst[0]
        age[b] = when
        assert k[b, dst[0]] and dst[0] != u
        reply[b] = (link & ally & (dt == when)).any()
        injury[b] = (link & enemy & (dt == when)).any()
        loss = dt[(dt >= 0) & (kind == 1) & (j == u)].min(initial=999)
        died[b] = loss <= when
        lethal[b] = np.any((dt == loss) & (kind == 1) & (j == u) & (i == v) & (fire == 1))
        trade[b] = lethal[b] & np.any(valid & (kind == 1) & ally & (i == dst[0]) & (dt > loss))
    print(
        "cases, initial, pairs, ties, took, gave, lost, trade",
        len(h),
        (first_actor >= 0).sum(),
        (partner >= 0).sum(),
        tie.sum(),
        injury.sum(),
        reply.sum(),
        died.sum(),
        trade.sum(),
    )
    return dict(
        a=a,
        r=r,
        side=side,
        lead=lag,
        age=age,
        person=first_actor,
        partner=partner,
        dealt=reply,
        hurt=injury,
        fallen=died,
        trade=trade,
        tie=tie,
        shoot=shoot,
        gunpartner=gunpartner,
        win=t["t_win"][a] == (side == 0),
        clean=t["clean"][a],
        first_shot=t["next_shot"][a],
    )


def dataset():
    d = development()[0]
    t, old, raw, bank = cohort(d)
    signals(t, raw, bank)
    outcomes(t, raw, d)
    a, i = np.where(t["live"])
    personal(t, old, bank, a, i)
    history = bank[a, :, i]
    bad = (
        (history[:, :, 5] <= 0).any(1)
        | (norm(history[:, :, :3]) < 1).any(1)
        | (norm(np.diff(history[:, :, :3], axis=1)).max(1) > 100)
    )
    audit = np.bincount(t["party"], bad) > 0
    valid = t["quiet"] & (t["sizes"] >= 2)
    print("invalid friend history", bad.sum(), audit[valid].sum())
    valid &= ~audit
    used = valid[t["party"]]
    h, group = np.unique(t["party"][used], return_inverse=True)
    pos = h // 2
    slots = i[used]
    alive = t["live"][pos] & (np.arange(10) // 5 == h[:, None] % 2)
    np.testing.assert_array_equal(np.where(alive)[1], slots)
    y = labels(t, h, alive)
    ix, who, helper = np.where(alive[:, :, None] & alive[:, None, :] & ~np.eye(10, dtype=bool))
    starts = np.zeros_like(alive, dtype=int)
    starts[group, slots] = np.arange(len(group))
    actor = starts[ix, who]
    peer = starts[ix, helper]
    data = dict(
        h=h,
        group=group,
        slots=slots,
        actor=actor,
        peer=peer,
        alive=alive,
        ix=ix,
        who=who,
        helper=helper,
        used=used,
        count=alive.sum(1),
        adv=t["advantage"][h],
        age=t["age"][pos],
    )
    return d, t, y, data


def norm(x):
    return np.sqrt((x * x).sum(-1))


def alignment(d, r, u, v):
    # A virtual ray sent along the first player's current crosshair.
    # Sample static map clearance from BOTH players, no enemy target.
    def eye(x):
        p = x[:, :3].copy()
        p[:, 2] += 64 - 18 * x[:, 11]
        return p

    source = eye(u)
    other = eye(v)
    point = source[:, None] + gaze(u)[:, None] * np.array([300, 750, 1300])[None, :, None]
    direction = point - other[:, None]
    reach = norm(direction)
    cosine = (direction * gaze(v)[:, None]).sum(-1) / np.maximum(reach, 1)
    close = np.exp(-reach / 1200)
    aim = np.exp(7 * (cosine - 1))
    opened = np.zeros_like(aim, dtype=bool)
    for name, ids in d.iloc[r].reset_index(drop=True).groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        target = point[ids].reshape(-1, 3)
        opened[ids] = (
            clear(scene, source[ids].repeat(3, axis=0), target) & clear(scene, other[ids].repeat(3, axis=0), target)
        ).reshape(-1, 3)
        del mesh, scene, tri
    return np.c_[
        aim.max(1),
        opened.any(1),
        (aim * close).max(1),
        (close * opened).max(1),
        (aim * opened).max(1),
        aim * opened * close,
    ]


def features(d, t, y, b):
    ix, i, j = b["ix"], b["who"], b["helper"]
    a = y["a"][ix]
    u0, u = t["x"][a, 0, i], t["x"][a, 1, i]
    v0, v = t["x"][a, 0, j], t["x"][a, 1, j]
    edge = u[:, :3] - v[:, :3]
    dist = norm(edge)
    ray = edge / np.maximum(1, dist[:, None])
    du = u[:, :3] - u0[:, :3]
    dv = v[:, :3] - v0[:, :3]
    size = b["count"][ix]
    print("max move", norm(du).max(), norm(dv).max(), "moves >100", np.sum(norm(du) > 100))
    print("pool peak", np.max(np.abs(t["pulse_pool"][b["h"]])))
    near = np.exp(-dist / 500)
    open_line = t["geom"][a, 1, i, j, 1]
    state = np.c_[
        np.ones(len(i)),
        size / 5,
        1 / (size - 1),
        b["adv"][ix],
        b["age"][ix] / 128,
        dist / 2000,
        near,
        np.exp(-dist / 200),
        np.abs(edge[:, 2]) / 200,
        open_line,
        near * open_line,
    ]
    for x, player in [(u, b["actor"]), (v, b["peer"])]:
        state = np.c_[
            state,
            x[:, 5] / 100,
            x[:, 7] / 5000,
            x[:, 8] > 0,
            x[:, 9] > 0,
            x[:, 14] > 0,
            t["hero"][b["used"]][player],
            t["seen"][b["used"]][player],
        ]
    motion = np.c_[
        norm(du) / 60,
        norm(dv) / 60,
        norm(du - dv) / 100,
        (du * ray).sum(1) / 60,
        (dv * ray).sum(1) / 60,
        (gaze(u) * gaze(u0)).sum(1),
        (gaze(v) * gaze(v0)).sum(1),
    ]
    motion = np.clip(motion, -1.5, 1.5)
    current = alignment(d, y["r"][ix], u, v)
    prev = alignment(d, y["r"][ix], u0, v0)
    peer = np.arange(len(i)) + 1
    peer[np.r_[np.diff(b["actor"]) != 0, True]] -= (size - 1)[np.r_[np.diff(b["actor"]) != 0, True]]
    assert np.array_equal(i, i[peer]) and np.array_equal(ix, ix[peer])
    notes = t["notes"]

    def steps(start):
        us, them = [notes[a, z, 0, start : start + 4] for z in [i, j]]
        return np.c_[
            us.any((1, 2)),
            them.any((1, 2)),
            us.any(2).sum(1) / 4,
            them.any(2).sum(1) / 4,
            (us.any(2) & them.any(2)).any(1),
            us[:, :, 0].any(1),
            them[:, :, 0].any(1),
        ]

    now = steps(0)
    base = np.c_[state, motion]
    full = np.c_[base, current]
    return dict(
        distance=state,
        motion=base,
        actual=full,
        stale=np.c_[base, prev],
        wrong=np.c_[base, current[peer]],
        steps=np.c_[full, now],
        old_steps=np.c_[full, steps(4)],
        peer_steps=np.c_[full, now[peer]],
    )


def regress(x, train, test, target, ridge, offset=True):
    m = x[train]
    reg = np.eye(m.shape[1]) * ridge
    if offset:
        reg[0, 0] = 0
    return x[test] @ np.linalg.solve(m.T @ m + reg, m.T @ target[train])


def forecast(d, t, y, b, mat, split):
    r = y["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, index, g = np.unique(demo, return_index=True, return_inverse=True)
    if split == "maps":
        arena = d["map"].to_numpy()[r[index]]
        folds = [(arena != v, arena == v) for v in np.unique(arena)]
    else:
        folds = list(partners(d, r[index], 0, "both", split == "strict"))
    np.testing.assert_array_equal(sum(te.astype(int) for _, te in folds), np.ones(len(index)))
    group = b["group"]
    size = b["count"]
    ix = b["ix"]
    slot = b["slots"]
    actor = b["actor"]
    pool = t["pulse_pool"][b["h"]].astype(float)
    person = t["actors"]["same"][b["used"]].astype(float)
    pool = np.clip(pool, -4, 4)
    person = np.clip(person, -4, 4)
    rates = np.zeros((len(r), 2))
    targets = np.c_[y["person"] >= 0, y["clean"]].astype(float)
    centered = (slot == y["person"][group]) - 1 / size[group]
    observed = np.flatnonzero(b["who"] == y["person"][ix])
    help_labels = np.c_[b["helper"] == y["partner"][ix], b["helper"] == y["gunpartner"][ix]].astype(float)
    shares = np.zeros(len(slot))
    pred = {name: np.zeros((len(ix), 2)) for name in mat}
    for train, test in folds:
        tr, te = train[g], test[g]
        rates[te] = regress(pool, tr, te, targets, 40)
        filter_actor = tr[group] & (y["person"][group] >= 0)
        shares[te[group]] = regress(person, filter_actor, te[group], centered, 35, False)
        fit = observed[tr[ix[observed]]]
        evaluate = np.flatnonzero(te[ix])
        for name, matrix in mat.items():
            pred[name][evaluate] = regress(matrix, fit, evaluate, help_labels, 30)
    shares = (shares + 1 / size[group]).clip(0.005, 1)
    shares /= np.bincount(group, shares)[group]
    for p in pred.values():
        np.clip(p, 0, 1, out=p)
        for z in p.T:
            z /= np.maximum(1, np.bincount(actor, z)[actor])
    return rates.clip(0, 1), shares, pred


def matrix(y, b, rate, shares, cond, second, clean):
    ix = b["ix"]
    n = len(rate)
    groups = b["group"]
    act = b["actor"]
    pair = 5 * (b["who"] % 5) + b["helper"] % 5
    pred = np.zeros((n, 31))
    p = rate[groups] * shares
    pred[ix, pair] = p[act] * cond
    pred[groups, 25 + b["slots"] % 5] = p * (1 - np.bincount(act, cond))
    pred[:, 30] = 1 - rate
    np.testing.assert_allclose(pred.sum(1), 1, atol=1e-7)
    assert pred.min() > -1e-7
    who = y["person"]
    hit = np.where(second >= 0, 5 * (who % 5) + (second % 5), 25 + (who % 5))
    target = np.where(clean & (who >= 0), hit, 30)
    return pred, target


def alerts(d, t, y, b, split, task, name, p, target, rows):
    r = y["r"]
    tick = t["tick"][y["a"]]
    side = y["side"]
    key = 2 * r + side
    best = p[:, :25].argmax(1)
    score = p[:, :25].max(1)
    for threshold in [0.02, 0.05, 0.1]:
        ids = first(key, tick, score, score >= threshold)
        if len(ids) < 10:
            continue
        ok = ids[best[ids] == target[ids]]
        stats = bootstrap(d, r[ids])((best[ids] == target[ids]) - score[ids])
        rows.append(
            dict(
                split=split,
                task=task,
                model=name,
                test="first",
                cut=threshold,
                n=len(ids),
                possible=len(np.unique(key)),
                available=len(np.unique(key[target < 25])),
                hits=len(ok),
                pred=score[ids].mean(),
                obs=len(ok) / len(ids),
                false=len(ids) - len(ok),
                lead1=(y["lead"][ok] >= 64).sum(),
                clean=y["clean"][ok].sum(),
                lead=np.median(y["lead"][ok]) / 64 if len(ok) else None,
                second_lead=np.median(y["lead"][ok] + y["age"][ok]) / 64 if len(ok) and task != "shot" else None,
                trade=y["trade"][ok].sum(),
                dealt=y["dealt"][ok].sum(),
                hurt=y["hurt"][ok].sum(),
                win=y["win"][ok].sum(),
                **stats,
            )
        )
        if split == "strict" and task == "hp" and name == "actual" and threshold == 0.05:
            for subset in (
                ok[y["clean"][ok] & y["trade"][ok]],
                ok[y["clean"][ok] & y["hurt"][ok]],
                ids[best[ids] != target[ids]],
            ):
                for j in subset[np.argsort(-score[subset])[:2]]:
                    m = d.iloc[r[j]]
                    off = side[j] * 5 + 1
                    print(
                        "example",
                        r[j],
                        m["map"],
                        m["round"],
                        tick[j],
                        score[j],
                        off + best[j] // 5,
                        off + best[j] % 5,
                        "actual",
                        y["person"][j] + 1,
                        y["partner"][j] + 1,
                        "ticks",
                        y["lead"][j],
                        y["first_shot"][j],
                        y["age"][j],
                        "trade,hurt,won",
                        y["trade"][j],
                        y["hurt"][j],
                        y["win"][j],
                    )


def evaluate(d, t, y, b, features, split, rows):
    rates, shares, pred = forecast(d, t, y, b, features, split)
    r = y["r"]
    all_rows = r >= 0
    groups = dict(
        all=all_rows, choice=b["count"] >= 3, one=b["age"] == 64, two=b["age"] == 128, ahead=b["adv"], behind=~b["adv"]
    )
    for task, col, k, second, valid in [
        ("hp", 0, 0, y["partner"], all_rows),
        ("clean", 1, 0, y["partner"], y["clean"]),
        ("shot", 0, 1, y["gunpartner"], all_rows),
    ]:
        results = {}
        for name, p0 in pred.items():
            p, target = matrix(y, b, rates[:, col], shares, p0[:, k], second, valid)
            truth = np.eye(31)[target]
            loss = ((p - truth) ** 2).sum(1)
            pairloss = ((p[:, :25] - truth[:, :25]) ** 2).sum(1) + ((p[:, :25] - truth[:, :25]).sum(1)) ** 2
            top = p[:, :25].argmax(1)
            results[name] = (loss, pairloss, top, p[:, :25].sum(1))
            if name in ["distance", "actual"] and task != "shot":
                alerts(d, t, y, b, split, task, name, p, target, rows)
                if task == "hp":
                    unordered = p.copy()
                    left, right = np.triu_indices(5, 1)
                    ab = 5 * left + right
                    ba = 5 * right + left
                    unordered[:, ab] += unordered[:, ba]
                    unordered[:, ba] = 0
                    undirected = np.where(
                        target >= 25,
                        target,
                        5 * np.minimum(target // 5, target % 5) + np.maximum(target // 5, target % 5),
                    )
                    alerts(d, t, y, b, split, "either", name, unordered, undirected, rows)
        for group, mask in groups.items():
            if group != "all" and (split != "strict" or task == "shot"):
                continue
            ci = bootstrap(d, r[mask])
            linked = (target < 25) & mask
            for name, (loss, pairloss, top, prob) in results.items():
                if group != "all" and name not in ["distance", "actual", "wrong", "steps"]:
                    continue
                baseline = "actual" if "steps" in name else "distance"
                stats = ci((results[baseline][0] - loss)[mask])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        test=group,
                        model=name,
                        baseline=baseline,
                        n=mask.sum(),
                        hits=(linked & (top == target)).sum(),
                        available=linked.sum(),
                        pred=prob[mask].mean(),
                        obs=linked.sum() / mask.sum(),
                        loss=loss[mask].mean(),
                        pairloss=pairloss[mask].mean(),
                        **stats,
                    )
                )
            if group in ["all", "choice"]:
                for name, baseline in [
                    ("actual", "motion"),
                    ("actual", "stale"),
                    ("actual", "wrong"),
                    ("steps", "old_steps"),
                    ("steps", "peer_steps"),
                ]:
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            test="contrast_" + group,
                            model=name,
                            baseline=baseline,
                            n=mask.sum(),
                            **ci((results[baseline][0] - results[name][0])[mask]),
                        )
                    )
        if task != "hp":
            continue
        # Diagnostic after revealing first role and that a second exists.
        ix = b["ix"]
        pick = (b["who"] == y["person"][ix]) & (second[ix] >= 0) & (b["count"][ix] >= 3)
        case = np.unique(ix[pick])
        partner = b["helper"][pick]
        # Freeze forecasts and reveal first contact only. No conditioning
        # on a second actor actually being present. One chance per round
        # side using earliest qualifying pause. Gated by future contact,
        # hence explicitly a retrospective diagnostic.
        seen = b["who"] == y["person"][ix]
        possible = (b["count"] >= 3) & (y["person"] >= 0)
        for name in ("distance", "actual"):
            m = np.zeros((len(r), 10))
            m[ix[seen], b["helper"][seen]] = pred[name][seen, 0]
            confidence = m.max(1)
            for cut in [0.1, 0.2, 0.3]:
                ids = first(2 * r + y["side"], t["tick"][y["a"]], confidence, possible & (confidence >= cut))
                if len(ids) < 10:
                    continue
                ok = m[ids].argmax(1) == second[ids]
                hits = ids[ok]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        test="reveal",
                        model=name,
                        cut=cut,
                        n=len(ids),
                        hits=len(hits),
                        obs=ok.mean(),
                        pred=confidence[ids].mean(),
                        false=len(ids) - len(hits),
                        lead=np.median(y["age"][hits]) / 64 if len(hits) else None,
                        lead1=(y["age"][hits] >= 64).sum(),
                        trade=y["trade"][hits].sum(),
                        hurt=y["hurt"][hits].sum(),
                        dealt=y["dealt"][hits].sum(),
                        **bootstrap(d, r[ids])(ok - confidence[ids]),
                    )
                )
        rank = {}
        for name, z in pred.items():
            q = np.full((len(r), 10), -1.0)
            q[ix[pick], partner] = z[pick, 0]
            top = q[case].max(1)
            acc = (q[case, second[case]] == top) / (q[case] == top[:, None]).sum(1)
            rank[name] = acc
            rows.append(
                dict(
                    split=split,
                    task=task,
                    test="oracle",
                    model=name,
                    n=len(case),
                    obs=acc.mean(),
                    **bootstrap(d, r[case])(acc - 1 / (b["count"][case] - 1)),
                )
            )

        for control in ("distance", "motion", "wrong", "stale"):
            rows.append(
                dict(
                    split=split,
                    task=task,
                    test="oracle_contrast",
                    model="actual",
                    baseline=control,
                    n=len(case),
                    **bootstrap(d, r[case])(rank["actual"] - rank[control]),
                )
            )


if __name__ == "__main__":
    d, t, y, b = dataset()
    mat = features(d, t, y, b)
    rows = []
    for split in ("strict", "teams", "maps"):
        evaluate(d, t, y, b, mat, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "topazview.csv", index=False, float_format="%.8f")
