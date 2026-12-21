"""Which teammate next engages the shooter after a nonfatal injury?

Start from refugegrid16 preplant gun injuries. Condition on a living
shooter and victim at impact and one living teammate of the victim.
The primary delayed forecast observes the next 32 ticks and requires
both still alive and the game still preplant. A break means a clear
unsmoked ray in either direction at impact, none 32 ticks later.
This cannot establish intent, attention or who broke the line.

Freeze each ordered group at the forecast. The next opposing firearm
injury involving the original shooter, in ticks +33..160 from impact,
may involve the original victim, a different teammate hitting that
shooter (help), or the shooter hitting the other teammate (cost).
Distinct simultaneous edges are ambiguous and count as neither.
Short rounds and later plants remain. At +32 a new participant has
no opposing gun damage with that shooter in either direction from
32 ticks before impact through 32 ticks after impact. At impact use
only the first half of that history. The unrestricted exchange check
also counts teammate engagements after an original-pair repeat.
Repeated injuries in one round can overlap.
A separate forecast at the impact tick asks if the pair will separate
by 32 ticks with a teammate subsequently engaging. Death and failure
to separate are retained as negatives. The exact shooter is known.

All clocks and labels are spectator diagnostics on development data.
Refits exclude both teams, tournament and map. Scores use one vote per
cutoff-helper pair. Gains mean reference Brier minus model Brier, or
a change in hit rates when choosing the most likely helper. For call
and win rows, gains are observed minus predicted. Delayed requires
at least 64 ticks of lead after the second observation. Intervals
resample series or events at fixed predictions. Win contrasts stratify
on realized next combat, so they cannot identify causal effects.
Motion includes current roles, equipment and geometry to the victim.
Current adds direct sight and aim to and from the shooter. Stale uses
angles from 32 ticks earlier. Wrong swaps the shooter for a living
teammate where possible. Event adds previous sight, alignment changes
and known gun exchanges. Direction normalizes independent help and cost
scores and reports conditional Brier on switches. Named requires the
model's chosen helper and damage direction to be correct together.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development
from sight16 import TriangleMesh, clear, rtcore_scene
from sklearn.linear_model import LogisticRegression
from startcover16 import clouds, obscured

FILE = OUT / "refugeally-local.npz"
AGES = np.array([-32, 0, 32])
SLOT = np.arange(10)


def load():
    with np.load(OUT / "refugegrid-local.npz") as f:
        ix = np.searchsorted(f["off"], AGES)
        np.testing.assert_array_equal(f["off"][ix], AGES)
        z = {k: f[k] for k in ("r", "tick", "start", "i", "j", "plant", "remaining", "dmg")}
        z["x"] = f["x"][:, ix]
    x = z["x"]
    q = np.arange(len(x))
    i, j = z["i"], z["j"]
    live = x[:, :, :, 5] > 0
    ally = (j[:, None] // 5 == SLOT // 5) & (j[:, None] != SLOT)
    eligible = live[q, 1, i] & live[q, 1, j] & (ally & live[:, 1]).any(1)
    assert (z["tick"] < z["plant"]).all() and (z["tick"] >= z["start"] + 64).all()
    z = {k: v[eligible] for k, v in z.items()}
    # Never back-fill a present state. If only a past pose is missing,
    # use no displacement as a control.
    x = z["x"]
    gap = (x[:, 0, :, 5] <= 0) & (x[:, 1, :, 5] > 0)
    x[:, 0][gap] = x[:, 1][gap]
    print("injuries", len(x), "imputed history", gap.sum(), flush=True)
    return z


def outcomes(z):
    with np.load(OUT / "popfire-local.npz") as f:
        assert len(f["done"]) == 83
        events = f["events"]
    # Keep gun damage and emissions, in absolute tick order.
    good = (events[:, 4] == 1) & (events[:, 5] == 0) & (events[:, 2] >= 0) & (events[:, 3] >= 0) & (events[:, 6] > 0)
    good &= events[:, 2] // 5 != events[:, 3] // 5
    data = events[good]
    n = len(z["r"])
    first = np.full(n, 161, int)
    who = np.full(n, -1, int)
    direction = np.full(n, -1, int)
    prior = np.zeros((n, 2, 10), bool)
    last = np.zeros((n, 2, 10), int)
    help_any = np.zeros((n, 10), bool)
    cost_any = np.zeros_like(help_any)
    for q, (r, cut, i, j) in enumerate(zip(z["r"], z["tick"], z["i"], z["j"], strict=True)):
        a, b = np.searchsorted(data[:, 0], [r, r + 1])
        tau, src, dst = data[a:b, 1:4].T
        dt = tau - cut
        assert ((dt == 0) & (src == i) & (dst == j)).any()
        engage = (src == i) | (dst == i)
        other = np.where(src == i, dst, src)
        for slot, end in enumerate((0, 32)):
            use = engage & (dt >= -32) & (dt <= end)
            prior[q, slot, other[use]] = True
            np.maximum.at(last[q, slot], other[use], 1 + dt[use] + 32)
        active = engage & (other != j) & (dt > 32) & (dt <= 160)
        help_any[q, other[active & (dst == i)]] = True
        cost_any[q, other[active & (src == i)]] = True
        wait = dt[engage & (dt > 32)].min(initial=161)
        tied = engage & (dt == wait)
        if wait > 160:
            continue
        first[q] = wait
        if len(np.unique(10 * src[tied] + dst[tied])) != 1:
            continue
        who[q] = other[tied][0]
        direction[q] = int(dst[tied][0] == i)
    return dict(first=first, who=who, direction=direction, prior=prior, last=last, help_any=help_any, cost_any=cost_any)


def lines(d, z):
    n = len(z["r"])
    at = np.arange(n)
    values = np.zeros((n, len(AGES), 10, 10), bool)
    angle = np.zeros(values.shape, "f")
    for h, age in enumerate(AGES):
        poses = z["x"][:, h]
        angle[:, h] = degrees(poses)
        live = poses[:, :, 5] > 0
        frame = d.iloc[z["r"]].reset_index(drop=True)
        frame["seconds"] = (z["tick"] + age - z["start"]) / 64
        # A cut past round end never becomes usable.
        frame["seconds"] = np.minimum(frame.seconds.to_numpy(), (z["tick"] + z["remaining"] - z["start"]) / 64)
        smoke = clouds(frame)
        eye = poses[:, :, :3].copy()
        body = eye.copy()
        eye[:, :, 2] += 64 - 18 * poses[:, :, 11]
        body[:, :, 2] += 45 - 14 * poses[:, :, 11]
        enemy = live[:, :, None] & live[:, None, :] & (SLOT[:, None] // 5 != SLOT // 5)
        for name, ix in frame.groupby("map").indices.items():
            tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            rows, u, v = np.where(enemy[ix])
            q = ix[rows]
            start = eye[q, u]
            end = body[q, v]
            view = clear(scene, start, end) | clear(scene, start, eye[q, v])
            ok = np.flatnonzero(view)
            view[ok] &= ~obscured(smoke, q[ok], start[ok], end[ok])
            values[q, h, u, v] = view
            del scene, mesh, tri
    i, j = z["i"], z["j"]
    open_pair = values[at, :, i, j] | values[at, :, j, i]
    return dict(clear=values, angle=angle, open_pair=open_pair)


def prepare(d):
    z = load()
    if FILE.exists():
        with np.load(FILE) as f:
            for k in ("r", "tick", "i", "j"):
                np.testing.assert_array_equal(z[k], f[k])
            if "help_any" in f:
                return z | dict(f)
            record = dict(f)
        record.update(outcomes(z))
        np.savez_compressed(FILE, **record)
        return z | record
    record = {k: z[k] for k in ("r", "tick", "i", "j")}
    record.update(outcomes(z), **lines(d, z))
    np.savez_compressed(FILE, **record)
    return z | record


def eligible(z):
    x = z["x"]
    n = len(x)
    q = np.arange(n)
    i, j = z["i"], z["j"]
    live = x[..., 5] > 0
    helper = (j[:, None] // 5 == SLOT // 5) & (j[:, None] != SLOT)
    now = helper & live[:, 1]
    valid = (z["tick"] + 32 < z["plant"]) & (z["remaining"] >= 32) & live[q, 2, j] & live[q, 2, i]
    eligible = valid & (live[:, 2] & helper).any(1)
    later = helper & live[:, 2] & eligible[:, None]
    assert not (later & ~now).any()
    open0 = z["open_pair"][:, 1]
    gone = eligible & open0 & ~z["open_pair"][:, 2]
    return now, later, gone


def state(z, h):
    x = z["x"][:, h]
    i, j = z["i"], z["j"]
    q = np.arange(len(i))
    live = x[:, :, 5] > 0
    team = j // 5

    def totals(a):
        c = (a * live).reshape(-1, 2, 5).sum(2)
        return np.c_[c[q, team], c[q, 1 - team]]

    t = (z["tick"] + AGES[h] - z["start"]) / 64
    return np.c_[
        team,
        t / 64,
        (t / 64) ** 2,
        totals(live.astype(float)),
        totals(x[:, :, 5]) / 100,
        totals(x[:, :, 6]) / 100,
        totals(x[:, :, 7]) / 4000,
        z["dmg"] / 100,
        x[q, j, 5] / 100,
        x[q, i, 5] / 100,
        z["open_pair"][:, h],
    ]


def features(z, h, q, k):
    i, j = z["i"][q], z["j"][q]
    x = z["x"][:, h]
    pos = x[:, :, :3]
    prev = z["x"][:, h - 1, :, :3]
    u = pos - prev
    peer = rotate(x[:, :, 5] > 0)[q, i]
    speed = np.linalg.norm(u, axis=-1)

    def distance(a, b, old=False):
        points = prev if old else pos
        return np.linalg.norm(points[q, a] - points[q, b], axis=1)

    def orient(a, b, old=False):
        ab = z["angle"][q, h - int(old), a, b]
        return np.exp(-ab / 25)

    def ray(a, b, old=False):
        return z["clear"][q, h - int(old), a, b]

    def toward(a, b):
        line = pos[q, b] - pos[q, a]
        return ((u[q, a] * line).sum(1) / np.linalg.norm(line, axis=1).clip(min=1)) / 120

    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] == 0)
    base = np.c_[
        state(z, h)[q],
        speed[q, j] / 120,
        speed[q, i] / 120,
        speed[q, k] / 120,
        toward(j, i),
        toward(i, j),
        toward(k, j),
        x[q, k, 5] / 100,
        x[q, k, 7] / 4000,
        ready[q, k],
        ready[q, i],
        np.exp(-distance(i, j) / 900),
        np.exp(-distance(k, j) / 600),
        orient(k, j),
        ray(k, j),
        orient(i, j),
        orient(j, i),
    ]

    def geometry(s):
        return np.c_[np.exp(-distance(k, s) / 750), toward(k, s), toward(s, k)]

    def look(s, old=False):
        f = orient(k, s, old)
        b = orient(s, k, old)
        outgoing = ray(k, s)
        incoming = ray(s, k)
        return np.c_[f, b, outgoing, incoming, f * outgoing, b * incoming]

    motion = np.c_[base, geometry(i)]
    current = np.c_[motion, look(i)]
    stale = np.c_[motion, look(i, True)]
    wrong = np.c_[base, geometry(peer), look(peer)]
    past = z["prior"][q, h - 1, k]
    recent = z["last"][q, h - 1, k] / (33 + AGES[h])
    change = orient(k, i) - orient(k, i, True)
    event = np.c_[current, past, recent, change, ray(k, i, True), ray(i, k, True)]
    return dict(motion=motion, current=current, stale=stale, wrong=wrong, event=event), peer


def fit(d, r, models, targets):
    values = np.column_stack(list(targets.values()))
    out = {k: np.zeros(values.shape) for k in models}
    seen = np.zeros(len(r), bool)
    for fold, (train, test) in enumerate(partners(d, r, 0, "both", True)):
        assert not seen[test].any()
        seen[test] = True
        for name, x in models.items():
            a = x[train]
            mean = a.mean(0)
            scale = a.std(0).clip(min=0.10)
            first = np.ascontiguousarray((a - mean) / scale, dtype=float)
            held = (x[test] - mean) / scale
            for t, y in enumerate(values.T):
                model = LogisticRegression(C=0.01, solver="newton-cholesky", max_iter=60, tol=2e-6)
                model.fit(first, y[train])
                assert model.n_iter_.max() < 60
                out[name][test, t] = model.predict_proba(held)[:, 1]
        if fold % 25 == 0 and len(models) > 1:
            print(fold, seen.sum(), flush=True)
    assert seen.all()
    return out


def summaries(z):
    now, later, broken = eligible(z)
    valid = later.any(1)
    repeat = z["who"] == z["j"]
    switched = (z["who"] >= 0) & ~repeat
    allied = switched & (z["direction"] == 1)
    cost = switched & ~allied
    keep = z["open_pair"][:, 1] & z["open_pair"][:, 2] & valid
    for name, m in dict(impact=now.any(1), paired=valid, lost=broken, kept=keep).items():
        print(name, m.sum(), (repeat & m).sum(), (allied & m).sum(), (cost & m).sum(), flush=True)


def add(rows, d, z, q, task, scope, value, **detail):
    if len(q) == 0:
        return
    frame = d.iloc[z["r"][q]]
    w = np.full(len(q), 1 / len(q))
    stats = compare(frame, value, w) if frame["map"].nunique() > 1 and frame.event.nunique() > 1 else {}
    rows.append(
        dict(
            task=task,
            scope=scope,
            n=len(q),
            rounds=frame[["series", "demo", "round"]].drop_duplicates().shape[0],
            gain=value.mean(),
            **detail,
            **stats,
        )
    )


def outcomes_by_event(rows, d, z):
    now, later, gone = eligible(z)
    valid = later.any(1)
    r = z["r"]
    alive = valid
    kept = alive & z["open_pair"][:, 1] & z["open_pair"][:, 2]
    win = d.win.to_numpy()[r] == (z["j"] < 5)
    current = state(z, 2)
    base = np.zeros(len(r))
    base[alive] = fit(d, r[alive], dict(state=current[alive]), dict(win=win[alive]))["state"][:, 0]
    diff = win - base
    who = z["who"]
    ix = np.arange(len(r))
    switched = (who >= 0) & (who != z["j"])
    fresh = ~z["prior"][ix, 1, who.clip(min=0)]
    reply = switched & (z["direction"] == 1)
    cost = switched & ~reply
    original = who == z["j"]
    first = np.zeros(len(r), bool)
    first[np.unique(r, return_index=True)[1]] = True
    # Separate a clear change of opponent from the same participants
    # already trading damage throughout the half-second before this cut.
    for name, m in dict(all=alive, lost=gone, kept=kept, lost_first=gone & first).items():
        for status, select in dict(
            any=m,
            repeat=original,
            help=reply,
            cost=cost,
            help_new=reply & fresh,
            cost_new=cost & fresh,
            none=z["first"] > 160,
            tie=(who < 0) & (z["first"] <= 160),
        ).items():
            g = m & select
            if not g.any():
                continue
            add(
                rows,
                d,
                z,
                ix[g],
                "win_residual",
                name,
                diff[g],
                model=status,
                observed=win[g].mean(),
                expected=base[g].mean(),
                positive=win[g].sum(),
                switched=switched[g].sum(),
                helped=reply[g].sum(),
                cost=cost[g].sum(),
            )
    # Compare the chance that a helper is next to intervene after losing
    # vs keeping a line. Cluster all occurrences in a series together.

    groups = pd.factorize(d.series.to_numpy()[r])[0]
    n = groups.max() + 1
    bs = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=10000)

    def contrast(task, target, y, a, b):
        def avg(use):
            count = np.bincount(groups[use], minlength=n)
            total = np.bincount(groups[use], y[use], minlength=n)
            return (bs @ total) / (bs @ count)

        low, high = np.quantile(avg(a) - avg(b), [0.025, 0.975])
        rows.append(
            dict(
                task=task,
                scope=target,
                n=a.sum(),
                control_n=b.sum(),
                positive=y[a].sum() if y.dtype == bool else None,
                observed=y[a].mean(),
                base=y[b].mean(),
                gain=y[a].mean() - y[b].mean(),
                series_low=low,
                series_high=high,
            )
        )

    any_reply, any_cost = z["help_any"], z["cost_any"]
    any_switch = any_reply | any_cost
    assert not ((switched & valid) & ~any_switch.any(1)).any()
    for target, y in dict(
        switch=switched,
        help=reply,
        cost=cost,
        new_help=reply & fresh,
        repeat=original,
        all_exchanges=any_switch.any(1),
        all_helps=any_reply.any(1),
        all_costs=any_cost.any(1),
        any_new_help=(any_reply & ~z["prior"][:, 1]).any(1),
    ).items():
        contrast("risk_difference", target, y, gone, kept)
    contrast("win_difference", "raw", win, gone & reply, gone & cost)
    contrast("win_difference", "residual", diff, gone & reply, gone & cost)
    contrast("win_difference", "new_residual", diff, gone & reply & fresh, gone & cost & fresh)


def pick(score, q):
    order = np.lexsort((np.arange(len(q)), -score, q))
    return order[np.r_[True, np.diff(q[order]) != 0]]


def forecast(rows, d, z, h):
    now, later, broken = eligible(z)
    q, k = np.where(now if h == 1 else later)
    i = z["i"][q]
    j = z["j"][q]
    schema, peer = features(z, h, q, k)
    involved = z["who"][q] == k
    yes = z["direction"][q] == 1
    if h == 1:
        targets = dict(advance=involved & broken[q])
        schema = {name: schema[name] for name in ("motion", "wrong", "event")}
    else:
        targets = dict(
            replace=involved, help=involved & yes, cost=involved & ~yes, delayed=involved & (z["first"][q] >= 96)
        )
    pred = fit(d, z["r"][q], schema, targets)
    fresh = ~z["prior"][q, h - 1, k]
    gone = broken[q]
    distance = np.linalg.norm(z["x"][q, h, j, :3] - z["x"][q, h, k, :3], axis=1)
    for u, (task, y) in enumerate(targets.items()):
        scores = {name: p[:, u] for name, p in pred.items()}
        called = scores["event"]
        groups = (
            dict(all=q >= 0, substitute=i != peer)
            if h == 1
            else dict(
                all=q >= 0,
                lost=gone,
                lost_fresh=gone & fresh,
                lost_multi_foe=gone & (i != peer),
                kept=~gone & z["open_pair"][q, 1],
            )
        )
        for name, take in groups.items():
            x = called[take]
            outcome = y[take]
            error = (x - outcome) ** 2
            for ref, val in scores.items():
                if ref == "event":
                    continue
                base = (val[take] - outcome) ** 2
                add(
                    rows,
                    d,
                    z,
                    q[take],
                    task,
                    name,
                    base - error,
                    model="event",
                    ref=ref,
                    positive=outcome.sum(),
                    observed=outcome.mean(),
                    expected=x.mean(),
                    base=base.mean(),
                    brier=error.mean(),
                )
            if h == 2:
                current = (scores["current"][take] - outcome) ** 2
                stale = (scores["stale"][take] - outcome) ** 2
                add(
                    rows,
                    d,
                    z,
                    q[take],
                    task,
                    name,
                    stale - current,
                    model="current",
                    ref="stale",
                    positive=outcome.sum(),
                    observed=outcome.mean(),
                    expected=scores["current"][take].mean(),
                    base=stale.mean(),
                    brier=current.mean(),
                )
        # Report the best helper selected at each clock, then check how
        # often it matches in the subset with multiple choices and a hit.
        select = {name: pick(x, q) for name, x in dict(**scores, nearest=-distance).items()}
        key = select["event"]
        anchor = q[key]
        multi = np.bincount(q)[anchor] > 1
        switch = np.bincount(q, y)[anchor] > 0
        focus = np.ones(len(anchor), bool) if h == 1 else broken[anchor]
        for scope, sub in dict(multiple=multi & focus, conditional=multi & focus & switch).items():
            for name, idx in select.items():
                if name == "event":
                    continue
                choice = y[key[sub]]
                match = y[idx[sub]]
                value = choice.astype(float) - match
                add(
                    rows,
                    d,
                    z,
                    anchor[sub],
                    "pick_" + task,
                    scope,
                    value,
                    model="event",
                    ref=name,
                    positive=choice.sum(),
                    observed=choice.mean(),
                    base=match.mean(),
                    changed=(idx[sub] != key[sub]).sum(),
                    available=switch[sub].sum(),
                )
        use = key[focus]
        ranked = use[np.argsort(-called[use], kind="stable")]
        # Keep one top actor per injury. Fixed-budget and threshold views
        # answer different replay questions.
        for name, cut in {
            "100": ranked[:100],
            "p50": ranked[called[ranked] >= 0.5],
            "p25": ranked[called[ranked] >= 0.25],
        }.items():
            if not len(cut):
                continue
            correct = y[cut]
            add(
                rows,
                d,
                z,
                q[cut],
                "call_" + task,
                name,
                correct.astype(float) - called[cut],
                positive=correct.sum(),
                observed=correct.mean(),
                expected=called[cut].mean(),
                helped=(correct & yes[cut]).sum(),
                cost=(correct & ~yes[cut]).sum(),
                lead=(correct & (z["first"][q[cut]] - AGES[h] >= 64)).sum(),
                new_positive=(correct & fresh[cut]).sum(),
            )
        if task != "replace":
            continue

        # Forecast direction from the two dedicated held scores. The
        # participant is known only in the conditional diagnostic.
        def helpful(p):
            return p[:, 1] / np.maximum(p[:, 1] + p[:, 2], 1.0e-12)

        prob = helpful(pred["event"])
        selected = gone & involved
        res = (prob[selected] - yes[selected]) ** 2
        for name in ("motion", "wrong", "stale", "current"):
            old = (helpful(pred[name])[selected] - yes[selected]) ** 2
            add(
                rows,
                d,
                z,
                q[selected],
                "direction",
                "conditional",
                old - res,
                model="event",
                ref=name,
                positive=yes[selected].sum(),
                observed=yes[selected].mean(),
                expected=prob[selected].mean(),
                base=old.mean(),
                brier=res.mean(),
            )
        for name, cut in {"100": ranked[:100], "p50": ranked[called[ranked] >= 0.5]}.items():
            correct = y[cut] & ((prob[cut] >= 0.5) == yes[cut])
            confidence = called[cut] * np.maximum(prob[cut], 1 - prob[cut])
            add(
                rows,
                d,
                z,
                q[cut],
                "named",
                name,
                correct.astype(float) - confidence,
                positive=correct.sum(),
                observed=correct.mean(),
                expected=confidence.mean(),
                helped=(correct & yes[cut]).sum(),
                cost=(correct & ~yes[cut]).sum(),
                lead=(correct & (z["first"][q[cut]] >= 96)).sum(),
            )
        for name, event in dict(
            help=y & yes & fresh,
            cost=y & ~yes & fresh,
            miss=~y & (z["first"][q] > 160),
            early=y & yes & fresh & (z["first"][q] >= 96),
        ).items():
            test = ranked[event[ranked] & (np.bincount(q)[q[ranked]] > 1)]
            if not len(test):
                continue
            candidate = test[0]
            idx = q[candidate]
            r = z["r"][idx]
            view = z["angle"][idx, :, k[candidate], i[candidate]]
            sight = z["clear"][idx, :, k[candidate], i[candidate]]
            print(
                name,
                r,
                z["tick"][idx],
                d.iloc[r][["demo", "round"]].tolist(),
                "i,j,k",
                i[candidate],
                j[candidate],
                k[candidate],
                "picked",
                round(called[candidate], 4),
                "motion",
                round(scores["motion"][candidate], 4),
                "angles",
                view.round(1),
                "sight",
                sight.astype(int),
                "first",
                z["first"][idx],
                "who",
                z["who"][idx],
                "won",
                int(d.win.iloc[r] == (j[candidate] < 5)),
                flush=True,
            )


def main():
    d = development()[0]
    z = prepare(d)
    summaries(z)
    rows = []
    outcomes_by_event(rows, d, z)
    for h in (2, 1):
        forecast(rows, d, z, h)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "refugeally.csv", index=False, float_format="%.10g")
    print(
        out[(out.model == "event") & out.scope.isin(["lost", "all"])][
            ["task", "scope", "ref", "n", "positive", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
