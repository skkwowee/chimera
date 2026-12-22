"""Viburnum. How many quiet teammates might enter a fight? Development only.

Fixed primary: at fresh gun injury to a surviving teammate, at least
two living helpers with no personal discharge during ticks -31..0 and
no potential screen contact at impact. Compare independence vs direct
team prediction for any delayed entry. Each contributor must have no
shot, opposing firearm HP exchange or death at +1..63 and must fire or
exchange opposing firearm HP at +64..192 or earlier round end. Other
helpers may act early. No future states select calls.

Direct models use helper means and maxima. Ind multiplies the
probabilities of non-entry assuming independence. Gate first factors
individual entry into a clean first second and subsequent action. Common
mixes independent and fully correlated helper events, using one weight
fit by squared error on both any and multiple entry in nested series
folds. Formation varies that weight with spacing, head alignment, shared
cue proxies and group size. These are exploratory sensitivity tests.

Public casualty counts, friendly telemetry, screen estimates, estimated
report proximity and movement toward a friendly gaze point are replay
proxies. Actual hearing, sight and intent are unknown. Entry may involve
another fight. Strict additionally requires every eligible helper clean.
Calls take the first threshold crossing per round across both sides.
Bootstrap intervals resample series with held predictions fixed.
"""

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from cedarviewlink16 import conditional
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from valeview16 import assemble
from zephyrview16 import eye, gaze, unit


def norm(x):
    return np.linalg.norm(x, axis=-1)


def build(d):
    z = read()
    t, u, (x, forms) = assemble()
    quiet = t["quiet"] & ~t["seen"]
    m = np.bincount(t["e"], weights=quiet)
    use = quiet & (m[t["e"]] >= 2)
    t = {k: v[use] for k, v in t.items()}
    u = {k: v[use] for k, v in u.items()}
    x = x[use] / 2
    e = t["e"]
    episodes, a, g = np.unique(e, return_index=True, return_inverse=True)
    n = len(e)
    row = np.arange(n)
    with np.load(OUT / "valeview-events-local.npz") as f:
        index = f["r"] * 10000000 + f["tick"]
        code = t["r"] * 10000000 + t["tick"]
        # Simultaneous injuries require the victim too.
        order = np.argsort(index * 10 + f["j"])
        ids = order[np.searchsorted((index * 10 + f["j"])[order], code * 10 + t["j"])]
        for k in ("r", "tick", "j"):
            np.testing.assert_array_equal(t[k], f[k][ids])
        pulse = f["pulse"][ids, t["i"]]
        assert not f["counts"][ids, t["i"], 0].any()
    i = t["i"]
    j = t["j"]
    pose = z["x"][e, 5]
    past = z["x"][e, 1]
    live = pose[:, :, 5] > 0
    side = np.arange(10) // 5 == i[:, None] // 5
    dropped = (past[:, :, 5] > 0) & ~live
    ally = live & side
    own = pose[row, i]
    me = eye(own)
    victim = eye(pose[row, j])
    target = victim + 600 * gaze(pose[row, j])
    gap = norm(me - victim)
    motion = own[:, :3] - past[row, i, :3]
    arm = gaze(own)
    ready = t["ready"]
    direction = unit(target - me)

    def dot(x, y):
        return (x * y).sum(-1)

    att = dot(arm, direction)
    run = dot(motion, direction)
    rush = np.exp(-gap / 600)
    slot = row - a[g]
    assert slot.max() <= 3
    table = np.full((len(a), 4), -1)
    table[g, slot] = row
    ok = table >= 0
    assert (ok.sum(1) >= 2).all()
    peer = table[g, (slot + 1) % ok.sum(1)[g]]
    roster = np.c_[
        (dropped & side).sum(1),
        (dropped & ~side).sum(1),
        (ally * pose[:, :, 5]).sum(1) / 500,
        (ally * pose[:, :, 7]).sum(1) / 25000,
        (ally & (pose[:, :, 14] > 0)).sum(1),
        ((pose[:, :, 8] > 0) & ally).sum(1),
        ok.sum(1)[g],
        (live & ~side).sum(1),
        own[:, 14] > 0,
        past[row, i, 14] > 0,
        (own[:, 14] <= 0) & (past[row, i, 14] > 0),
        pose[row, j, 14] > 0,
        own[:, 13],
    ]

    def assign(s):
        fresh = s[:, :, :2].sum(2)
        return np.c_[
            fresh,
            s[:, :, 2:4].sum(2),
            fresh * ready[:, None],
            fresh * att[:, None],
            fresh * rush[:, None],
            fresh * run[:, None] / 125,
        ]

    drive = np.c_[
        att,
        run / 125,
        rush * att,
        att > 0.95,
        att > 0.8,
        run > 50,
        run < 0,
        norm(motion) / 125,
        abs(wrap(own[:, 3] - past[row, i, 3])) / 90,
    ]
    blocks = dict(
        roster=roster, drive=drive, now=assign(pulse), old=assign(np.roll(pulse, -4, 2)), wrong=assign(pulse[peer])
    )
    widths = {}
    start = x.shape[1]
    for name, w in blocks.items():
        widths[name] = np.arange(start, start + w.shape[1])
        start += w.shape[1]
    matrix = np.c_[x, np.column_stack(list(blocks.values())) / 2]
    base = np.r_[forms["move"], widths["roster"], widths["drive"]]
    specs = dict(
        base=base,
        team=np.r_[base, forms["team"][len(forms["move"]) :]],
        step=np.r_[forms["step"], widths["roster"], widths["drive"]],
    )
    for name in ["now", "old", "wrong"]:
        specs[name] = np.r_[specs["team"], widths[name]]
    for k in ["shot", "prior", "swap"]:
        specs[k] = np.r_[forms[k], widths["roster"], widths["drive"]]
    # Primary uses Vale's personal/friendly cue baseline plus movement
    # and current public roster changes. No names or hidden positions.
    delay = np.minimum.reduce([u[k] for k in ("lag", "fire", "outgoing")])
    quiet64 = np.minimum(delay, u["death"]) >= 64
    active = delay <= 192
    open_late = quiet64 & active
    survives = u["death"] > 192
    early = np.minimum(delay, u["death"]) < 64
    contact = np.minimum(u["lag"], u["outgoing"]) <= 192
    prior = np.minimum(u["lag"], u["death"])
    personal = dict(
        entry=open_late,
        damage=quiet64 & contact,
        safe=open_late & survives,
        loss=open_late & ~survives,
        gun=quiet64 & (u["fire"] < prior),
        deal=quiet64 & (u["outgoing"] < prior),
        returning=quiet64 & (u["answer"] < prior),
        caught=quiet64 & (u["lag"] < u["fire"]),
        early=early,
        clean=quiet64,
        active=active,
    )

    def spread(data):
        return data[table] & ok

    y = {k: spread(v).any(1) for k, v in personal.items()}
    fire = np.where(spread(open_late), delay[table], 999)
    waits = np.sort(fire, axis=1)
    count = spread(open_late).sum(1)
    alive = spread(open_late & survives).sum(1)
    y.update(
        multiple=count >= 2,
        solo=count == 1,
        together=(count >= 2) & (waits[:, 1] - waits[:, 0] <= 32),
        both=alive >= 2,
        strict=(count > 0) & ~y["early"],
        win=d.win.to_numpy()[t["r"][a]] == (i[a] < 5),
        remains=u["ally_dead"][a] > 192,
        first=waits[:, 0] < u["ally_dead"][a],
    )
    view = dict(
        a=a,
        g=g,
        ok=ok,
        table=table,
        waits=waits,
        n=ok.sum(1),
        count=count,
        e=episodes,
        r=t["r"][a],
        i=i,
        j=j[a],
        tick=t["tick"][a],
        pulse=pulse,
        flash=spread(t["flash"]).any(1),
        gap=gap,
        delay=delay,
        contact=np.minimum(u["lag"], u["outgoing"]),
        markers=target,
        mobile=norm(motion),
        heading=arm,
        now=me,
        rush=rush,
        ready=ready,
        aim=att,
        run=run,
        pre=past[row, i, :3],
        turn=drive[:, -1],
        ally_dead=u["ally_dead"][a],
        full=(t["team"][a] == 5) & (t["opp"][a] == 5),
    )
    return view, y, personal, matrix, specs


def pool(x, t):
    ok = t["ok"][:, :, None]
    v = x[t["table"]]
    return np.c_[(v * ok).sum(1) / ok.sum(1), np.where(ok, v, -np.inf).max(1)]


def predict(d, t, y, personal, x, specs):
    r = t["r"]
    ok = t["ok"]
    table = t["table"]
    g = t["g"]
    z = fit(d, r[g], x, np.column_stack(list(personal.values())), specs)
    forms = {name: np.r_[c, c + x.shape[1]] for name, c in specs.items()}
    tmat = pool(x, t)
    raw = fit(d, r, tmat, np.column_stack(list(y.values())), forms)
    p = {"direct_" + name: dict(zip(y, mat.T, strict=True)) for name, mat in raw.items()}
    q = {name: dict(zip(personal, mat.T, strict=True)) for name, mat in z.items()}

    def combine(name, values):
        pred = {}
        for k, a in values.items():
            marg = a[table] * ok
            pred[k] = 1 - (1 - marg).prod(1)
            if k in ["entry", "safe"]:
                one = (marg * np.stack([np.delete(1 - marg, j, axis=1).prod(1) for j in range(4)], axis=1)).sum(1)
                if k == "entry":
                    pred["solo"] = one
                pred["multiple" if k == "entry" else "both"] = (pred[k] - one).clip(0, 1)
        p[name] = pred

    for name, v in q.items():
        combine("ind_" + name, v)
    late = ["entry", "damage", "safe", "loss", "gun", "deal", "returning", "caught"]
    res = conditional(d, r[g], x, specs, np.column_stack([personal[k] for k in late]), personal["clean"], list(specs))
    for name, m in res.items():
        prob = dict(zip(late, (m * q[name]["clean"][:, None]).T, strict=True))
        q["gate_" + name] = prob
        combine("gate_" + name, prob)
    for name in specs:
        c = q[name]["clean"][table]
        e = q["gate_" + name]["entry"][table]
        p["gate_" + name]["strict"] = np.where(ok, c, 1).prod(1) - np.where(ok, c - e, 1).prod(1)
    return p, q


def assess(d, t, y, p, out):
    ci = bootstrap(d, t["r"])
    for task in ["entry", "damage", "safe", "loss", "gun", "deal", "returning", "caught", "multiple", "solo", "both"]:
        err = {name: (v[task] - y[task]) ** 2 for name, v in p.items()}
        for name, ref in [
            ("ind_step", "direct_step"),
            ("gate_step", "direct_step"),
            ("gate_step", "ind_step"),
            ("gate_step", "gate_base"),
            ("gate_step", "gate_team"),
            ("gate_now", "gate_wrong"),
            ("gate_now", "gate_old"),
            ("gate_now", "gate_step"),
            ("ind_step", "ind_base"),
        ]:
            out.append(
                dict(
                    test="fit",
                    task=task,
                    name=name,
                    ref=ref,
                    n=len(t["r"]),
                    events=y[task].sum(),
                    brier=err[name].mean(),
                    base=err[ref].mean(),
                    **ci(err[ref] - err[name]),
                )
            )


def first(t, score, mask):
    a = np.flatnonzero(mask)
    order = a[np.lexsort((t["j"][a], -score[a], t["tick"][a]))]
    return order[np.unique(t["r"][order], return_index=True)[1]]


def benchmark(d, t, x, specs, y, p):
    from exactbridge16 import partners
    from scipy.optimize import minimize
    from scipy.special import expit
    from sklearn.ensemble import HistGradientBoostingClassifier

    r = t["r"]
    label = y["entry"].astype(float)
    z = pool(x[:, specs["step"]], t)
    logit = np.zeros(len(r))
    tree = logit.copy()
    for tr, te in partners(d, r, 0, "both", True):

        def cost(w, a=z[tr], b=label[tr]):
            v = a @ w
            err = (np.logaddexp(0, v) - b * v).sum() + 2 * w[1:] @ w[1:]
            grad = a.T @ (expit(v) - b)
            grad[1:] += 4 * w[1:]
            return err, grad

        res = minimize(cost, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        assert res.success
        logit[te] = expit(z[te] @ res.x)
        model = HistGradientBoostingClassifier(
            max_iter=55,
            max_leaf_nodes=8,
            min_samples_leaf=45,
            learning_rate=0.09,
            l2_regularization=8,
            max_bins=32,
            early_stopping=False,
            random_state=16,
        )
        model.fit(z[tr], label[tr])
        tree[te] = model.predict_proba(z[te])[:, 1]
    p["tree"] = dict(entry=tree)
    p["logistic"] = dict(entry=logit)


def scope(d, t, y, p, out):
    r = t["r"]
    one = first(t, np.zeros(len(r)), r >= 0)
    rows = np.arange(len(r))
    for scope, eligible in dict(
        all=rows,
        first=one,
        full=np.flatnonzero(t["full"]),
        pair=np.flatnonzero(t["n"] == 2),
        four=np.flatnonzero(t["n"] == 4),
        flash=np.flatnonzero(t["flash"]),
        earlier=np.flatnonzero(~t["flash"]),
    ).items():
        ci = bootstrap(d, r[eligible])
        for task in ["entry", "strict", "safe", "damage", "multiple"]:
            actual = y[task][eligible]
            scores = {name: v[task][eligible] for name, v in p.items() if task in v}
            err = {name: (a - actual) ** 2 for name, a in scores.items()}
            for name, ref in [
                ("ind_step", "direct_step"),
                ("gate_step", "direct_step"),
                ("gate_step", "ind_step"),
                ("gate_step", "logistic"),
                ("gate_step", "tree"),
                ("gate_step", "gate_team"),
                ("gate_step", "gate_base"),
                ("gate_step", "gate_prior"),
                ("gate_step", "gate_swap"),
                ("gate_step", "gate_shot"),
                ("gate_shot", "gate_team"),
            ]:
                if name not in scores or ref not in scores:
                    continue
                if scope not in ["first", "all"] and (
                    task != "entry" or ref not in ["direct_step", "tree", "gate_team"]
                ):
                    continue
                if task not in ["strict", "entry"] and ref not in ["direct_step", "gate_team", "gate_shot"]:
                    continue
                out.append(
                    dict(
                        test="scope",
                        scope=scope,
                        task=task,
                        name=name,
                        ref=ref,
                        n=len(eligible),
                        events=actual.sum(),
                        rate=actual.mean(),
                        estimate=scores[name].mean(),
                        brier=err[name].mean(),
                        base=err[ref].mean(),
                        **ci(err[ref] - err[name]),
                    )
                )


def calls(d, t, y, p, q, personal, out):
    r = t["r"]
    candidate = np.where(t["ok"], q["gate_step"]["entry"][t["table"]], -np.inf)
    pick = t["table"][np.arange(len(r)), candidate.argmax(1)]
    for task, levels, models in [
        (
            "entry",
            [0.40, 0.50, 0.60, 0.70],
            ["direct_step", "ind_step", "gate_step", "tree", "logistic", "common", "formation", "calibrated"],
        ),
        ("strict", [0.30, 0.40, 0.50], ["direct_step", "gate_step"]),
        ("safe", [0.4, 0.5], ["direct_step", "gate_step"]),
        ("damage", [0.4, 0.5], ["direct_step", "gate_step"]),
        ("multiple", [0.15, 0.25, 0.35], ["gate_step", "common", "formation", "calibrated"]),
        ("both", [0.10, 0.15, 0.2], ["gate_step"]),
    ]:
        for name in models:
            scores = p[name][task]
            for level in levels:
                k = first(t, scores, scores >= level)
                if len(k) < 15:
                    continue
                hit = k[y[task][k]]
                links = t["table"][hit]
                times = t["contact"] if task == "damage" else t["delay"]
                label = personal[dict(strict="entry", multiple="entry", both="safe").get(task, task)]
                wait = np.sort(np.where(label[links] & t["ok"][hit], times[links], 999), axis=1)[
                    :, int(task in ["multiple", "both"])
                ]
                assert ((wait >= 64) & (wait <= 192)).all()
                out.append(
                    dict(
                        test="call",
                        task=task,
                        name=name,
                        cut=level,
                        n=len(k),
                        events=len(hit),
                        rate=len(hit) / len(k),
                        estimate=scores[k].mean(),
                        possible=np.unique(r[y[task]]).size,
                        rounds=np.unique(r).size,
                        lag=np.median(wait) / 64 if len(hit) else np.nan,
                        false=len(k) - len(hit),
                        first=y["first"][k].sum(),
                        missed_early=y["early"][k].sum(),
                        clean=y["strict"][k].sum(),
                        damage=y["damage"][k].sum(),
                        paid=y["deal"][k].sum(),
                        multi=y["multiple"][k].sum(),
                        safe=y["safe"][k].sum(),
                        actor=personal["entry"][pick[k]].sum(),
                        won=y["win"][k].mean(),
                        **bootstrap(d, r[k])(y[task][k] - scores[k]),
                    )
                )
                if name == "gate_step" and task == "entry" and level == 0.6:
                    for case in [y["multiple"] & y["strict"], ~y["entry"] & ~y["early"], y["entry"] & ~y["safe"]]:
                        v = k[case[k]]
                        if len(v):
                            z = v[scores[v].argmax()]
                            group = t["table"][z, t["ok"][z]]
                            print(
                                "example",
                                t["r"][z],
                                t["e"][z],
                                t["tick"][z],
                                t["j"][z],
                                scores[z],
                                t["i"][group],
                                t["delay"][group],
                                personal["safe"][group],
                                y["win"][z],
                            )


def dependence(d, t, y, personal, x, specs, p, q, out):
    from exactbridge16 import partners

    r = t["r"]
    g = t["g"]
    table = t["table"]
    ok = t["ok"]

    def aggregate(m):
        scores = m[table] * ok
        independent = 1 - (1 - scores).prod(1)
        solo = (scores * np.stack([np.delete(1 - scores, j, axis=1).prod(1) for j in range(4)], axis=1)).sum(1)
        common = np.sort(scores, axis=1)[:, ::-1]
        baseline = np.c_[independent, independent - solo]
        return baseline, common[:, :2] - baseline

    fixed, shift = aggregate(q["gate_step"]["entry"])
    np.testing.assert_allclose(fixed[:, 0], p["gate_step"]["entry"])
    np.testing.assert_allclose(fixed[:, 1], p["gate_step"]["multiple"], atol=1e-10)
    keys = ["entry", "multiple"]
    actual = np.column_stack([y[k] for k in keys])
    design = x[:, specs["step"]]
    series = pd.factorize(d.series.iloc[r])[0]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, codes = np.unique(demo, return_index=True, return_inverse=True)
    blocks = codes[g]
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0
    tasks = []
    for purpose, keep, weight in [("clean", np.ones(len(g), bool), 20), ("entry", personal["clean"], 30)]:
        rows = [np.flatnonzero((blocks == k) & keep) for k in range(len(ix))]
        gram = np.stack([design[m].T @ design[m] for m in rows])
        rhs = np.stack([design[m].T @ personal[purpose][m] for m in rows])
        tasks.append((gram, rhs, weight))
    gap = norm(t["now"][table[:, :, None]] - t["now"][table[:, None, :]])
    same = (t["heading"][table[:, :, None]] * t["heading"][table[:, None, :]]).sum(-1)
    valid = ok[:, :, None] & ok[:, None, :] & ~np.eye(4, dtype=bool)

    def pair(v):
        return np.where(valid, v, 0).sum((1, 2)) / valid.sum((1, 2))

    crowd = pair(np.exp(-gap / 500))
    noise = t["pulse"][:, :, :4].any(2)
    shared = (noise[table[:, :, None]] & noise[table[:, None, :]]).any(3)
    context = np.c_[np.ones(len(r)), crowd, pair(same), pair(shared), t["n"] / 4]
    pred = {k: np.zeros_like(fixed) for k in ["common", "formation", "calibrated"]}
    coeff = np.zeros(len(r))
    for tr, te in partners(d, r[ix], 0, "both", True):
        train = tr[codes]
        test = te[codes]
        inner = np.zeros(len(g))
        for k in range(3):
            use = tr & (series[ix] % 3 != k)
            hold = tr[blocks] & (series[g] % 3 == k)
            assert use.any() and not (use & te).any()
            inner[hold] = 1.0
            for gram, rhs, weight in tasks:
                beta = np.linalg.solve(gram[use].sum(0) + penalty * weight, rhs[use].sum(0))
                inner[hold] *= (design[hold] @ beta).clip(0, 1)
        values, move = aggregate(inner)
        delta = actual[train] - values[train]
        v = move[train]
        lam = ((v * delta).sum() / np.square(v).sum()).clip(0, 1)
        coeff[test] = lam
        pred["common"][test] = fixed[test] + lam * shift[test]
        # Common component weight modulated by formation and sound.
        lhs = (context[train, None] * v[:, :, None]).reshape(-1, context.shape[1])
        reg = np.diag([0.0, 1.0, 1.0, 1.0, 1.0])
        beta = np.linalg.solve(lhs.T @ lhs + reg, lhs.T @ delta.ravel())
        scale = (context[test] @ beta).clip(0, 1)
        pred["formation"][test] = fixed[test] + scale[:, None] * shift[test]
        # Alternative affine recalibration, fit separately per target.
        for k in range(2):
            b = np.polyfit(values[train, k], actual[train, k], 1)
            pred["calibrated"][test, k] = np.polyval(b, fixed[test, k]).clip(0, 1)
    for name, v in pred.items():
        p[name] = dict(zip(keys, v.T, strict=True))
    k = first(t, np.zeros(len(r)), r >= 0)
    for scope, m in dict(
        all=np.arange(len(r)),
        first=k,
        packed=np.flatnonzero(crowd > 0.35),
        spread=np.flatnonzero(crowd <= 0.35),
        four=np.flatnonzero(t["n"] == 4),
    ).items():
        ci = bootstrap(d, r[m])
        for task in keys:
            truth = y[task][m]
            err = {key: (scores[task][m] - truth) ** 2 for key, scores in p.items() if task in scores}
            for name, ref in [
                ("common", "gate_step"),
                ("formation", "common"),
                ("formation", "gate_step"),
                ("common", "calibrated"),
                ("formation", "calibrated"),
                ("common", "direct_step"),
                ("common", "tree"),
            ]:
                if ref not in err:
                    continue
                out.append(
                    dict(
                        test="joint",
                        scope=scope,
                        task=task,
                        name=name,
                        ref=ref,
                        n=len(m),
                        events=truth.sum(),
                        brier=err[name].mean(),
                        base=err[ref].mean(),
                        estimate=p[name][task][m].mean(),
                        rate=truth.mean(),
                        mix=coeff[m].mean(),
                        **ci(err[ref] - err[name]),
                    )
                )


def run():
    d = development()[0]
    t, y, personal, x, specs = build(d)
    p, q = predict(d, t, y, personal, x, specs)
    out = []
    assess(d, t, y, p, out)
    benchmark(d, t, x, specs, y, p)
    scope(d, t, y, p, out)
    dependence(d, t, y, personal, x, specs, p, q, out)
    calls(d, t, y, p, q, personal, out)
    pd.DataFrame(out).to_csv(OUT / "viburnumview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
