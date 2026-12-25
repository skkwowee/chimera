"""Forecast eventual plant site and integrate plant probability. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldchain16 import paths
from worldemission16 import signals
from worldinertia16 import OFF, angles, hits
from worldmany16 import outcomes, race
from worldrays16 import rays
from worldsupportgate16 import support
from worldturngate16 import read


def main(evaluate=None, observe=None, chain=None):
    d, meta, r, g, u, s, v, rev, keep, _, _, x, _, ctx, _, _, _, opener = panel()
    t = core()
    n = len(g)
    ix = np.arange(n)
    old = t["x"][:, -1]
    now = read(d, t, 2)
    keep &= ((old[:, :, 5] > 0) == (now[:, :, 5] > 0)).all(1) & ~now[:, :, 13].any(1)
    mid = read(d, t, 1)
    assert OFF[-3] == -8
    prior = t["x"][:, -3]
    keep &= ~t["miss"][:, -3] & ((old[:, :, 5] > 0) == (mid[:, :, 5] > 0)).all(1)
    hurt = hits(d, r, t, u, s, v)
    dt = outcomes(d, r, t, u, s, v)
    assert (dt[keep[u]] > 16).all()

    def group(p):
        return np.bincount(u, p, minlength=n)

    stamp = np.full(n, 999)
    np.minimum.at(stamp, u, dt)
    first = (dt == stamp[u]) & (dt <= 128)
    first &= group(first)[u] == 1

    y = d.win.to_numpy()[r]
    ctx = np.c_[ctx, now[:, :, 5].reshape(n, 2, 5).sum(2) / 100]
    data = angles(old, now, mid, prior, u, s, v, rev, x, hurt)
    line, wall, _, ready = rays(d, r, t, old, mid, now, u, s, v)

    def add(z, visible):
        return np.c_[z, visible[:, 1:], visible[rev, 2], ready, visible[:, 2] * ready]

    dry = add(data["full"], wall)
    cue, avail = signals(d, t, r)
    keep &= avail
    designs = support(old, now, u, s, v, rev, wall, ready, cue, data["full"][:, -2], dry)
    i, j, role, second = paths(u, s, v, dt, first)
    edge = designs["context"]
    live = (old[:, :, 5] > 0).reshape(n, 2, 5).sum(2)
    assert (live > 0).all()
    left, right = live.T
    # Counts of T and CT victims in paths containing up to two unique kills.
    observed = np.c_[group((first | second) * (v < 5)), group((first | second) * (v >= 5))]
    thin = live.min(1) <= 2
    alive = old[:, :, 5] > 0
    peer = rotate(alive)
    # Unique casualty sets include the empty set and unordered victim pairs.
    sets = np.vstack(
        [
            np.zeros(10, bool),
            np.eye(10, dtype=bool),
            np.eye(10, dtype=bool)[np.triu_indices(10, 1)[0]] | np.eye(10, dtype=bool)[np.triu_indices(10, 1)[1]],
        ]
    )
    lookup = np.zeros((10, 10), int)
    a, b = np.triu_indices(10, 1)
    lookup[a, b] = lookup[b, a] = np.arange(11, len(sets))
    truth1 = group(first * (v + 1)).astype(int)
    truth2 = group(second * (v + 1)).astype(int)
    target = np.where(truth2 > 0, lookup[truth1 - 1, truth2 - 1], truth1)
    count = sets.reshape(len(sets), 2, 5).sum(2)
    np.testing.assert_array_equal(count[target], observed)
    context = np.c_[ctx, left == 1, right == 1, (left - right) / np.sqrt(left + right)]
    tleft = left[:, None] - count[:, 0]
    cleft = right[:, None] - count[:, 1]
    terminal = (cleft == 0).astype(float) - (tleft == 0)
    net = np.broadcast_to(count[:, 1] - count[:, 0], terminal.shape)
    scaled = (tleft - cleft) / np.sqrt((tleft + cleft).clip(min=1)) - (left - right)[:, None] / np.sqrt(left + right)[
        :, None
    ]
    base = np.stack([net, scaled, terminal], 2)
    # Anchor strength to the two bombsites at the observed pose, without future plant labels.
    from inletrole16 import routes
    from scipy.special import softmax

    distance, valid = routes(d.iloc[r], np.stack([old[:, :, :10], now[:, :, :10]], axis=1))
    dist = distance[:, 1]
    print("site nav", valid[keep, 1].mean(), flush=True)
    carrier = old[:, :, 15]

    def site(dead, flip=False):
        weight = np.exp(-dist / 850) * (alive & ~dead)[:, None, :]
        ts = weight[:, :, :5].sum(2)
        cs = weight[:, :, 5:].sum(2)
        if flip:
            cs = cs[:, ::-1]
        c4 = (weight * carrier[:, None, :]).sum(2)
        focus = softmax(3 * c4 + ts, axis=1)
        advantage = (ts - cs) / np.sqrt(1 + ts + cs)
        return np.c_[ts.max(1), cs.min(1), c4.max(1), (focus * advantage).sum(1), advantage.max(1)]

    block = np.stack([site(dead) for dead in sets], axis=1)
    fixed = np.broadcast_to(block[:, :1], block.shape)
    extra = np.concatenate([base, fixed, block - fixed], 2)
    with np.load(OUT / "breachgrid-local.npz") as f:
        loc = pd.Index(f["r"]).get_indexer(r)
        assert (loc >= 0).all()
        delay = f["delay"][loc] * 64 - t["lag"]
        zone = f["site"][loc]
    assert (delay[keep] > 16).all()
    planted = np.isfinite(delay)
    goal = (np.arange(2) == zone[:, None]) & planted[:, None]
    print("plants", goal[keep].sum(0), flush=True)
    # Predict both map-specific alternatives symmetrically, plus no plant.
    near = np.exp(-dist / 850) * alive[:, None, :]
    ts = near[:, :, :5]
    cs = near[:, :, 5:]
    access = np.stack([(near * carrier[:, None]).sum(2), ts.sum(2), cs.sum(2), ts.max(2), cs.max(2)], 2)
    static = np.concatenate([np.repeat(context[:, None], 2, 1), access, access[:, ::-1]], 2)
    past = t["x"][:, [2, 0], :, :10]
    previous, _ = routes(d.iloc[r], past)

    def motion(k, swap=False):
        delta = np.clip((previous[:, k] - dist) / (250 if k == 0 else 600), -1, 1)
        delta *= ~t["miss"][:, [2, 0][k], None, None]
        if swap:
            delta = np.take_along_axis(delta, peer[:, None, :], 2)
        z = delta * near
        return np.stack(
            [
                (z * carrier[:, None]).sum(2),
                z[:, :, :5].sum(2),
                z[:, :, 5:].sum(2),
                z[:, :, :5].max(2),
                z[:, :, 5:].max(2),
            ],
            2,
        )

    short = motion(0)
    long = motion(1)

    def augment(*x):
        return np.concatenate([static, *x], 2)

    choices = dict(
        static=static,
        short=augment(short),
        long=augment(long),
        move=augment(short, long),
        wrong=augment(motion(0, True), motion(1, True)),
        opposite=augment(short[:, ::-1], long[:, ::-1]),
    )

    # Evolving site access under each possible victim set, with positions fixed.
    def remaining(dead):
        weight = near * (~dead)[None, None, :]
        a = weight[:, :, :5]
        c = weight[:, :, 5:]
        return np.stack([(weight * carrier[:, None]).sum(2), a.sum(2), c.sum(2), a.max(2), c.max(2)], 2)

    diff = np.stack([remaining(dead) - access for dead in sets], axis=1)
    shifts = np.concatenate([diff, diff[:, :, ::-1]], axis=3)
    # Permute live casualty identities within each team at inference only.
    peer = np.where(alive, peer, np.arange(10))
    if observe is not None:
        observe(old, u, s, v, line, ready, peer)
    code = 2 ** np.arange(10)
    remap = pd.Index(sets @ code).get_indexer((code[peer] @ sets.T).ravel()).reshape(n, -1)
    assert (remap >= 0).all()
    assert (count[remap] == count[None]).all()
    print("plants inside combat horizon", sum(keep & (delay <= 128)), flush=True)
    train = first[i]
    h, grp = np.unique(i[train], return_inverse=True)
    rows = []
    alerts = []

    if chain is not None:
        score_chain = chain(
            d,
            r,
            old,
            now,
            u,
            s,
            v,
            rev,
            edge,
            wall,
            ready,
            data["full"][:, -2],
            dt,
            first,
            second,
            i,
            j,
            opener,
            lookup,
            sets,
        )
    ref = pd.read_csv(OUT / "worldlocalgate16.csv")
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, len(load_forecasts()[0]), split)
        tr, te = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(te.sum(0), use)
        assert not (tr & te).any()
        use = use & keep
        fold = te.argmax(0)
        w = (tr & keep) / np.bincount(g[keep], minlength=len(meta))[g].clip(min=1)
        p = race(edge, first, u, w, fold)
        coef = np.vstack(
            [fit(edge[j[train]], second[j[train]], grp, w[b : b + 6, u[h]], True, pen=32) for b in range(0, len(w), 6)]
        )
        second_rate = np.exp((edge * coef[fold[u]]).sum(1))[j]
        stop = p / (1 + np.bincount(i, second_rate, minlength=len(p)))
        joint = stop[i] * second_rate
        prob = np.zeros((n, len(sets)))
        prob[:, 0] = 1 - group(p)
        np.add.at(prob, (u, 1 + v), stop)
        np.add.at(prob, (u[i], lookup[v[i], v[j]]), joint)
        np.testing.assert_allclose(prob.sum(1), 1)
        assert not (prob[(tleft < 0) | (cleft < 0)] > 1e-9).any()

        def forecast(extra, prob=prob, w=w, fold=fold, labels=target):
            a = np.c_[context, extra[ix, labels]]
            b = fit(a, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            raw = (context * b[:, : context.shape[1]]).sum(1)
            pred = expit(raw[:, None] + (extra * b[:, None, context.shape[1] :]).sum(2))
            return (pred * prob).sum(1)

        forecast.training_weights = w
        winner = forecast(extra)
        design = np.c_[context, extra[ix, target], planted]
        b = fit(design, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
        k = context.shape[1]
        raw = (context * b[:, :k]).sum(1)[:, None] + (extra * b[:, None, k:-1]).sum(2)
        without = (prob * expit(raw)).sum(1)
        gain = (prob * (expit(raw + b[:, [-1]]) - expit(raw))).sum(1)
        scores = {}
        winners = {"site": ((winner - y) ** 2)[:, None]}
        for name, z in {**choices, "joint": static, "moving_joint": choices["move"], "counts": static}.items():
            conditional = name in ("joint", "moving_joint", "counts")
            if conditional:
                delta = np.broadcast_to(base[:, :, None, :], (*diff.shape[:3], 3))
                if name != "counts":
                    delta = np.concatenate([delta, shifts], 3)
                observed_design = np.concatenate([z, delta[ix, target]], axis=2)
                co = fit(observed_design.reshape(n * 2, -1), goal.ravel(), np.repeat(ix, 2), w, True, pen=32)[fold]
                cut = z.shape[2]
                eta = (z * co[:, None, :cut]).sum(2)
                rate = np.exp(eta[:, None, :] + np.einsum("npsk,nk->nps", delta, co[:, cut:]))
                by_path = rate / (1 + rate.sum(2, keepdims=True))
                est = (by_path * prob[:, :, None]).sum(1)
                assert (est.sum(1) <= 1 + 1e-9).all()
            else:
                est = race(z.reshape(n * 2, -1), goal.ravel(), np.repeat(ix, 2), w, fold).reshape(n, 2)
            err = est - goal
            scores[name] = np.c_[(err**2).sum(1) + err.sum(1) ** 2, err.sum(1) ** 2]
            q = est.sum(1)
            value = without + q * gain
            if conditional:
                step = expit(raw + b[:, [-1]]) - expit(raw)
                value = without + (prob * by_path.sum(2) * step).sum(1)
            winners[name] = ((value - y) ** 2)[:, None]
            if name == "joint":
                if chain is not None:
                    score_chain(
                        split,
                        meta,
                        g,
                        use,
                        w,
                        fold,
                        p,
                        second_rate,
                        prob,
                        target,
                        by_path,
                        goal,
                        y,
                        winner,
                        forecast,
                        extra,
                        context,
                        dist,
                    )
                if evaluate is not None:
                    evaluate(
                        split,
                        meta,
                        g,
                        r,
                        t["tick"] + 16,
                        use,
                        fold,
                        w,
                        context,
                        extra,
                        target,
                        prob,
                        by_path,
                        access,
                        diff,
                        goal,
                        delay - 16,
                        y,
                        winner,
                        value,
                        thin,
                    )
                shifted = by_path[ix[:, None], remap]
                alt_est = (shifted * prob[:, :, None]).sum(1) - goal
                scores["rotated"] = np.c_[(alt_est**2).sum(1) + alt_est.sum(1) ** 2, alt_est.sum(1) ** 2]
                alt_value = without + (prob * shifted.sum(2) * step).sum(1)
                winners["rotated"] = ((alt_value - y) ** 2)[:, None]
            if name == "move":
                reverse = est[:, ::-1]
                alt = reverse - goal
                scores["flip"] = np.c_[(alt**2).sum(1) + alt.sum(1) ** 2, alt.sum(1) ** 2]
            if name in ("move", "static", "joint", "counts"):
                for threshold in [0.5, 0.75]:
                    flag = use & (est.max(1) >= threshold)
                    hit = flag & goal[ix, est.argmax(1)]
                    alerts.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=threshold,
                            reads=use.sum(),
                            plants=planted[use].sum(),
                            alerts=sum(flag),
                            expected=est.max(1)[flag].sum(),
                            hits=sum(hit),
                            wrong_site=sum(flag & planted & ~hit),
                            no_plant=sum(flag & ~planted),
                            lead_s=np.median(delay[hit] - 16) / 64,
                        )
                    )
        tests = [("move", k) for k in choices if k != "move"]
        tests.extend(
            [
                ("joint", "rotated"),
                ("joint", "static"),
                ("joint", "counts"),
                ("counts", "static"),
                ("moving_joint", "joint"),
            ]
        )
        for scope, sel in [("all", use), ("deep", use & ~thin)]:
            compare(rows, meta, g, sel, 16, scope, split, scores, tests + [("move", "flip")], ["plant_site", "plant"])
            compare(
                rows,
                meta,
                g,
                sel,
                16,
                scope,
                split,
                winners,
                tests + [("move", "site"), ("static", "site"), ("joint", "site")],
                ["win"],
            )
        check = ref.query("split==@split and design=='site_vs_curve' and scope=='all'")
        cur = pd.DataFrame(rows).query("split==@split and scope=='all' and design=='move_vs_site'")
        np.testing.assert_allclose(check.one, cur.two, atol=1e-8)
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldrotategate16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldrotategate16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
