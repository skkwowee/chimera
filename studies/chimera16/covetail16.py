"""Local casualty dependence on fixed five-second player and opposing-pair risks.

Connect each side's living players by a minimum spanning tree in XYZ, so
near teammates can share casualty risk without making all members of a
connected pack move together. For each link mix independent and shared
thresholds with strength alpha. Rebuild each team conditional on every
possible opposing casualty mask. Average the two update orders. This keeps
all ten individual risks and all 25 cross-team co-loss risks exactly fixed.

Estimate dependence by ridge regression on conditional residual products.
The nuisance logistic estimates use only outer training rows. Observed
opposing deaths are used to center in-sample training residuals and to
estimate how dependence varies with hypothetical opposing death masks.
Phase models counts and wipes. Branch adds whether the opponent posing
the largest minimum threat to both allies also dies. Proxy rotates that
opponent among live foes. Pooled aggregates exposures across the team.
At inference no actual future outcome is needed. Rival exposures use
cutoff aim, equipment, proximity and current or projected lines. Wrong
rotates exposure assignments among living allies within team. Cover is
a potential response, not evidence of intent, teamwork or awareness.
Gun trade and repeat diagnostics are retrospective only. Hot means the
minimum attack score from a common opponent is >=0.1, cross means the
same threshold on a two-link chain through a foe. Near is <500 units.
Given rates double-count jointly lost pairs over the total number of
losses across both slots. For trade and repeat tasks gain is the increase
in hit rate. First_late requires >=1 s lead to the first gun kill.

All preplant development clocks. Scores are summed categorical Briers
or roster log loss, equal clocks except the series/round weighted win.
Intervals resample series holding the fitted models fixed. Exploratory
after baytail. Splits overlap and do not constitute independent replications.
"""

import argparse

import numpy as np
import pandas as pd
from baytail16 import CROSS, FIVE, A, B, metrics
from baytail16 import path as previous
from braidtail16 import read
from cascadegrid16 import BACK
from commitjoint16 import fitlog
from firstrike16 import I, J
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from order16 import weights
from scipy.special import expit
from strandgrid16 import targets
from tidetail16 import intervals
from volleyfirst16 import folds
from volleygrid16 import read as gun
from weavegrid16 import BITS, CELL, SETS

SPLITS = ("strict", "maps", "teams", "extra")


def path(s):
    return OUT / f"covetail-{s}-local.npz"


def tree(dist, live):
    """Prim traversal. Dead slots are appended only after all live nodes."""
    n = len(dist)
    mat = np.zeros((n, 10, 10))
    mat[:, A, B] = mat[:, B, A] = dist
    mat = np.stack([mat[:, :5, :5], mat[:, 5:, 5:]], axis=1).reshape(-1, 5, 5)
    live = live.reshape(-1, 5)
    mat = np.where(live[:, :, None] & live[:, None, :], mat, 1e7)
    table = np.zeros((10, 10), int)
    table[A, B] = table[B, A] = np.arange(20)
    ix = np.arange(2 * n)
    order = live.argmax(1)[:, None]
    seen = np.zeros_like(live)
    parents = []
    links = []
    for _ in range(4):
        seen[ix, order[:, -1]] = True
        score = np.where(seen[:, None, :], np.inf, mat[ix[:, None], order])
        parent, child = np.divmod(score.reshape(2 * n, -1).argmin(1), 5)
        base = (ix % 2) * 5
        links.append(table[base + order[ix, parent], base + child])
        parents.append(parent)
        order = np.c_[order, child]
    return tuple(v.reshape(n, 2, -1) for v in [order, np.stack(parents, 1), np.stack(links, 1)])


def conditional(law, order, parents, alpha):
    n = len(law)
    den = law.sum(2, keepdims=True)
    target = law @ FIVE
    x = np.divide(target, den, out=np.zeros_like(target), where=den > 0).clip(0, 1)
    x = np.take_along_axis(x, order[:, None, :], 2)
    p = np.stack([1 - x[:, :, 0], x[:, :, 0]], 2)
    for j in range(1, 5):
        par = parents[:, j - 1]
        u = x[np.arange(n), :, par]
        v = x[:, :, j]
        weight = alpha[:, j - 1] if alpha.ndim == 3 else alpha[:, j - 1, None]
        d = (np.minimum(u, v) - u * v) * weight
        pos = v + d / u.clip(min=1e-30)
        neg = v - d / (1 - u).clip(min=1e-30)
        mask = (np.arange(1 << j) & (1 << par[:, None])) > 0
        chance = np.where(mask[:, None, :], pos[:, :, None], neg[:, :, None]).clip(0, 1)
        add = p * chance
        p = np.concatenate([p - add, add], 2)
    code = (BITS[:5][order] @ FIVE.T).astype(int)
    return np.take_along_axis(p, np.argsort(code)[:, None, :], 2) * den


def update(v, t, a):
    order, parents, links = t

    def one(q, side):
        strength = a[:, side] if a.ndim == 4 else np.take_along_axis(a, links[:, side], 1)
        return conditional(q, order[:, side], parents[:, side], strength)

    orig = v.reshape(-1, 32, 32)
    tc = one(one(orig, 0).transpose(0, 2, 1), 1).transpose(0, 2, 1)
    ct = one(one(orig.transpose(0, 2, 1), 1).transpose(0, 2, 1), 0)
    return 0.5 * (tc + ct).reshape(-1, 1024)


def exposure(x, lane, valid):
    return (
        valid
        * (0.25 + 0.75 * x[:, :, 16])
        * (0.15 + 0.85 * x[:, :, 2])
        * (0.35 * x[:, :, 0] + 0.40 * x[:, :, 9] + 0.25 * lane)
    )


def design(h, r, y):
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        x = f["state"]
        valid = f["valid"]
        lane = np.maximum(f["forward"][:, :, 0], f["side"][:, :, :2].max(2))
    live = h[r, -1, :, 5] > 0
    xyz = h[r, -1, :, :3]
    dist = np.linalg.norm(xyz[:, A] - xyz[:, B], axis=2)
    close = dist < 500
    base = np.stack(
        [
            np.ones_like(dist),
            close,
            dist < 250,
            np.exp(-dist / 650),
            np.exp(-dist / 1300),
            np.broadcast_to(A < 5, dist.shape),
            close * (A < 5),
        ],
        2,
    )
    view = x[:, :, 9]
    near = x[:, :, 0]
    attack = exposure(x, lane, valid)
    incoming = attack[:, BACK].reshape(-1, 10, 5)
    outgoing = attack.reshape(-1, 10, 5)
    sight = (valid * view)[:, BACK].reshape(-1, 10, 5)

    def links(u, v, s):
        ua, ub = u[:, A], u[:, B]
        va, vb = v[:, A], v[:, B]
        common = np.minimum(ua, ub).max(2)
        shared = ua.argmax(2) == ub.argmax(2)
        threat = np.maximum(ua, ub).max(2)
        both = (s[:, A] * s[:, B]).max(2)
        rivalry = np.stack([shared, common * 4, threat * 2, both, common * close * 4, shared * close], 2)
        cross = np.maximum(np.minimum(ua, vb), np.minimum(ub, va)).max(2)
        own = np.maximum(np.minimum(ua, va), np.minimum(ub, vb)).max(2)
        both_ready = np.minimum(va, vb).max(2)
        cover = np.stack(
            [
                4 * cross,
                4 * cross * close,
                4 * own,
                4 * both_ready,
                4 * np.minimum(cross, common),
                2 * np.maximum(va, vb).max(2),
            ],
            2,
        )
        return rivalry, cover

    threat, cover = links(incoming, outgoing, sight)
    peer = rotate(live)
    wrong = links(*(arr[np.arange(len(r))[:, None], peer] for arr in (incoming, outgoing, sight)))
    bank = dict(
        distance=base,
        threat=np.dstack([base, threat]),
        full=np.dstack([base, threat, cover]),
        wrong=np.dstack([base, *wrong]),
    )
    # Only this nuisance model sees training opponent outcomes.
    other = y[:, J].reshape(-1, 10, 5)
    own = x.reshape(-1, 10, 5, x.shape[2]).max(2)
    inp = [
        incoming.max(2),
        outgoing.max(2),
        incoming.sum(2),
        outgoing.sum(2),
        sight.max(2),
        sight.sum(2),
        (near * valid).reshape(-1, 10, 5).max(2),
        other.sum(2),
        (other * incoming).max(2),
        (other * outgoing).max(2),
    ]
    nuisance = np.dstack([own[:, :, [16, 18, 20, 22, 24, 26]], np.stack(inp, 2)]).astype(float)
    dominant = np.minimum(incoming[:, A], incoming[:, B]).argmax(2)
    foe = dominant + 5 * (A < 5)
    proxy = peer[np.arange(len(r))[:, None], foe] % 5
    # A permutation-invariant control for combat intensity.
    count = live.reshape(-1, 2, 5).sum(2)
    ally_count = count[:, A // 5]
    foe_count = count[:, 1 - A // 5]
    inv = np.stack([incoming.max(2), outgoing.max(2), sight.max(2)], 2).reshape(-1, 2, 5, 3)
    pooled = np.concatenate([inv.sum(2), inv.max(2), count[:, :, None] / 5], 2)[:, A // 5]
    bank["pooled"] = np.dstack([base, pooled, pooled * close[:, :, None]])
    branch = np.stack([close, foe_count, dominant, proxy, threat[:, :, 1], cover[:, :, 0], ally_count], 2)
    diag = dict(
        close=close, shared=threat[:, :, 0].astype(bool), hot=threat[:, :, 1] >= 0.4, cross=cover[:, :, 0] >= 0.4
    )
    return live, dist, bank, nuisance, diag, branch


def branches(data, count, pick):
    near, n, rival, proxy, hot, cover, ours = np.moveaxis(data, -1, 0)
    wipe = count == n
    phase = np.stack(
        [count >= 1, count >= 2, wipe, (count >= 1) * near, (count >= 2) * near, (count >= 1) * hot, ours / 5, n / 5],
        -1,
    )

    def chosen(v):
        return np.stack([v, v * near, v * hot, v * cover], -1)

    return phase, chosen(pick(rival.astype(int))), chosen(pick(proxy.astype(int)))


def refits(y, live, tree_pairs, bank, x, groups, use, branch):
    seen = np.zeros(len(y), int)
    models = ("phase", "branch", "proxy")
    tree_alpha = {name: np.zeros((*tree_pairs.shape, 32), dtype="f") for name in models}
    alpha = {k: np.zeros((len(y), 20)) for k in bank}
    # A fixed half-sample for the training regressions only.
    keep = np.random.default_rng(16).random(len(y)) < 0.5
    pairs = tree_pairs.reshape(len(y), 8)
    valid = live[:, A] & live[:, B]
    for k, (a, b) in enumerate(groups):
        assert not np.any(a & b)
        seen[b] += 1
        i = np.flatnonzero(a & keep)
        v = live[i]
        xx = x[i]
        learn = fitlog(xx[v], y[i][v], 0.2)
        p = expit(xx @ learn.coef_[0] + learn.intercept_[0]) * v
        residual = y[i] - p
        room = np.minimum(p[:, A], p[:, B]) - p[:, A] * p[:, B]
        target = residual[:, A] * residual[:, B]
        idx, link = np.where(valid[i][np.arange(len(i))[:, None], pairs[i]])
        jj = pairs[i][idx, link]
        truth = target[idx, jj]
        gap = room[idx, jj, None]
        reg = i[idx]
        for key in ("full", "wrong", "pooled"):
            data = bank[key][reg, jj] * gap
            mat = data.T @ data + np.eye(data.shape[1]) * 2
            rhs = data.T @ truth
            for name in [key, "distance", "threat"] if key == "full" else [key]:
                d = bank[name].shape[-1]
                beta = np.linalg.solve(mat[:d, :d], rhs[:d])
                alpha[name][b] = (bank[name][b] @ beta).clip(0, 0.8)
        # Estimate correlations conditional on the TRAINING opposing loss mask.
        base = bank["full"][reg, jj]
        other = y[reg[:, None], 5 * (A[jj, None] < 5) + np.arange(5)]
        fields = branches(branch[reg, jj], other.sum(1), lambda j, other=other: other[np.arange(len(other)), j])
        # Score all 32 hypothetical opposing masks, in fixed order.
        test = np.flatnonzero(b)[:, None, None]
        edge = tree_pairs[b]
        context = branch[test, edge][..., None, :]
        context = np.broadcast_to(context, (*edge.shape, 32, context.shape[-1]))
        cnt = np.broadcast_to(FIVE.sum(1), context.shape[:-1])
        forecast = branches(context, cnt, lambda j: FIVE[np.arange(32), j])
        for index, key in enumerate(models):
            data = np.column_stack([base, fields[0]] + ([fields[index]] if index else [])) * gap
            mat = data.T @ data + np.eye(data.shape[1]) * 2
            coef = np.linalg.solve(mat, data.T @ truth)
            ncol = base.shape[1]
            bound = (bank["full"][test, edge] @ coef[:ncol])[..., None] + forecast[0] @ coef[
                ncol : ncol + fields[0].shape[1]
            ]
            if index:
                bound += forecast[index] @ coef[-fields[index].shape[1] :]
            tree_alpha[key][b] = bound.clip(0, 0.8)
        if k % 30 == 0:
            print("refit", k, len(groups), flush=True)
    np.testing.assert_array_equal(seen, use.astype(int))
    return {k: v[use] for k, v in {**alpha, **tree_alpha}.items()}


def build(split):
    d, h = development()[:2]
    with np.load(OUT / "edgeboard-local.npz") as f:
        r = f["r"]
    y = targets()[r] > 0
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    live, dist, bank, x, diag, branch = design(h, r, y)
    t = tree(dist, live)
    a = refits(y, live, t[-1], bank, x, groups, use, branch)
    r, y, live = r[use], y[use], live[use]
    t = tuple(v[use] for v in t)
    a["fixed"] = 0.35 * (dist[use] < 500)
    z = read(split)
    np.testing.assert_array_equal(r, z["r"])
    p = np.load(OUT / f"braidrate-{split}-pressure-local.npy", mmap_mode="r")
    out = {}
    for start in range(0, len(r), 384):
        u = slice(start, start + 384)
        v = p[u]
        price = expit(z["base"][u][:, CELL] + z["price"][u] @ SETS.T)
        solo = v @ SETS
        opp = v @ CROSS
        for name, val in a.items():
            q = update(v, tuple(w[u] for w in t), val[u])
            assert q.min() >= -1e-10
            np.testing.assert_allclose(q.sum(1), 1, atol=1e-8)
            np.testing.assert_allclose(q @ SETS, solo, atol=1e-8)
            np.testing.assert_allclose(q @ CROSS, opp, atol=1e-8)
            choices = {name: q}
            if name == "branch":
                choices["blend"] = 0.5 * (q + v)
            if name == "full":
                choices["mix"] = 0.5 * (q + v)
            for model, prob in choices.items():
                loss, pred = metrics(y[u], live[u], price, prob)
                loss["win"] = (pred["win"] - d.win.to_numpy()[r[u]]) ** 2
                loss["pred_pair"] = pred["pair"]
                loss["pred_stack"] = pred["stack"]
                for task, w in loss.items():
                    out.setdefault(model + "__" + task, []).append(w.copy())
        if start % 7680 == 0:
            print(split, start, len(r), flush=True)
    np.savez(
        path(split),
        r=r,
        live=live,
        tree=t[-1],
        alpha=a["full"],
        **{k: v[use] for k, v in diag.items()},
        **{k: np.concatenate(v) for k, v in out.items()},
    )


def roles(g, r, z, frame):
    """Condition on actual first gun pair for a separate mechanism audit.

    Pick one living ally of the future first victim using cutoff cues,
    only where there are at least two. Neither first player nor the
    selected ally is used to build a roster forecast. Recover/punish
    refer only to the next untied gun kill inside the same five seconds.
    """
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        x = f["state"]
        valid = f["valid"]
        lane = np.maximum(f["forward"][:, :, 0], f["side"][:, :, :2].max(2))
    risk = exposure(x, lane, valid)
    first = g["k"]
    second = g["l"]
    foe, victim = I[first], J[first]
    row = np.arange(len(r))[:, None]
    live = z["live"]
    slot = np.arange(10)
    candidates = live & (slot != victim[:, None]) & (slot // 5 == victim[:, None] // 5)
    outbound = slot * 5 + foe[:, None] % 5
    inbound = foe[:, None] * 5 + slot % 5
    out = risk[row, outbound]
    inc = risk[row, inbound]
    near = x[row, outbound, 0]
    mask = (first >= 0) & (g["lead"] != g["time"]) & ~g["last"] & (candidates.sum(1) >= 2)
    peer = rotate(candidates)
    score = {"nearest": near, "exposed": inc, "ready": out, "wrong": np.take_along_axis(out, peer, 1)}
    rank = {name: np.where(candidates, val, -1).argmax(1) for name, val in score.items()}
    records = []
    for scope, keep in [("first", mask), ("first_late", mask & (g["lead"] >= 64))]:
        for metric, actual, slot_id in [
            ("trade", (second >= 0) & (J[second] == foe), I[second]),
            ("repeat", (second >= 0) & (I[second] == foe), J[second]),
        ]:
            success = {k: ((v == slot_id) & actual)[keep].astype(int) for k, v in rank.items()}
            for base, name in [("nearest", "ready"), ("nearest", "exposed"), ("wrong", "ready"), ("exposed", "ready")]:
                diff = success[name] - success[base]
                w = np.full(len(diff), 1 / len(diff))
                fields = intervals(frame.iloc[keep], w, diff[:, None])
                records.append(
                    dict(
                        split="strict",
                        scope=scope,
                        task=metric,
                        n=keep.sum(),
                        ref=base,
                        model=name,
                        positive=actual[keep].sum(),
                        hits=success[name].sum(),
                        baseline_hits=success[base].sum(),
                        base=success[base].mean(),
                        score=success[name].mean(),
                        gain=diff.mean(),
                        **{k: v[0] for k, v in fields.items()},
                    )
                )
    return records


def summary(d, split):
    with np.load(path(split)) as f:
        z = dict(f)
    r = z["r"]
    frame = d.iloc[r]
    keys = ("base", "local35", "mix35")
    with np.load(previous(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        z.update({k: f[k] for k in f.files if k.split("__")[0] in keys})
    contrasts = [
        ("base", m)
        for m in (
            "local35",
            "mix35",
            "fixed",
            "distance",
            "threat",
            "full",
            "pooled",
            "wrong",
            "mix",
            "phase",
            "branch",
            "proxy",
            "blend",
        )
    ] + [
        ("local35", "fixed"),
        ("local35", "distance"),
        ("distance", "threat"),
        ("distance", "full"),
        ("distance", "pooled"),
        ("threat", "full"),
        ("pooled", "full"),
        ("wrong", "full"),
        ("local35", "branch"),
        ("mix35", "mix"),
        ("mix35", "blend"),
        ("full", "phase"),
        ("phase", "branch"),
        ("proxy", "branch"),
    ]
    rows = []
    for tasks in [("roster", "count", "pairs", "nll", "margin", "co_loss", "three", "wipe"), ("win",)]:
        w = weights(frame) if tasks == ("win",) else np.full(len(r), 1 / len(r))
        which = [(a, b, task) for a, b in contrasts for task in tasks]
        old = np.column_stack([z[a + "__" + t] for a, b, t in which])
        new = np.column_stack([z[b + "__" + t] for a, b, t in which])
        diff = old - new
        fields = intervals(frame, w, diff)
        fields.update(base=w @ old, score=w @ new, gain=w @ diff)
        for i, (a, b, t) in enumerate(which):
            rows.append(
                dict(split=split, scope="all", n=len(r), task=t, ref=a, model=b, **{k: v[i] for k, v in fields.items()})
            )
    if split != "strict":
        return rows
    y = (targets()[r] > 0).astype(int)
    active = z["live"][:, A] & z["live"][:, B]
    both = y[:, A] * y[:, B]
    c, s, h, t = z["close"], z["shared"], z["hot"], z["cross"]
    p = np.load(OUT / f"braidrate-{split}-pressure-local.npy", mmap_mode="r") @ SETS
    single = p[:, A] + p[:, B]
    denom = y[:, A] + y[:, B]
    g = gun()
    np.testing.assert_array_equal(g["r"], r)
    rows.extend(roles(g, r, z, frame))
    k, l = g["k"], g["l"]
    # Retrospective mechanism audit. Only untied gun sequences.
    one = (k >= 0) & (g["lead"] != g["time"]) & ~g["last"]
    first = J[k, None]
    killer = I[k, None]
    chosen = (first == A) | (first == B)
    ally = np.where(first == A, B, A)
    second = (l >= 0)[:, None]
    trade = second & (I[l, None] == ally) & (J[l, None] == killer)
    repeat = second & (J[l, None] == ally) & (I[l, None] == killer)
    masks = dict(
        near=c,
        far=~c,
        near_same=c & s,
        near_diff=c & ~s,
        near_hot=c & h,
        near_cold=c & ~h,
        near_hot_cover=c & h & t,
        near_hot_open=c & h & ~t,
        near_cover=c & t,
        near_open=c & ~t,
        far_hot=~c & h,
        far_cold=~c & ~h,
    )
    for scope, mask in masks.items():
        use = active & mask
        first_pair = use & chosen & one[:, None]
        desc = dict(
            split=split,
            scope=scope,
            n=use.sum(),
            task="both_dead",
            positive=both[use].sum(),
            given_n=denom[use].sum(),
            observed=both[use].mean(),
            given=2 * both[use].sum() / denom[use].sum(),
            gun_n=first_pair.sum(),
            trade=trade[first_pair].sum(),
            repeat=repeat[first_pair].sum(),
        )
        for model in ("base", "local35", "distance", "threat", "full", "pooled", "wrong", "phase", "branch", "blend"):
            risk = z[model + "__pred_pair"][use]
            rows.append(
                dict(
                    **desc,
                    model=model,
                    forecast=risk.mean(),
                    given_pred=2 * risk.sum() / single[use].sum(),
                    score=np.mean((risk - both[use]) ** 2),
                )
            )
    # Calibration for a team losing two or more people, including wipes.
    actual = y.reshape(-1, 2, 5).sum(2).max(1) >= 2
    for model in ("base", "local35", "distance", "full", "phase", "branch", "blend"):
        p2 = z[model + "__pred_stack"]
        for low, high in [(0, 1.01), (0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)]:
            use = (p2 >= low) & (p2 < high)
            if use.any():
                rows.append(
                    dict(
                        split=split,
                        scope=f"{low:g}-{high:g}",
                        n=use.sum(),
                        task="co_loss_cal",
                        model=model,
                        observed=actual[use].mean(),
                        forecast=p2[use].mean(),
                        positive=actual[use].sum(),
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.split:
        build(args.split)
        return
    if not args.score:
        for split in SPLITS:
            build(split)
    d = development()[0]
    rows = [row for split in SPLITS for row in summary(d, split)]
    pd.DataFrame(rows).to_csv(OUT / "covetail.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
