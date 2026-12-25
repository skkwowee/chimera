"""Does a projected last-player loss change round value? Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldchain16 import paths
from worldemission16 import signals
from worldinertia16 import OFF, angles, hits
from worldmany16 import outcomes, race
from worldrays16 import rays
from worldsupportgate16 import support
from worldturngate16 import read


def main():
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
    _, wall, _, ready = rays(d, r, t, old, mid, now, u, s, v)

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
    losses = np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]])
    observed = np.c_[group((first | second) * (v < 5)), group((first | second) * (v >= 5))]
    match = (observed[:, None, :] == losses).all(2)
    assert (match.sum(1) == 1).all()
    which = match.argmax(1)
    tleft = left[:, None] - losses[:, 0]
    cleft = right[:, None] - losses[:, 1]
    final = (cleft == 0).astype(float) - (tleft == 0)
    true = final[ix, which]
    thin = live.min(1) <= 2
    print("counts", np.bincount(which[keep]), "thin", sum(keep & thin), flush=True)
    with np.load(OUT / "breachgrid-local.npz") as f:
        loc = pd.Index(f["r"]).get_indexer(r)
        assert (loc >= 0).all()
        plant = f["delay"][loc] * 64 - t["lag"]
    stamp2 = group((first | second) * dt) - group(first * dt) * group(second)
    for side in [-1, 1]:
        sel = keep & (true == side)
        print(
            side,
            sel.sum(),
            y[sel].sum(),
            (plant[sel] <= stamp2[sel]).sum(),
            (t["remaining"][sel] == stamp2[sel]).sum(),
            flush=True,
        )
    train = first[i]
    h, grp = np.unique(i[train], return_inverse=True)
    rows = []
    alerts = []
    ref = pd.read_csv(OUT / "worldresponsegate16.csv")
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
        rate = np.exp((edge * coef[fold[u]]).sum(1))[j]
        stop = p / (1 + np.bincount(i, rate, minlength=len(p)))
        joint = stop[i] * rate

        def pathmass(a, b, joint=joint):
            return np.bincount(
                u[i],
                joint
                * ((v[i] < 5).astype(int) + (v[j] < 5).astype(int) == a)
                * ((v[i] >= 5).astype(int) + (v[j] >= 5).astype(int) == b),
                minlength=n,
            )

        prob = np.c_[
            1 - group(p), group(stop * (v < 5)), group(stop * (v >= 5)), pathmass(2, 0), pathmass(1, 1), pathmass(0, 2)
        ]
        np.testing.assert_allclose(prob.sum(1), 1)
        legal = (tleft >= 0) & (cleft >= 0) & ((tleft + cleft) > 0)
        assert not (prob[~legal] > 1e-9).any()
        net = np.broadcast_to(losses[:, 1] - losses[:, 0], prob.shape)
        first_index = (group(first * (v < 5)) + 2 * group(first * (v >= 5))).astype(int)

        def score(base, *extra, w=w, fold=fold, prob=prob, observed_index=which, pen=30):
            z = np.stack(extra, 2) if extra else np.zeros((*prob.shape, 1))
            a = np.c_[base, z[ix, observed_index]]
            b = fit(a, y * 0.998 + 0.001, ix, w, True, pen=pen)[fold]
            k = base.shape[1]
            return expit((base * b[:, :k]).sum(1)[:, None] + (z * b[:, None, k:]).sum(2))

        nonlinear = np.c_[ctx, left == 1, right == 1, (left - right) / np.sqrt(left + right)]
        scaled = (tleft - cleft) / np.sqrt((tleft + cleft).clip(min=1)) - (left - right)[:, None] / np.sqrt(
            left + right
        )[:, None]
        mask = score(ctx, net)
        heads = dict(
            direct=score(ctx),
            state=score(nonlinear),
            mask=mask,
            terminal=score(ctx, net, final),
            curve=score(nonlinear, net, scaled, final),
            state_net=score(nonlinear, net),
            hard=np.where(final == 0, mask, final > 0),
        )
        # A duplicate linear contrast checks whether ridge shrinkage explains the change.
        ratio = np.log(left / right)
        diff = left - right
        heads.update(
            linear=score(np.c_[ctx, diff], net),
            single=score(np.c_[ctx, left == 1, right == 1], net),
            sqrt=score(np.c_[ctx, diff / np.sqrt(left + right)], net),
            ratio=score(np.c_[ctx, ratio], net),
            curve_stop=np.broadcast_to(heads["curve"][:, 0:1], prob.shape),
        )
        # Keep the two-kill head unchanged, redistribute paths to stop after kill one.
        oneprob = np.c_[1 - group(p), group(p * (v < 5)), group(p * (v >= 5)), np.zeros((n, 3))]
        for reg in (5, 10, 60):
            heads[f"mask{reg}"] = score(ctx, net, pen=reg)
            heads[f"curve{reg}"] = score(nonlinear, net, scaled, final, pen=reg)
            heads[f"state{reg}"] = score(nonlinear, pen=reg)
        pred = {k: (prob * z).sum(1) for k, z in heads.items()}
        pred["curve_one"] = (oneprob * heads["curve"]).sum(1)
        pred["curve_first_fit"] = (oneprob * score(nonlinear, net, scaled, final, observed_index=first_index)).sum(1)
        err = {k: ((p0 - y) ** 2)[:, None] for k, p0 in pred.items()}
        tests = [
            ("terminal", "mask"),
            ("hard", "mask"),
            ("curve", "mask"),
            ("curve", "state_net"),
            ("state_net", "state"),
            ("terminal", "direct"),
        ]
        tests.extend([("curve", k) for k in ["state", "curve_one", "curve_first_fit", "curve_stop", "ratio"]])
        tests.extend([(k, "mask") for k in ["linear", "single", "sqrt", "ratio"]])
        tests.extend([("state_net", "linear"), ("ratio", "linear")])
        for reg in (5, 10, 60):
            tests.extend(
                [
                    (f"curve{reg}", f"mask{reg}"),
                    (f"curve{reg}", f"state{reg}"),
                    (f"curve{reg}", "curve"),
                    ("curve", f"mask{reg}"),
                ]
            )
        for scope, sel in [("all", use), ("thin", use & thin), ("deep", use & ~thin)]:
            compare(rows, meta, g, sel, 16, scope, split, err, tests, ["win"])
        baseline = ref.query("split==@split and design=='mask_vs_first' and endpoint=='win'")
        check = pd.DataFrame(rows).query("split==@split and scope=='all' and design=='terminal_vs_mask'")
        np.testing.assert_allclose(check.two, baseline.one, atol=1e-8)
        for side in [-1, 1]:
            risk = (prob * (final == side)).sum(1)
            for cutoff in [0, 0.25, 0.5]:
                flag = use & (risk >= cutoff)
                hit = flag & (true == side)
                alerts.append(
                    dict(
                        split=split,
                        side=side,
                        threshold=cutoff,
                        reads=sum(use),
                        events=sum(use & (true == side)),
                        alerts=sum(flag),
                        expected=risk[flag].sum(),
                        hits=sum(hit),
                        false=sum(flag & ~hit),
                        lead_s=np.median(stamp2[hit] - 16) / 64 if hit.any() else np.nan,
                    )
                )
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldlastgate16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldlastgate16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
