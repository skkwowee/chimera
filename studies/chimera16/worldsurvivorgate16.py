"""Value forecast victims by resources above their living team average. Development only."""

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

    sign = np.where(s < 5, 1.0, -1.0)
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
    live = old[:, :, 5] > 0
    peer = np.where(live, rotate(live), np.arange(10))
    assert (peer // 5 == np.arange(10) // 5).all()
    np.testing.assert_array_equal(np.sort(peer, axis=1), np.broadcast_to(np.arange(10), peer.shape))
    res = np.stack(
        [
            now[:, :, 5] / 100,
            now[:, :, 6] / 100,
            now[:, :, 7] / 4500,
            old[:, :, 19],
            (now[:, :, 8] > 0) & (now[:, :, 9] == 0),
            old[:, :, 15],
        ],
        axis=2,
    ).astype(float)
    totals = (res * live[:, :, None]).reshape(n, 2, 5, -1).sum(2)
    avg = totals / live.reshape(n, 2, 5).sum(2)[:, :, None]
    centered = res - np.repeat(avg, 5, axis=1)
    np.testing.assert_allclose((centered * live[:, :, None]).reshape(n, 2, 5, -1).sum(2), 0, atol=1e-9)
    resources = centered[u, v] * sign[:, None]
    observed = np.column_stack([group((first | second) * a) for a in resources.T])
    carrier = old[u, v, 15] > 0
    target = group((dt <= 128) * carrier)
    print("carrier loss", target[keep].sum(), "multiple", sum(old[keep, :, 15].sum(1) > 1), flush=True)
    assert (old[keep, :, 15].sum(1) <= 1).all() and not old[keep, 5:, 15].any()
    one = group(first * sign)
    two = one + group(second * sign)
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
        np.testing.assert_allclose(stop + np.bincount(i, joint, minlength=len(p)), p)
        null = 1 - group(p)
        # Collapse ordered paths with the same two victims for exact integration.
        pair = np.bincount(u[i] * 100 + v[i] * 10 + v[j], joint, minlength=n * 100).reshape(n, 10, 10)
        single = np.bincount(10 * u + v, stop, minlength=n * 10).reshape(n, 10)
        np.testing.assert_allclose(pair.sum((1, 2)) + single.sum(1) + null, 1)
        assert (pair[:, np.arange(10), np.arange(10)] == 0).all()
        forecasts = {}
        alt = ctx
        expanded = np.c_[ctx, totals[:, :, 1:5].reshape(n, -1)]
        for model, base, cols in [
            ("mask", alt, []),
            ("health", alt, [0, 1]),
            ("gear", alt, [2, 3, 4]),
            ("bomb", alt, [5]),
            ("all", alt, list(range(6))),
            ("rich", expanded, []),
            ("rich_all", expanded, list(range(6))),
        ]:
            features = np.c_[base, two, observed[:, cols]]
            b = fit(features, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            k = base.shape[1]
            raw = (base * b[:, :k]).sum(1)
            offset = b[:, k, None] * np.where(np.arange(10) < 5, -1, 1)
            delta = (centered[:, :, cols] * b[:, None, k + 1 :]).sum(2) * np.where(np.arange(10) < 5, -1, 1)
            options = {model: offset + delta}
            if cols:
                options[model + "_wrong"] = offset + delta[ix[:, None], peer]
                options[model + "_mean"] = offset
            for name, z in options.items():
                q = null * expit(raw) + (single * expit(raw[:, None] + z)).sum(1)
                q += (pair * expit(raw[:, None, None] + z[:, :, None] + z[:, None, :])).sum((1, 2))
                forecasts[name] = q
        tests = []
        for k in ["health", "gear", "bomb", "all", "rich_all"]:
            tests.extend([(k, "rich" if k == "rich_all" else "mask"), (k, k + "_wrong"), (k, k + "_mean")])
        tests.append(("rich", "mask"))
        compare(
            rows,
            meta,
            g,
            use,
            16,
            "all",
            split,
            {k: ((q - y) ** 2)[:, None] for k, q in forecasts.items()},
            tests,
            ["win"],
        )
        death = single + pair.sum(1) + pair.sum(2)
        assert death.max() <= 1 + 1e-8
        risk = (death * old[:, :, 15]).sum(1)
        mean = death[:, :5].sum(1) * old[:, :, 15].sum(1) / live[:, :5].sum(1)
        wrong = (death * old[ix[:, None], peer, 15]).sum(1)
        estimates = {}
        held = old[:, :, 15].sum(1) == 1
        lead = group((dt <= 128) * carrier * dt)
        base = group(p * carrier)
        for name, val in [("forecast", risk), ("wrong", wrong), ("mean", mean), ("first", base)]:
            estimates[name] = ((val - target) ** 2)[:, None]
            for cutoff in [0, 0.25, 0.5]:
                flag = use & held & (val >= cutoff)
                good = flag & (target > 0)
                alerts.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=cutoff,
                        windows=sum(use & held),
                        events=target[use].sum(),
                        alerts=flag.sum(),
                        expected=val[flag].sum(),
                        hits=good.sum(),
                        false=(flag & ~good).sum(),
                        lead_s=np.median(lead[good] - 16) / 64 if good.any() else np.nan,
                    )
                )
        compare(
            rows, meta, g, use, 16, "all", split, estimates, [("forecast", "wrong"), ("forecast", "mean")], ["carrier"]
        )
        compare(
            rows,
            meta,
            g,
            use & held,
            16,
            "held",
            split,
            estimates,
            [("forecast", "wrong"), ("forecast", "mean"), ("forecast", "first")],
            ["carrier"],
        )
        row = ref.query("split==@split and design=='mask_vs_first' and endpoint=='win'")
        last = pd.DataFrame(rows).query("split==@split and design=='all_vs_mask'")
        np.testing.assert_allclose(row.one, last.two, atol=1e-8)
        print(split, flush=True)
    pd.DataFrame(alerts).to_csv(OUT / "worldsurvivorgate16_alerts.csv", index=False, float_format="%.6f")
    pd.DataFrame(rows).to_csv(OUT / "worldsurvivorgate16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
