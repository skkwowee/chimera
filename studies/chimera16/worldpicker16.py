"""Which attacker next picks up the bomb? Development only."""

import numpy as np
import pandas as pd
from deltarole16 import OFF
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit
from worldground16 import events
from worldmargin16 import main as run


def labels(d, r, tick, e):
    picked = np.zeros((len(r), 5), bool)
    for (series, demo), ids in d.iloc[r].groupby(["series", "demo"]).indices.items():
        key = f"{series}_{demo}"
        with np.load(OUT / "smokecenters_local" / (key + ".npz")) as f:
            starts = f["rounds"][:, 0]
        log = np.load(OUT / "forkdrops_local" / (key + ".npy"))
        for i in ids[e[ids, 9] > 0]:
            rnd = d.iloc[r[i]]["round"]
            drop = tick[i] + 16 - int(64 * e[i, 1]) - starts[rnd - 1]
            after = int(64 * (e[i, 1] + e[i, 9]))
            match = log[(log[:, 0] == rnd) & (log[:, 1] == drop) & (log[:, 4] == after)]
            if len(match) == 1 and 0 <= match[0, 5] < 5:
                picked[i, match[0, 5]] = True
    return picked


def inputs(t, d, r, tick, live, now, context, use, g):
    e = events(d, r, tick)
    picked = labels(d, r, tick, e)
    wait = e[:, 9]
    np.testing.assert_array_equal(picked.any(1), wait > 0)
    assert not (picked & ~live[:, :5]).any()
    known = e[:, 5] > 0
    mask = use & known
    ix = np.arange(len(g))
    a, b = np.where(live[:, :5])
    pos = now[:, :, :3]
    point = e[:, None, 2:5]
    gap = point - pos
    dist = np.linalg.norm(gap, axis=2)
    reach = np.exp(-dist / 600) * live
    old = t["x"][:, -1, :, :3]
    pre = old - t["x"][:, -4, :, :3]
    post = pos - old
    peer = rotate(live)

    def move(velocity):
        speed = np.linalg.norm(velocity, axis=2)
        closing = (velocity * gap).sum(2) / dist.clip(1)
        return np.stack([speed / 65, closing / 65, closing / speed.clip(1), reach * closing / 65], 2).clip(-1, 1)

    state = np.c_[context, np.log1p(e[:, 1]), reach[:, :5].sum(1), reach[:, 5:].max(1), reach[:, 5:].sum(1)]
    hp = now[:, :5, 5] / 100
    base = np.c_[state[a], reach[a, b], np.exp(-dist[a, b] / 140), hp[a, b]]
    before = np.c_[base, move(pre)[a, b]]
    full = np.c_[before, move(post)[a, b]]
    swap = np.c_[before, move(post[ix[:, None], peer])[a, b]]
    z = np.c_[state, (reach[:, :5] * move(post)[:, :5, 1]).sum(1)]
    return e, picked, wait, known, mask, ix, a, b, gap, reach, peer, hp, base, before, full, swap, z


def main():
    rows = []
    calls = []
    t = core()
    assert OFF[-4] == -16 and not t["miss"][:, -4].any()

    def plant(
        split,
        meta,
        g,
        use,
        w,
        fold,
        prob,
        target,
        goal,
        y,
        winner,
        context,
        extra,
        paths,
        parts,
        focus,
        delay,
        tick,
        sets,
        live,
        carrier,
        now,
        u,
        s,
        v,
        wall,
        ready,
        aim,
        d,
        r,
    ):
        e, picked, wait, known, mask, ix, a, b, gap, reach, peer, hp, base, before, full, swap, z = inputs(
            t, d, r, tick, live, now, context, use, g
        )
        odds = {}
        losses = {}
        prices = {"site": ((winner - y) ** 2)[:, None]}
        # A pickup can precede the retriever's death. Do not mask those paths.
        for name, x in [
            ("near", base),
            ("prior", before),
            ("move", full),
            ("swap", swap),
            ("counts", full),
            ("peer", full),
            ("survival", full),
        ]:
            train = x
            if name in ("counts", "peer", "survival"):
                slot = peer[a, b] if name == "peer" else b
                train = np.c_[x, extra[a, target[a], :3]]
                if name != "counts":
                    train = np.c_[train, sets[target[a], slot]]
            co = fit(train, picked[a, b], a, w * known, True, pen=24)[fold]
            k = x.shape[1]
            eta = (x * co[a, :k]).sum(1)[:, None]
            if name in ("counts", "peer", "survival"):
                eta = eta + np.einsum("npf,nf->np", extra[a, :, :3], co[a, k : k + 3])
                if name != "counts":
                    eta = eta + sets[:, slot].T * co[a, -1, None]
            rates = np.zeros((*prob.shape, 5))
            rates[a, :, b] = np.exp(eta)
            paths_q = rates / (1 + rates.sum(2, keepdims=True))
            if name in ("move", "survival"):
                odds[name] = paths_q
            q = (paths_q * prob[:, :, None]).sum(1)
            assert np.isfinite(q).all() and (q.sum(1) <= 1 + 1e-8).all()
            err = q - picked
            losses[name] = np.c_[(err**2).sum(1) + err.sum(1) ** 2, err.sum(1) ** 2]
            for cutoff in [0.35, 0.5, 0.7]:
                a0 = np.flatnonzero(mask & (q.max(1) >= cutoff))
                seq = a0[np.argsort(tick[a0], kind="stable")]
                _, j = np.unique(g[seq], return_index=True)
                sel = seq[j]
                good = sel[picked[sel, q[sel].argmax(1)]]
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=cutoff,
                        rounds=len(np.unique(g[mask])),
                        calls=len(sel),
                        expected=q[sel].max(1).sum(),
                        hits=len(good),
                        errors=len(sel) - len(good),
                        wrong_player=(wait[sel] > 0).sum() - len(good),
                        median_s=np.median(wait[good]) if len(good) else np.nan,
                        one_s=(wait[good] >= 1).sum(),
                    )
                )
        # Matched outcome model, with or without a pickup and picker attributes.
        features = np.concatenate([context, known[:, None] * z[:, context.shape[1] :]], 1)
        k = features.shape[1]
        design = np.c_[features, extra[ix, target]]
        j = design.shape[1]
        attrs = np.stack([np.ones_like(hp), hp, reach[:, :5]], 2)
        observed = np.einsum("ni,nif->nf", picked, attrs) * known[:, None]
        for name in ["direct", "move", "survival"]:
            x = design if name == "direct" else np.c_[design, observed]
            co = fit(x, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            eta = (features * co[:, :k]).sum(1)[:, None] + np.einsum("npf,nf->np", extra, co[:, k:j])
            value = expit(eta)
            if name != "direct":
                shift = np.einsum("nif,nf->ni", attrs, co[:, j:])
                gain = expit(eta[:, :, None] + shift[:, None]) - value[:, :, None]
                value += known[:, None] * (gain * odds[name]).sum(2)
            prices[name] = (((value * prob).sum(1) - y) ** 2)[:, None]
        tests = [
            ("prior", "near"),
            ("move", "prior"),
            ("move", "swap"),
            ("survival", "move"),
            ("survival", "near"),
            ("survival", "counts"),
            ("survival", "peer"),
        ]
        compare(rows, meta, g, mask, 16, "ground", split, losses, tests, ["retriever", "pickup"])
        for scope, eligible in [("ground", mask), ("all", use)]:
            compare(
                rows,
                meta,
                g,
                eligible,
                16,
                scope,
                split,
                prices,
                [("survival", "move"), ("survival", "direct"), ("survival", "site"), ("direct", "site")],
                ["winner"],
            )
        print(split, mask.sum(), picked[mask].sum(), flush=True)

    run(plant)
    pd.DataFrame(rows).to_csv(OUT / "worldpicker16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldpicker16_calls.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
