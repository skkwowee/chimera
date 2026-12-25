"""Development only. Potential C4 retrieval race under forecast casualties."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from inletrole16 import graph
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldmargin16 import main as run


def distances(meta, xyz, slots):
    out = np.zeros(xyz.shape[:2])
    for name, idx in meta.groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy" / "navs" / f"de_{name}.json")
        p = xyz[idx]
        i = np.arange(len(idx))
        slot = slots[idx]
        err, node = tree.query(p)
        line = np.linalg.norm(p - p[i, slot][:, None], axis=2)
        roots, inv = np.unique(node[i, slot], return_inverse=True)
        for j in range(0, len(roots), 64):
            mask = (inv >= j) & (inv < j + 64)
            route = dijkstra(adj.T, indices=roots[j : j + 64])[inv[mask, None] - j, node[mask]]
            valid = (err[mask] < 180) & (err[i, slot][mask, None] < 180) & np.isfinite(route)
            out[idx[mask]] = np.where(valid, np.maximum(line[mask], route), line[mask])
    return out


def main():
    rows = []
    calls = []
    cache = {}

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
        ix = np.arange(len(g))
        planted = goal.any(1)
        active = carrier & live
        valid = active.sum(1) == 1
        slots = active.argmax(1)
        peer = rotate(live)[ix, slots]
        assert (slots[valid] < 5).all()
        losses = {}
        budgets = {}

        def evaluate(name, est, win):
            err = est - goal
            losses[name] = np.c_[(err**2).sum(1) + err.sum(1) ** 2, err.sum(1) ** 2, (win - y) ** 2]
            conf = est.max(1)
            peaks = pd.Series(conf[use]).groupby(g[use]).max().sort_values(ascending=False).to_numpy()
            for cut in [0.65, 0.8]:
                budget = budgets.setdefault(cut, int((peaks >= cut).sum()))
                threshold = peaks[budget - 1]
                cand = np.flatnonzero(use & (conf >= threshold))
                seq = cand[np.argsort(tick[cand], kind="stable")]
                _, j = np.unique(g[seq], return_index=True)
                a = seq[j]
                assert len(a) == budget
                good = a[goal[a, est[a].argmax(1)]]
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        cut=cut,
                        threshold=threshold,
                        rounds=len(peaks),
                        plants=len(np.unique(g[use & planted])),
                        calls=len(a),
                        hits=len(good),
                        expected=conf[a].sum(),
                        errors=len(a) - len(good),
                        no_plant=(~planted[a]).sum(),
                        median_s=np.median(delay[good]),
                        five_s=(delay[good] >= 5).sum(),
                    )
                )

        def stage(z):
            return np.concatenate([np.broadcast_to(z[:, :1], z.shape), z - z[:, :1]], 2)

        delta = extra[:, :, :3]
        route = np.concatenate([parts.max(2), (parts * focus[:, :, :, None]).sum(2)], 2)
        z = np.concatenate([delta, stage(route)], 2)
        beta = fit(np.c_[context, z[ix, target]], planted, ix, w, True, pen=32)[fold]
        k = context.shape[1]
        chance = expit((context * beta[:, :k]).sum(1)[:, None] + np.einsum("npf,nf->np", z, beta[:, k:]))
        assign = (paths * prob[:, :, None]).sum(1)
        evaluate("assign", assign, winner)
        evaluate("chance", ((paths / paths.sum(2, keepdims=True)) * (prob * chance)[:, :, None]).sum(1), winner)

        def expand(z):
            return np.concatenate([z, z[:, :, ::-1]], 3)

        static = np.concatenate([np.repeat(context[:, None], 2, axis=1), expand(parts[:, :1])[:, 0]], 2)
        shifts = np.concatenate(
            [np.broadcast_to(delta[:, :, None], (*parts.shape[:3], 3)), expand(parts - parts[:, :1])], 3
        )

        def test(name, z):
            features = np.concatenate([shifts, np.broadcast_to(z[:, :, None], (*parts.shape[:3], z.shape[2]))], 3)
            x = np.concatenate([static, features[ix, target]], 2)
            co = fit(x.reshape(2 * len(g), -1), goal.ravel(), np.repeat(ix, 2), w, True, pen=32)[fold]
            cut = static.shape[2]
            odds = np.exp(
                (static * co[:, None, :cut]).sum(2)[:, None] + np.einsum("npsk,nk->nps", features, co[:, cut:])
            )
            est = ((odds / (1 + odds.sum(2, keepdims=True))) * prob[:, :, None]).sum(1)
            f = np.concatenate([extra, z], 2)
            b = fit(np.c_[context, f[ix, target]], y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            raw = (context * b[:, :k]).sum(1)[:, None] + np.einsum("npf,nf->np", f, b[:, k:])
            evaluate(name, est, (expit(raw) * prob).sum(1))

        print(split, valid[use].sum(), (valid & (peer != slots) & use).sum(), flush=True)
        for name, slot in [("race", slots), ("peer", peer)]:
            if name not in cache:
                dist = distances(d.iloc[r], now[:, :, :3], slot)
                data = []
                for dead in sets:
                    avail = live & ~dead
                    avail[ix, slot] = False
                    reach = np.exp(-dist / 650) * avail
                    t = reach[:, :5].max(1)
                    c = reach[:, 5:].max(1)
                    data.append(np.stack([t, c, t * c], 1) * valid[:, None])
                cache[name] = np.stack(data, 1)
            race = cache[name]
            drop = (sets[:, slot].T & valid[:, None])[:, :, None].astype(float)
            if name == "race":
                test("death", drop)
                test("static", np.concatenate([drop, np.broadcast_to(race[:, :1], race.shape)], 2))
                test("loss", np.concatenate([drop, drop * race], 2))
            test(name, np.concatenate([drop, stage(race), drop * race], 2))
        tests = [(k, "assign") for k in ["death", "static", "loss", "race", "peer"]] + [
            ("race", k) for k in ["death", "static", "loss", "peer"]
        ]
        compare(rows, meta, g, use, 16, "recovery", split, losses, tests, ["destination", "plant", "winner"])

    run(plant)
    pd.DataFrame(rows).to_csv(OUT / "worldretrieve16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldretrieve16_rounds.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
