"""Route margins and distinct defender assignments after forecast casualties. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from worldbroad16 import OUT, compare, core, fit
from worldrotategate16 import main as run


def main(plant=None, study=None, prefix="worldmargin16"):
    rows = []
    calls = []
    rounds = []

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        n = len(r)
        ix = np.arange(n)
        live = old[:, :, 5] > 0
        carrier = old[:, :, 15] > 0
        with np.load(OUT / "breachgrid-local.npz") as f:
            idx = pd.Index(f["r"]).get_indexer(r)
            assert (idx >= 0).all()
            delay = f["delay"][idx] - (core()["lag"] + 16) / 64
        cache = {}
        tick = core()["tick"]

        def prepare(dist):
            for dead in sets:
                alive = live & ~dead
                routes = np.where(alive[:, None, :], dist, 10000.0)
                t = np.sort(routes[:, :, :5], axis=2)
                c = np.sort(routes[:, :, 5:], axis=2)
                bomb = np.where(carrier[:, None, :] & alive[:, None, :], dist, 10000.0).min(2)
                bomb = np.where(bomb >= 10000, t[:, :, 0], bomb)
                strength = np.exp(-routes / 850) * (alive[:, None, :])
                access = np.stack(
                    [
                        (strength * carrier[:, None, :]).sum(2),
                        strength[:, :, :5].sum(2),
                        strength[:, :, 5:].sum(2),
                        strength[:, :, :5].max(2),
                        strength[:, :, 5:].max(2),
                    ],
                    2,
                )

                def pressure(z):
                    return np.tanh(z / 850)

                margins = np.stack(
                    [
                        pressure(c[:, :, 0] - bomb),
                        pressure(c[:, :, 1] - bomb),
                        pressure(c[:, :, 0] - t[:, :, 0]),
                        pressure(c[:, :, 1] - t[:, :, 1]),
                    ],
                    2,
                )
                focus = softmax(3 * access[:, :, 0] + access[:, :, 1], axis=1)
                # Reduce the other site's coverage if this site's strongest anchor is committed.
                reach = expit((bomb[:, :, None] - routes[:, :, 5:]) / 450) * alive[:, None, 5:]
                mask = alive[:, 5:]
                peer = np.broadcast_to(np.arange(5), mask.shape).copy()
                for step in range(4, 0, -1):
                    other = (np.arange(5) + step) % 5
                    peer = np.where(mask & mask[:, other], other, peer)
                swapped = reach.copy()
                swapped[:, 1] = np.take_along_axis(reach[:, 1], peer, axis=1)
                np.testing.assert_allclose(np.sort(reach, axis=2), np.sort(swapped, axis=2))

                def assignment(z):
                    # Penalize the loss from requiring two different defenders, allowing an empty site.
                    best = z.max(2)
                    joint = z[:, 0, :, None] + z[:, 1, None, :]
                    joint[:, np.arange(5), np.arange(5)] = 0
                    distinct = joint.max((1, 2))
                    gap = np.maximum(0, best.sum(1) - distinct)
                    anchors = z.argmax(2)
                    opp = np.take_along_axis(z[:, ::-1], anchors[:, :, None], axis=2)[:, :, 0]
                    return np.stack([np.repeat(gap[:, None], 2, axis=1), np.where(best > 0, opp, 0)], 2)

                for key, z in [
                    ("access", access),
                    ("margin", margins),
                    ("assign", assignment(reach)),
                    ("swap", assignment(swapped)),
                    ("focus", focus),
                ]:
                    cache.setdefault(key, []).append(z)
            for key in cache:
                cache[key] = np.stack(cache[key], axis=1)

        def score(
            split,
            meta,
            g,
            use,
            w,
            fold,
            p,
            rate,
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
        ):
            if not cache:
                prepare(dist)
            focus = cache["focus"]
            base = extra[:, :, :3]
            results = {}

            def expand(z):
                return np.concatenate([z, z[:, :, ::-1]], 3)

            def blocks(z):
                return np.concatenate([(z * focus[:, :, :, None]).sum(2), z.max(2)], 2)

            acc = cache["access"]
            m = cache["margin"]

            def evaluate(name, z=None, fixed=False):
                parts = acc
                win = winner
                if z is not None:
                    features = blocks(z)
                    if fixed:
                        features = np.broadcast_to(features[:, :1], features.shape)
                        z = np.broadcast_to(z[:, :1], z.shape)
                    add = np.concatenate(
                        [np.broadcast_to(features[:, :1], features.shape), features - features[:, :1]], 2
                    )
                    win = forecast(np.concatenate([extra, add], 2))
                    parts = np.concatenate([acc, z], 3)
                static = np.concatenate([np.repeat(context[:, None], 2, axis=1), expand(parts[:, :1])[:, 0]], 2)
                delta = np.concatenate(
                    [np.broadcast_to(base[:, :, None], (*parts.shape[:3], 3)), expand(parts - parts[:, :1])], 3
                )
                x = np.concatenate([static, delta[ix, target]], 2)
                co = fit(x.reshape(n * 2, -1), goal.ravel(), np.repeat(ix, 2), w, True, pen=32)[fold]
                cut = static.shape[2]
                eta = (static * co[:, None, :cut]).sum(2)
                odds = np.exp(eta[:, None, :] + np.einsum("npsk,nk->nps", delta, co[:, cut:]))
                paths = odds / (1 + odds.sum(2, keepdims=True))
                if plant is not None:
                    return plant(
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
                    )
                if name == "site":
                    np.testing.assert_allclose(paths, by_path, atol=1e-7)
                est = (paths * prob[:, :, None]).sum(1)
                err = est - goal
                results[name] = np.c_[(err**2).sum(1) + err.sum(1) ** 2, err.sum(1) ** 2, (win - y) ** 2]
                for cutoff in [0.5, 0.65, 0.8]:
                    flag = use & (est.max(1) >= cutoff)
                    good = flag & goal[ix, est.argmax(1)]
                    cand = np.flatnonzero(flag)
                    seq = cand[np.argsort(tick[cand], kind="stable")]
                    _, first_ix = np.unique(g[seq], return_index=True)
                    selected = seq[first_ix]
                    ok = selected[good[selected]]
                    rounds.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=cutoff,
                            rounds=len(np.unique(g[use])),
                            plants=len(np.unique(g[use & goal.any(1)])),
                            calls=len(selected),
                            expected=est.max(1)[selected].sum(),
                            hits=len(ok),
                            errors=len(selected) - len(ok),
                            unplanted=(~goal[selected].any(1)).sum(),
                            median_s=np.median(delay[ok]) if len(ok) else np.nan,
                            five_s=(delay[ok] >= 5).sum(),
                        )
                    )
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=cutoff,
                            reads=use.sum(),
                            plants=goal[use].sum(),
                            calls=flag.sum(),
                            expected=est.max(1)[flag].sum(),
                            hits=good.sum(),
                            errors=(flag & ~good).sum(),
                            median_s=np.median(delay[good]) if good.any() else np.nan,
                            five_s=(good & (delay >= 5)).sum(),
                        )
                    )

            if plant is not None:
                return evaluate("assign", np.concatenate([m, cache["assign"]], 3))
            evaluate("site")
            if study is not None:
                assign = np.concatenate([m, cache["assign"]], 3)
                evaluate("assign", assign)
                tests, contested = study(evaluate, assign, dist, live, carrier, sets)
                for scope, mask in [("routes", use), ("contested", use & contested)]:
                    compare(rows, meta, g, mask, 16, scope, split, results, tests, ["destination", "plant", "winner"])
                return
            evaluate("margin", m)
            evaluate("fixed", m, True)
            evaluate("assign", np.concatenate([m, cache["assign"]], 3))
            evaluate("gap", np.concatenate([m, cache["assign"][:, :, :, :1]], 3))
            evaluate("anchor", np.concatenate([m, cache["assign"][:, :, :, 1:]], 3))
            evaluate("swap", np.concatenate([m, cache["swap"]], 3))
            tests = [
                ("margin", "site"),
                ("margin", "fixed"),
                ("assign", "site"),
                ("assign", "margin"),
                ("assign", "swap"),
                ("assign", "gap"),
                ("assign", "anchor"),
                ("anchor", "margin"),
            ]
            compare(rows, meta, g, use, 16, "routes", split, results, tests, ["destination", "plant", "winner"])
            print(split, flush=True)

        return score

    run(chain=chain)
    if plant is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / f"{prefix}.csv", index=False, float_format="%.10f")
    pd.DataFrame(rounds).to_csv(OUT / f"{prefix}_rounds.csv", index=False, float_format="%.6f")
    pd.DataFrame(calls).to_csv(OUT / f"{prefix}_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
