"""First spectator calls per round and winner estimates specific to a plant site."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldrotategate16 import main as run


def calls(output, split, g, r, tick, use, goal, lead, est):
    order = np.lexsort((r, tick, g))

    def earliest(mask):
        ids = order[mask[order]]
        return ids[np.unique(g[ids], return_index=True)[1]]

    initial = earliest(use)
    first = initial[np.searchsorted(g[initial], g[use])]
    np.testing.assert_array_equal(goal[use], goal[first])
    plants = goal.any(1)
    conf = est.max(1)
    for cutoff in [0.5, 0.65, 0.75, 0.85, 0.9]:
        ids = earliest(use & (conf >= cutoff))
        right = goal[ids, est[ids].argmax(1)]
        seconds = lead[ids[right]] / 64
        assert (seconds > 0).all()
        output.append(
            dict(
                split=split,
                threshold=cutoff,
                rounds=len(initial),
                plants=plants[initial].sum(),
                calls=len(ids),
                expected=conf[ids].sum(),
                hits=right.sum(),
                wrong_site=sum(plants[ids] & ~right),
                no_plant=sum(~plants[ids]),
                median_seconds=np.median(seconds),
                within_two=sum(seconds <= 2),
                at_least_five=sum(seconds >= 5),
            )
        )
    return initial


def main():
    rows = []
    alerts = []

    def evaluate(
        split,
        meta,
        g,
        r,
        tick,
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
        lead,
        y,
        winner,
        generic,
        thin,
    ):
        n = len(g)
        ix = np.arange(n)
        est = (prob[:, :, None] * by_path).sum(1)
        initial = calls(alerts, split, g, r, tick, use, goal, lead, est)
        planted = goal.any(1)
        chosen = goal.argmax(1)
        observed = np.c_[context, extra[ix, target], planted]

        def score(local, prior):
            # No-plant outcomes have zero site-specific features.
            z = local[ix, target, chosen] * planted[:, None]
            a = np.c_[observed, z]
            co = fit(a, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            cut = context.shape[1]
            k = cut + extra.shape[2]
            raw = (context * co[:, :cut]).sum(1)[:, None] + (extra * co[:, None, cut:k]).sum(2)
            branch = expit(raw[:, :, None] + co[:, k, None, None] + np.einsum("npsf,nf->nps", local, co[:, k + 1 :]))
            before = expit(raw)
            return (prob * (before + ((branch - before[:, :, None]) * prior).sum(2))).sum(1)

        state = access[:, None] + diff
        t = state[:, :, :, 1]
        c = state[:, :, :, 2]
        gap = (t - c) / np.sqrt(1 + t + c)
        rel = (gap - gap[:, :, ::-1])[:, :, :, None]
        local = np.stack([gap, t + c, state[:, :, :, 0], state[:, :, :, 3] - state[:, :, :, 4]], 3)
        conditional = score(local, by_path)
        pred = dict(
            site=winner,
            generic=generic,
            local=conditional,
            relative=score(rel, by_path),
            swapped=score(local, by_path[:, :, ::-1]),
            uniform=score(local, np.broadcast_to(by_path.mean(2, keepdims=True), by_path.shape)),
        )
        # Use only prior qualifying observations in the same round to switch heads.
        is_first = np.isin(ix, initial)
        pred["early"] = np.where(is_first, pred["relative"], winner)
        pred["early_generic"] = np.where(is_first, generic, winner)
        pred["early_local"] = np.where(is_first, conditional, winner)
        pred["relative_swap"] = score(rel, by_path[:, :, ::-1])
        pred["relative_flat"] = score(rel, np.broadcast_to(by_path.mean(2, keepdims=True), by_path.shape))
        pooled = np.stack(
            [gap.mean(2), np.abs(gap[:, :, 0] - gap[:, :, 1]), (t + c).mean(2), state[:, :, :, 0].max(2)], 2
        )
        pred["pooled"] = score(np.repeat(pooled[:, :, None], 2, axis=2), by_path)
        pred["early_pool"] = np.where(is_first, pred["pooled"], winner)
        assert all(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 for p in pred.values())
        losses = {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}
        tests = [("local", k) for k in ["generic", "site", "relative", "swapped", "uniform"]] + [
            ("relative", "generic"),
            ("relative", "site"),
        ]
        tests.extend(
            [("relative", k) for k in ["relative_swap", "relative_flat", "pooled"]]
            + [("uniform", "site"), ("pooled", "site")]
        )
        compare(
            rows,
            meta,
            g,
            use,
            16,
            "policy",
            split,
            losses,
            [("early", k) for k in ["site", "early_generic", "early_pool", "early_local", "relative"]]
            + [("early_pool", "site")],
            ["win"],
        )
        for name, mask in [("all", use), ("deep", use & ~thin), ("initial", is_first), ("later", use & ~is_first)]:
            compare(rows, meta, g, mask, 16, name, split, losses, tests, ["win"])

    run(evaluate)
    pd.DataFrame(rows).to_csv(OUT / "worldsitevalue16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldsitevalue16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
