"""Separate other defenders' projected alignment from unrestricted peek options."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaysafe16 import OUT, choose, controls, degrees, fit, main, measure, rotate, updates


def run():
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelaysafe16_scores.csv")
    cache, rows = [], []

    def evaluate(split, d, state, lead, who, response, m, i, j, features, truth, wt, series, folds, risk, choice):
        if not cache:
            active, stats = updates(d, lead, m, i, j)
            extra = controls(d, lead, m, i, active)["actual"]
            control = np.zeros((*m.shape, 3))

            def audit(old, pose, target, visible, valid, row, col, opens, source, slot):
                t = np.arange(len(old))
                idx = (t, slice(None), target)
                direction = old[t, target, None, :2] - old[:, :, :2]
                bearing = np.rad2deg(np.arctan2(direction[:, :, 1], direction[:, :, 0]))

                def reflect(p):
                    q = p.copy()
                    q[:, :, 3] = 2 * bearing - p[:, :, 3]
                    return q

                np.testing.assert_allclose(degrees(old)[idx][valid], degrees(reflect(old))[idx][valid], atol=0.05)
                swapped = pose.copy()
                swapped[:, :, 3:5] = pose[t[:, None], rotate(valid), 3:5]
                for h, q in enumerate([pose, reflect(pose), swapped]):
                    pressure = np.zeros_like(opens, float)
                    pressure[row, col] = (visible * np.exp(-degrees(q)[idx] / 16)).max(1)
                    control[source, slot, h] = pressure.max(1)

            route, ctx, survive = measure(d, lead, i, m, active, extra, who, response, audit=audit)
            np.testing.assert_allclose(ctx[:, :, 6], control[:, :, 0])
            print("changed pairs", (np.abs(control[:, :, 1:] - control[:, :, :1]) > 1e-4).sum((0, 1)), flush=True)
            cache.append((active, stats, extra, route, ctx, survive, control))
        active, stats, extra, route, ctx, survive, control = cache[0]
        opening = route[:, :, 4:6].max(2, keepdims=True)
        np.testing.assert_array_equal(opening[:, :, 0], ctx[:, :, 4:6].max(2))
        base = np.c_[
            np.ones(len(d)),
            state,
            lead.clip(max=64) / 64,
            stats.max(1),
            (extra * m[:, :, None]).max(1),
            route.max(1)[:, :8],
            ctx.max(1)[:, :4],
        ]
        # Openings and covered routes are kept distinct in the actor head.
        actors = np.concatenate([features, stats, extra, ctx[:, :, :4], opening, ctx[:, :, 4:6], control], axis=2)
        masks = np.ones((7, actors.shape[-1]))
        masks[:, -6:] = 0
        for a, cols in enumerate([[], [0], [0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5], [1, 2, 3]]):
            for h in cols:
                masks[a, -6 + h] = 1
        designs = [base, np.c_[base, ctx.max(1)[:, 4:6]]]
        designs.extend([np.c_[designs[1], control[:, :, h].max(1)] for h in range(3)])
        models = {
            "current": (0, 0),
            "opening": (0, 1),
            "coverage": (1, 2),
            "actual": (2, 3),
            "mirror": (3, 4),
            "swap": (4, 5),
            "prior": (2, 6),
        }
        train = [(tr & active, te) for tr, te in folds]
        sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
        groups = np.unique(d.key, return_inverse=True)[1]
        for task, event in [("trade", who >= 0), ("survive", survive)]:
            target = truth & event[:, None]
            c = choose(actors, m, event & active, target, wt, train, masks)
            p = [fit(x, event.astype(float), None, series, masks=train, sample_weight=wt) for x in designs]
            forecasts = {name: p[a][:, None] * c[b] for name, (a, b) in models.items()}
            losses = {name: ((q - target) ** 2).sum(1) for name, q in forecasts.items()}
            expected = prior.query("split==@split and task==@task and model=='full'").brier.iloc[0]
            np.testing.assert_allclose(np.average(losses["prior"], weights=wt * active), expected, atol=1e-7)
            for scope, sel in [("all", active), ("covered", active & ctx[:, :, 5].any(1))]:
                weight = wt * sel

                def boot(x, weight=weight):
                    return np.bincount(series, weights=weight * x)[sample].sum(1)

                for name, q in forecasts.items():
                    diff = losses[name] - losses["actual"]
                    lo, hi = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
                    prob = q.max(1)
                    rank = np.argsort(-prob)
                    rank = rank[sel[rank]]
                    calls = rank[
                        np.sort(np.unique(groups[rank], return_index=True)[1])[: min(100, len(np.unique(groups[sel])))]
                    ]
                    hits = calls[target[calls, q.argmax(1)[calls]]]
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            scope=scope,
                            model=name,
                            n=sel.sum(),
                            events=sum(sel & event),
                            brier=np.average(losses[name], weights=weight),
                            minus_actual=np.average(diff, weights=weight),
                            low=lo,
                            high=hi,
                            calls=len(calls),
                            expected=prob[calls].sum(),
                            hits=len(hits),
                            median_ticks=np.median(response[hits] - lead[hits]) if hits.size else np.nan,
                        )
                    )

    main(evaluate)
    out = pd.DataFrame(rows)
    print(
        out.query("split=='series' and (scope=='all' or model in ['actual','mirror','coverage'])").to_string(
            index=False
        )
    )
    out.to_csv(OUT / "worldrelaymirror16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
