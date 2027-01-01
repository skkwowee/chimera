"""Lateral trade probes in separate occurrence and conditional choice heads."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaylane16 import probes
from worldrelayview16 import OUT, choose, controls, fit, main, read, rotate, updates


def routes(d, lead, i, m, active, extra, *, endpoints=None):
    z = read()
    a = np.flatnonzero(active)
    src = d.source_row.to_numpy()[a]
    ix = np.searchsorted(z["off"], 8 + lead[a], side="right") - 1
    h = z["off"][ix]
    assert (h <= 8 + lead[a]).all()
    now = z["x"][src, ix]
    r, v = np.where(m[a])
    k = i[a[r]]
    seconds = (z["tick"][src] + h - z["start"][src]) / 64
    toward = now[r, k, :3] - now[r, v, :3]
    side = toward[:, [1, 0, 2]] * [-1, 1, 0]
    side /= np.linalg.norm(side, axis=1, keepdims=True).clip(min=1)
    hf, hl, kf, kl = probes(
        d.iloc[a].reset_index(drop=True),
        now,
        r,
        v,
        k,
        seconds,
        side,
        extra[a[r], v, 1].astype(bool),
        endpoints=endpoints,
    )
    out = np.zeros((*m.shape, 12))
    out[a[r], v] = np.c_[hf, kf, hl, kl]
    return out


def run():
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelayview16_scores.csv")
    cache, rows = [], []

    def evaluate(split, d, state, lead, who, response, m, i, j, features, truth, wt, series, folds, risk, choice):
        if not cache:
            active, stats = updates(d, lead, m, i, j)
            extra = controls(d, lead, m, i, active)["actual"]
            cache.append((active, stats, extra, routes(d, lead, i, m, active, extra)))
        active, stats, extra, route = cache[0]
        n = len(d)
        event = who >= 0
        groups = np.unique(d.key, return_inverse=True)[1]
        base = np.c_[np.ones(n), state, lead.clip(max=64) / 64, stats.max(1), (extra * m[:, :, None]).max(1)]
        swapped = route[np.arange(n)[:, None], rotate(m)] * m[:, :, None]
        np.testing.assert_array_equal(route.max(1), swapped.max(1))
        actors = np.concatenate([features, stats, extra, route, swapped[:, :, 4:]], axis=2)
        masks = np.ones((6, actors.shape[-1]))
        masks[:, -20:] = 0
        for k, indices in enumerate(
            [[], range(4), range(8), [*range(4), *range(8, 12)], range(12), [*range(4), *range(12, 20)]]
        ):
            for col in indices:
                masks[k, -20 + col] = 1
        train = [(tr & active, te) for tr, te in folds]
        choices = choose(actors, m, event & active, truth, wt, train, masks)
        risks = []
        for mask in masks[:5]:
            x = np.c_[base, route.max(1)[:, mask[-20:-8] > 0]]
            risks.append(fit(x, event.astype(float), None, series, masks=train, sample_weight=wt))
        sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
        models = {
            "baseline": (0, 0),
            "feasible": (1, 1),
            "helper": (2, 2),
            "killer": (3, 3),
            "risk": (4, 0),
            "helper_risk": (2, 0),
            "choice": (0, 4),
            "both": (4, 4),
            "swap": (4, 5),
        }
        for scope, sel in [
            ("all", active),
            ("blocked", active & ~(extra[:, :, 1].astype(bool) & m).any(1)),
            ("multiple", active & (m.sum(1) > 1)),
        ]:
            weight = wt * sel

            def boot(x, weight=weight):
                return np.bincount(series, weights=weight * x)[sample].sum(1)

            def error(a, b):
                return ((risks[a][:, None] * choices[b] - truth) ** 2).sum(1)

            baseline = error(0, 0)
            if scope == "all":
                expected = prior.query(
                    "split==@split and scope=='all' and mode=='full' and control=='actual'"
                ).brier.iloc[0]
                np.testing.assert_allclose(np.average(baseline, weights=weight), expected, atol=1e-7)
            for name, (a, b) in models.items():
                p = risks[a]
                c = choices[b]
                loss = error(a, b)
                diff = loss - baseline
                lo, hi = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
                flo, fhi = np.quantile(boot(loss - error(1, 1)) / boot(1), [0.025, 0.975])
                prob = p * c.max(1)
                actor = c.argmax(1)
                rank = np.argsort(-prob)
                rank = rank[sel[rank]]
                calls = rank[np.sort(np.unique(groups[rank], return_index=True)[1])[:100]]
                hits = calls[actor[calls] == who[calls]]
                risk_diff = np.log(np.where(event, risks[0], 1 - risks[0]).clip(min=1e-12)) - np.log(
                    np.where(event, p, 1 - p).clip(min=1e-12)
                )
                rl, rh = np.quantile(boot(risk_diff) / boot(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=name,
                        n=sel.sum(),
                        events=sum(sel & event),
                        brier=np.average(loss, weights=weight),
                        delta=np.average(diff, weights=weight),
                        low=lo,
                        high=hi,
                        vs_feasible_low=flo,
                        vs_feasible_high=fhi,
                        risk_delta_low=rl,
                        risk_delta_high=rh,
                        risk_nll=np.average(-np.log(np.where(event, p, 1 - p).clip(min=1e-12)), weights=weight),
                        choice_nll=np.average(-np.log((c * truth).sum(1).clip(min=1e-12)), weights=weight * event),
                        correct=sum((actor == who) & sel),
                        expected=prob[calls].sum(),
                        hits=len(hits),
                        median_ticks=np.median(response[hits] - lead[hits]),
                    )
                )
        print(split, flush=True)

    main(evaluate)
    out = pd.DataFrame(rows)
    print(
        out.query("scope=='all' and (split=='series' or model in ['baseline','both','feasible'])").to_string(
            index=False
        )
    )
    out.to_csv(OUT / "worldrelaystage16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
