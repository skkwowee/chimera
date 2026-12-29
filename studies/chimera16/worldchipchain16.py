"""Forecast whether the first shooter finishes a trade or becomes the repeat victim. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldchipvalue16 import hits
from worldhold16 import OUT, main
from worldhold16 import run as actors
from worldrepeatwin16 import aggregate, evaluate, fit
from worldsiteaccess16 import distances, features


def score(args, frame, r, i, y, lag, bank):
    k = args[1]
    n = len(k)
    dealer, hurt, lead = hits(frame, k, args[2])
    ids = np.unique(frame.series, return_inverse=True)[1]
    count = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    first = frame.trigger_tick.eq(frame.groupby(["series", "demo", "round"]).trigger_tick.transform("min")).to_numpy()
    route = distances(frame, args[7])[0]
    resp = i // 5 != k[r] // 5
    pools = [aggregate(bank["history"][use, 4:], r[use], n) for use in (resp, ~resp)]
    rows = []
    events = []
    counts = []

    def audit(split, fold, series, z, g, a, kill, solo, p, flags, state, mix, pred, win, hp, number):
        event = kill < 20
        unique = dealer < 10
        same = unique & event & (dealer == kill % 10)
        other = unique & event & ~same
        multiple = number[0] > 1
        assert not (other & ~multiple).any()
        assert ((hurt > 0) & event).sum() == 173
        for direction, side in [("trade", kill < 10), ("repeat", event & (kill >= 10))]:
            for subset, mask in [("all", side), ("multiple", side & multiple)]:
                if split == "series":
                    counts.append(
                        dict(
                            direction=direction,
                            subset=subset,
                            total=mask.sum(),
                            same=(mask & same).sum(),
                            other=(mask & other).sum(),
                            ties=(mask & (hurt > 0) & ~unique).sum(),
                            none=(mask & (hurt == 0)).sum(),
                        )
                    )
        obs = np.where(same, kill + 20, np.where(event, kill, 40))
        code = np.arange(41)
        direct_flags = np.stack([(code % 20 < 10) & (code < 40), (code % 20 >= 10) & (code < 40)], axis=1)
        branch = np.broadcast_to(np.c_[direct_flags, direct_flags * (code >= 20)[:, None]].astype(float), (n, 41, 4))
        forecast = {}
        positions = np.r_[g, g]
        slots = np.r_[a, 10 + a]
        truth = kill[positions] == slots
        assert truth.sum() == event.sum()
        masks = [
            (truth & ~np.isin(series[positions], series[fold == f]), fold[positions] == f) for f in np.unique(fold)
        ]
        simple = np.c_[np.ones(len(slots)), slots >= 10]
        current = np.c_[simple, np.tile(z[:, 1:10], (2, 1))]
        full = np.c_[simple, np.tile(z[:, 1:], (2, 1))]
        for name, mat in dict(rate=simple, current=current, full=full).items():
            q = fit(mat, same[positions], fold[positions], series[positions], masks=masks)
            cond = np.zeros((n, 20))
            cond[positions, slots] = q
            mass = p[:, :20] * cond
            weights = np.c_[p[:, :20] - mass, mass, p[:, 20]]
            np.testing.assert_allclose(weights.sum(1), 1)
            np.testing.assert_allclose(weights[:, :20] + weights[:, 20:40], p[:, :20])
            forecast[name] = weights
            prob = mass.sum(1)
            call = prob >= 0.1
            events.append(
                dict(
                    split=split,
                    model=name,
                    n=n,
                    events=same.sum(),
                    expected=prob.sum(),
                    nll=-np.log(weights[np.arange(n), obs]).mean(),
                    brier=((prob - same) ** 2).mean(),
                    calls=call.sum(),
                    false=(call & ~same).sum(),
                    quarter=(call & same & (lead >= 16)).sum(),
                )
            )
        sign = 2 * state[:, 1] - 1
        pressure = np.c_[
            state,
            np.log(number[0]),
            np.log(number[1]),
            first,
            first * sign,
            np.column_stack(features(route)) * sign[:, None],
        ]
        for context, base in dict(
            pressure=pressure,
            detailed=np.column_stack([pressure, *pools]),
            killer_hp=np.column_stack([pressure, *pools, hp]),
        ).items():
            forecasts = dict(
                direct=fit(base, win, fold, series),
                trade=mix(flags, p, kill, base=base),
                **{name: mix(branch, w, obs, base=base) for name, w in forecast.items()},
            )
            errors = {key: (v - win) ** 2 for key, v in forecasts.items()}
            for name, ref in [
                ("trade", "direct"),
                ("rate", "trade"),
                ("current", "trade"),
                ("full", "trade"),
                ("full", "rate"),
            ]:
                diff = errors[name] - errors[ref]
                sums = np.bincount(ids, weights=diff)
                lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        context=context,
                        model=name,
                        ref=ref,
                        n=n,
                        brier=errors[name].mean(),
                        baseline=errors[ref].mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        first=diff[first].mean(),
                    )
                )

    evaluate(*args, audit=audit)
    for suffix, data in [("scores", rows), ("events", events), ("counts", counts)]:
        pd.DataFrame(data).to_csv(OUT / f"worldchipchain16_{suffix}.csv", index=False, float_format="%.10f")


def run(*args):
    actors(*args, audit=partial(score, args[:9]))


if __name__ == "__main__":
    main(extension=run, with_state=True, with_history=True)
