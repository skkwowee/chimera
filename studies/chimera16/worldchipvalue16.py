"""Reprice residual outcomes with nonlethal gun damage to the killer. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldhold16 import OUT, joint, main
from worldhold16 import run as actors
from worldrepeatwin16 import aggregate, evaluate, fit
from worldsiteaccess16 import distances, features


def hits(frame, k, stop):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    dealer = np.full(len(k), 10)
    amount = np.zeros(len(k))
    lead = np.zeros(len(k), int)
    for j, (idx, t, plant) in enumerate(zip(frame.trigger_row, frame.trigger_tick, frame.trigger_plant, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [idx, idx + 1])
        _, tick, s, d, gun, kind, hp = log[lo:hi].T
        dt = tick - t
        ok = (
            (kind == 0)
            & (gun == 1)
            & (d == k[j])
            & (s >= 0)
            & (s < 10)
            & (s // 5 != k[j] // 5)
            & (hp > 0)
            & (dt > 32)
            & (dt <= 64)
            & (dt < stop[j])
            & (tick < plant)
        )
        if ok.any():
            first = dt[ok].min()
            who = np.unique(s[ok & (dt == first)])
            amount[j] = hp[ok].sum()
            if len(who) == 1:
                dealer[j] = who[0]
                lead[j] = first - 32
    return dealer, amount, lead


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

    def audit(split, fold, series, z, g, a, kill, solo, p, flags, state, mix, pred, win, hp, number):
        mask = kill == 20
        hit = (dealer < 10) & mask
        valid = np.zeros((n, 10), bool)
        valid[g, a] = True
        assert valid[hit, dealer[hit]].all()
        label = np.where(hit, dealer, 10)
        prob = joint(z, g, a, label, series, fold, sample_weight=mask.astype(float))
        mass = p[:, 20] * (1 - prob[:, 10])
        weights = np.c_[p[:, :20], mass, p[:, 20] * prob[:, 10]]
        np.testing.assert_allclose(weights.sum(1), 1)
        obs = np.where(mask, np.where(hit, 20, 21), kill)
        code = np.arange(22)
        branch = np.broadcast_to(
            np.stack([code < 10, (code >= 10) & (code < 20), code == 20], 1).astype(float), (n, 22, 3)
        )
        rich = np.concatenate([branch, branch[:, :, 2:3] * (hp[:, None, None] - 0.5)], axis=2)
        for threshold in (0.1, 0.25, 0.5):
            call = mass >= threshold
            events.append(
                dict(
                    split=split,
                    n=n,
                    hits=hit.sum(),
                    overlap=((hurt > 0) & ~mask).sum(),
                    ties=((hurt > 0) & mask & ~hit).sum(),
                    expected=mass.sum(),
                    brier=((mass - hit) ** 2).mean(),
                    threshold=threshold,
                    calls=call.sum(),
                    false=(call & ~hit).sum(),
                    quarter=(call & hit & (lead >= 16)).sum(),
                    actor=(hit & (dealer == prob[:, :10].argmax(1))).sum(),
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
                chip=mix(branch, weights, obs, base=base),
                health=mix(rich, weights, obs, base=base),
            )
            errors = {key: (v - win) ** 2 for key, v in forecasts.items()}
            for name, ref in [("trade", "direct"), ("chip", "trade"), ("health", "chip"), ("health", "trade")]:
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
    for suffix, data in [("scores", rows), ("events", events)]:
        pd.DataFrame(data).to_csv(OUT / f"worldchipvalue16_{suffix}.csv", index=False, float_format="%.10f")


def run(*args):
    actors(*args, audit=partial(score, args[:9]))


if __name__ == "__main__":
    main(extension=run, with_state=True, with_history=True)
