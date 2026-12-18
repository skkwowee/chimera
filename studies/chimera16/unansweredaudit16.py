"""Retrospective labels only. Never feed future response groups into a forecast.

Orient the residual toward the side landing the unique first firearm HP hit
within two seconds. For a full second after that hit, did anyone on the other
side deal firearm damage? Round end is absorbing. A reply is not a trade kill.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:n, :, :, 0]
    ticks = np.where(gun > 0, gun, 999)
    first = ticks.min((1, 2))
    unique = (ticks == first[:, None, None]).sum((1, 2)) == 1
    r, i, j = np.where((ticks == first[:, None, None]) & unique[:, None, None] & (first[:, None, None] <= 128))
    assert len(np.unique(r)) == len(r) and (i // 5 != j // 5).all()
    t = first[r]
    death = np.load(OUT / "outcomes-local.npz")["when"][:n]
    dead = death[r, j] == t
    prior = (death[r] > 0) & (death[r] < t[:, None])
    teammate = (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None]) & ~prior
    # Exclude dead-at-cutoff slots in counting available teammates.
    h = development()[1][:n, -1]
    teammate &= h[r, :, 5] > 0
    assert ((h[r, i, 5] > 0) & (h[r, j, 5] > 0)).all()
    w = weights(dev)[r]
    series = dev.groupby("series").ngroup().to_numpy()[r]
    rnd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    y = np.where(i < 5, dev.win.to_numpy()[r], 1 - dev.win.to_numpy()[r])
    rows = []
    for lag in (32, 64):
        # No pre-existing reverse-direction hits in this cohort, so first
        # per-edge times suffice for testing any reply.
        reverse = np.arange(10) // 5 == j[:, None] // 5
        response = (ticks[r] <= t[:, None, None] + lag) & reverse[:, :, None]
        assert not (response & (ticks[r] <= t[:, None, None])).any()
        shooter = response[np.arange(len(r)), :, i]
        direct = shooter[np.arange(len(r)), j]
        helped = (shooter & teammate).any(1)
        any_reply = response.any((1, 2))
        assert np.array_equal(shooter.any(1), direct | helped)
        groups = dict(
            all=np.ones(len(r), bool),
            none=~any_reply,
            elsewhere=any_reply & ~shooter.any(1),
            direct=direct,
            teammate_only=helped & ~direct,
            hit_shooter=shooter.any(1),
        )
        for split in ("teams", "maps"):
            p = np.load(OUT / f"conversion-{split}-local.npz")["current_awp"][r]
            q = np.where(i < 5, p, 1 - p)
            for label, use in [
                ("any", groups["all"]),
                ("instant_death", dead & teammate.any(1)),
                ("survived_tick", ~dead & teammate.any(1)),
            ]:
                for name, group in groups.items():
                    ix = use & group
                    if ix.sum() < 10:
                        continue
                    v = w[ix] / w[ix].sum()
                    gap = y[ix] - q[ix]
                    num = np.bincount(series[ix], weights=v * gap)
                    denom = np.bincount(series[ix], weights=v)
                    omit = (v @ gap - num) / (1 - denom)
                    rows.append(
                        dict(
                            split=split,
                            lag=lag,
                            cohort=label,
                            reply=name,
                            windows=ix.sum(),
                            rounds=np.unique(rnd[ix]).size,
                            series=(denom > 0).sum(),
                            positive=(num > 0).sum(),
                            forecast=v @ q[ix],
                            observed=v @ y[ix],
                            gap=v @ gap,
                            omit_min=omit.min(),
                            omit_max=omit.max(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "unansweredaudit.csv", index=False)
    print(out[(out.lag == 64) & (out.split == "teams")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
