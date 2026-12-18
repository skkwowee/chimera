"""Which teammate answers a unique first hit? Retrospective development audit.

The first damage event selects the shooter and victim, so these are
diagnostics, never forecast inputs. All candidate features use cutoff data.
One-second replies include hits by helpers even if the victim replied too.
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
    earliest = ticks == first[:, None, None]
    r, i, j = np.where(earliest & ((first <= 128) & (earliest.sum((1, 2)) == 1))[:, None, None])
    assert len(r) == len(np.unique(r)) == 2081
    t = first[r]
    death = np.load(OUT / "outcomes-local.npz")["when"][r]
    live = development()[1][r, -1, :, 5] > 0
    candidates = live & (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    prior = (death > 0) & (death < t[:, None])
    reply = ticks[r, :, i] <= t[:, None] + 64
    assert not (reply & candidates & prior).any()
    helper = reply & candidates
    victim = ticks[r, j, i] <= t + 64
    assert (helper.any(1) & ~victim).sum() == 159
    paths = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")
    view = np.load(OUT / "pastview-local.npz")["possible"][r, -1, :, i]
    w = weights(dev)[r]
    rnd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    series = dev.groupby("series").ngroup().to_numpy()[r]
    won = np.where(j < 5, dev.win.to_numpy()[r], 1 - dev.win.to_numpy()[r])
    rows = []
    index = np.arange(len(r))
    for anchor, k in [("victim", j), ("shooter", i)]:
        paths_to = paths[r, -1, :, k]
        assert paths_to.shape == (len(r), 10, 5)
        straight = paths_to[:, :, 0]
        route = paths_to[:, :, 3]
        trusted = paths_to[:, :, 4] > 0
        for method, dist in [
            ("straight", straight),
            ("route", route),
            ("reverse", paths[r, -1, k, :, 3]),
            ("undirected", paths_to[:, :, 1]),
        ]:

            def pick(a):
                return np.where(candidates, a, np.inf).argmin(1)

            selected = pick(dist)
            direct = pick(straight)
            hit = helper[index, selected]
            diff = hit.astype(float) - helper[index, direct]
            wrong = selected != direct
            close = straight[index, direct] <= 500
            detour = route[index, direct] - straight[index, direct]
            multi = candidates.sum(1) >= 2
            reliable = (~candidates | trusted).all(1)
            groups = dict(
                multi=multi,
                disagree=multi & wrong,
                hidden=multi & ~(candidates & view).any(1),
                trusted_disagree=multi & wrong & reliable,
                helper_replied=multi & helper.any(1),
            )
            if method == "straight":
                groups.update(
                    near_short=close & (detour <= 150) & trusted[index, direct],
                    near_detour=close & (detour > 150) & trusted[index, direct],
                    far=~close,
                )
                for start in [100, 200, 300, 400]:
                    band = (straight[index, direct] > start) & (straight[index, direct] <= start + 100)
                    for key in ("near_short", "near_detour"):
                        groups[f"{key}_{start}"] = groups[key] & band
            for name, g in groups.items():
                use = g & candidates.any(1)
                if use.sum() < 10:
                    continue
                v = w[use] / w[use].sum()
                by = np.bincount(series[use], weights=v * diff[use])
                rows.append(
                    dict(
                        anchor=anchor,
                        method=method,
                        group=name,
                        windows=use.sum(),
                        rounds=len(np.unique(rnd[use])),
                        series=len(np.unique(series[use])),
                        better=(by > 0).sum(),
                        worse=(by < 0).sum(),
                        selected_hits=hit[use].sum(),
                        direct_hits=helper[index, direct][use].sum(),
                        selected_rate=v @ hit[use],
                        gain=v @ diff[use],
                        any_helper=v @ helper.any(1)[use],
                        victim_reply=v @ victim[use],
                        team_win=v @ won[use],
                        distance=v @ straight[index, selected][use],
                        path=v @ route[index, selected][use],
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "reinforceaudit.csv", index=False)


if __name__ == "__main__":
    main()
