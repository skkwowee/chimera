"""A miss can still be a successful intervention. Follow responders for
up to two seconds after their kill, including postplant but never next round.
Forecast-time visibility uses the pre-kill clock only."""

import numpy as np
import pandas as pd
from crocoiteescrowscore16 import OUT, development, first, g, read, sample
from crocoiteonairpair16 import degrees


def main():
    z = sample()
    a = read()
    d = development()[0]
    r, h, v, u, i, y, kill = [a[k] for k in ("r", "h", "v", "u", "i", "y", "kill")]
    rr = z["r"][r]
    time = z["t"][r] + h
    ids, rid = np.unique(rr, return_inverse=True)
    win = d.win.to_numpy()[rr] == (v < 5)
    pose = z["x"][r, np.searchsorted(z["off"], h)]
    ray = z["view"][r, np.searchsorted(z["hs"], h), :, v]
    clear = ray & (pose[:, :, 14] <= 0) & (np.arange(10) != i[:, None])
    danger = clear.any(1)
    tight = (clear & (degrees(pose)[np.arange(len(v)), :, v] <= 15)).any(1)
    with np.load(OUT / "popfire-local.npz") as f:
        dr, tm, sh, vic, gun, kind, _ = f["events"].T
    valid = (kind == 1) & (gun == 1) & (sh >= 0) & (vic >= 0) & (sh // 5 != vic // 5)
    key = (100 * dr[valid].astype(np.int64) + vic[valid]) * 10**7 + tm[valid]
    idx = np.argsort(key)
    key = key[idx]
    shooter = sh[valid][idx]
    hit = y[:, 1] > 0
    clock = (100 * rr.astype(np.int64) + v) * 10**7 + time + np.where(hit, kill, 0)
    pos = np.searchsorted(key, clock, "right")
    lag = np.r_[key, 10**18][pos] - clock
    retaliate = hit & (lag <= 128)
    assert (np.r_[shooter, -1][pos[retaliate]] != i[retaliate]).all()
    covered = clear[np.arange(len(pos)), np.r_[shooter, -1][pos]] & retaliate
    end = z["remaining"][r] - h - kill

    def line(j):
        return dict(
            n=len(j),
            kills=hit[j].sum(),
            trades=y[j, 2].sum(),
            protected=y[j, 6].sum(),
            dead=y[j, 3].sum(),
            returned=retaliate[j].sum(),
            fast=(retaliate[j] & (lag[j] <= 32)).sum(),
            wins=win[j].sum(),
            danger=danger[j].sum(),
            tight=tight[j].sum(),
            named=covered[j].sum(),
            short=(hit[j] & (end[j] < 128)).sum(),
            lead=np.median(kill[j[hit[j]]]) if hit[j].any() else np.nan,
        )

    rows = []
    masks = dict(kill=hit, trade=y[:, 2] > 0, protected=y[:, 6] > 0)
    # One earliest decision per distinct shooter death, descriptive only.
    ix = np.flatnonzero(hit)
    order = ix[np.lexsort((r[ix], time[ix]))]
    victim_clock = (rr.astype(np.int64) * 100 + i) * 10**7 + time + np.where(hit, kill, 0)
    chosen = order[np.unique(victim_clock[order], return_index=True)[1]]
    for key, mask in masks.items():
        j = chosen[mask[chosen]]
        for name, good in dict(all=v >= 0, line=danger, screen=~danger, tight=tight).items():
            rows.append(dict(panel="outcome", design=key, scope=name, **line(j[good[j]])))
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        bank = a[split + "_full"]
        for mode, p in dict(
            trade=bank[:, 2], protect=bank[:, 6], kill=bank[:, 1], combined=bank[:, 2] + bank[:, 6]
        ).items():
            for cut in (0.1, 0.2, 0.3, 0.4):
                j = first(a, z, p, r >= 0, cut)
                if not len(j):
                    continue
                truth = dict(trade=y[:, 2], protect=y[:, 6], kill=y[:, 1], combined=y[:, 2] + y[:, 6])[mode]
                rows.append(
                    dict(
                        panel="calls",
                        split=split,
                        scope="all",
                        design=mode,
                        cut=cut,
                        expected=p[j].mean(),
                        observed=truth[j].mean(),
                        **line(j),
                    )
                )
                if mode == "kill" and cut == 0.3 and split == "strict":
                    for subset in (j[(y[j, 6] > 0) & ~retaliate[j]], j[retaliate[j]], j[~hit[j]]):
                        for b in subset[:2]:
                            print(
                                d.iloc[rr[b]][["demo", "round"]].tolist(),
                                time[b],
                                h[b],
                                i[b],
                                u[b],
                                v[b],
                                p[b],
                                y[b],
                                kill[b],
                                danger[b],
                                lag[b],
                                win[b],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteescrowreturn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
