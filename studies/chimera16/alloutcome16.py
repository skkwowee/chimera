"""Victim-side round wins after nonoverlapping fresh injuries, development.
Observe +1..32 tick firearm race between helpers and original shooter.
Within neither, split by first further firearm damage in the original duel.
Matching uses exact side and both live counts at tick -1, then either
victim HP bands 1..49/50..99/100, exact victim HP, or victim and shooter
bands plus both team HP totals in 100-point bins. Each focal injury has
equal weight and averages controls in other rounds, allowing reuse. Series
omission rematches. Repeated rounds, damage severity and equipment remain
potential confounds. Outcomes cannot enter at-injury forecasts.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    z = dict(np.load(OUT / "allhit-local.npz"))
    cache = np.load(OUT / "allspace-teams-local.npz")
    k, start, rev, keep, ev = [cache[x] for x in ("k", "start", "rev", "keep", "ev")]
    a, b = [np.minimum.reduceat(z[key][ev[rev], k], start)[keep] for key in ("reply", "incoming")]
    e = ev[keep]
    assert len(e) == 4434
    rd, j, i, tick = [z[key][e] for key in ("r", "j", "i", "tick")]
    back = z["reply"][e, j]
    repeat = z["incoming"][e, j]
    neither = (a == 33) & (b == 33)
    groups = dict(
        ally=a < b,
        shooter=b < a,
        tie=(a == b) & (a < 33),
        neither=neither,
        duel_victim=neither & (back < repeat),
        duel_shooter=neither & (repeat < back),
        duel_tie=neither & (repeat == back) & (back < 33),
        quiet=neither & (back == 33) & (repeat == 33),
    )
    assert sum(groups[key].sum() for key in ["duel_victim", "duel_shooter", "duel_tie", "quiet"]) == neither.sum()
    side = j // 5
    ser = d.series.to_numpy()[rd]
    y = d.win.to_numpy()[rd] == (side == 0)
    hp = z["pose"][e, 0, :, 5].astype(int)
    alive = (hp > 0).reshape(-1, 2, 5).sum(2)
    idx = np.arange(len(e))
    prev = hp[idx, j]
    bands = np.digitize(hp, [50, 100])
    assert (prev > 0).all()
    order = np.lexsort((j, tick, rd))
    first = np.isin(idx, order[np.unique(rd[order], return_index=True)[1]])
    rows = []
    comparisons = [
        ("ally", "neither"),
        ("shooter", "neither"),
        ("ally", "shooter"),
        ("ally", "quiet"),
        ("shooter", "quiet"),
        ("duel_shooter", "quiet"),
        ("duel_victim", "quiet"),
        ("duel_tie", "quiet"),
        ("tie", "neither"),
    ]
    for name, control in dict(
        bands=bands[idx, j], exact=prev, health=np.c_[bands[idx, j], bands[idx, i], hp.reshape(-1, 2, 5).sum(2) // 100]
    ).items():
        key = np.unique(np.c_[side, alive, control], axis=0, return_inverse=True)[1].ravel()
        pair = np.unique(np.c_[key, rd], axis=0, return_inverse=True)[1].ravel()
        for scope, m in dict(all=e >= 0, first=first).items():
            for race, ref in comparisons:
                exposure = m & groups[race]
                base = m & groups[ref]
                if not exposure.any():
                    continue

                def contrast(allow, key=key, pair=pair, base=base, exposure=exposure):
                    c = base & allow

                    def outside(q):
                        return np.bincount(key, weights=q)[key] - np.bincount(pair, weights=q)[pair]

                    support = outside(c)
                    use = exposure & allow & (support > 0)
                    if not use.any():
                        return 0, 0, np.nan, np.nan, np.nan
                    act = y[use].mean()
                    ctrl = (outside(c & y)[use] / support[use]).mean()
                    return use.sum(), np.unique(rd[use]).size, act, ctrl, act - ctrl

                matched, rounds, rate, ctrl, gain = contrast(m)
                drops = np.array([contrast(ser != s)[-1] for s in np.unique(ser)])
                rows.append(
                    dict(
                        scope=scope,
                        control=name,
                        race=race,
                        ref=ref,
                        n=exposure.sum(),
                        wins=y[exposure].sum(),
                        ref_n=base.sum(),
                        ref_wins=y[base].sum(),
                        matched=matched,
                        rounds=rounds,
                        rate=rate,
                        reference=ctrl,
                        diff=gain,
                        drop_low=np.nanmin(drops) if matched else np.nan,
                        drop_high=np.nanmax(drops) if matched else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "alloutcome.csv", index=False)
    print(out.query("control=='bands' or (scope=='all' and ref=='neither')").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
