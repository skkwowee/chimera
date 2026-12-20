"""Retrospective wins for victims who returned firearm damage first vs quiet.
As in alloutcome16, no helper-shooter firearm exchange in the next 32 ticks.
First means first eligible impact per round BEFORE any survivor restriction.
Survival means HP positive immediately at impact, not at horizon end.
Exact match side, pre-hit live counts, prior victim HP band (1..49/50..99/100)
and varying additional controls. Post-hit HP bins are 1..24/25..49/50..74/75+.
Equal focal injury weight with comparison injuries from other rounds and
replacement. Omission rematches each time. Exposure groups use future outcomes.
Spectator associations only, subject to other injuries and residual selection.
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
    train = np.load(OUT / "alltrain-local.npz")
    for key in ["r", "j", "i", "tick", "pose"]:
        np.testing.assert_array_equal(train[key][: len(z["r"])], z[key])
    severity = np.load(OUT / "allseverity-local.npy")
    assert len(severity) == len(train["r"])
    after, damage, head, awp, rifle, pistol = severity[e].T
    alive_hit = after > 0
    assert ((after >= 0) & (after < prev)).all()
    residual = prev - after - damage
    assert np.isin(residual[alive_hit], [0, 1]).all()
    print("Surviving HP minus recorded damage discrepancy", np.unique(residual[alive_hit], return_counts=True))
    assert groups["duel_victim"].sum() == 701 and groups["quiet"].sum() == 1773
    hpbin = np.digitize(after, [25, 50, 75])
    prior = bands[idx, j]
    weapon = awp + 2 * rifle + 3 * pistol
    extra = np.c_[prior, hpbin, bands[idx, i], hp.reshape(-1, 2, 5).sum(2) // 100]
    for name, control in dict(
        original=prior,
        survivor=prior,
        remaining=np.c_[prior, hpbin],
        exact=np.c_[prior, after],
        weapon=np.c_[prior, hpbin, weapon, head],
        health=extra,
    ).items():
        key = np.unique(np.c_[side, alive, control], axis=0, return_inverse=True)[1].ravel()
        pair = np.unique(np.c_[key, rd], axis=0, return_inverse=True)[1].ravel()
        for scope, mask in dict(all=e >= 0, first=first).items():
            m = mask if name == "original" else mask & alive_hit
            for race, ref in [("duel_victim", "quiet"), ("duel_shooter", "quiet")]:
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
                        lethal=(exposure & ~alive_hit).sum(),
                        ref_lethal=(base & ~alive_hit).sum(),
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
    out.to_csv(OUT / "allsurvive.csv", index=False)
    print(out.query("race=='duel_victim'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
