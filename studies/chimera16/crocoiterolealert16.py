"""Can a spectator call arrive before the duel resolves?

Development only. Keep the first nonfatal-report crossing in each round
(highest forecast on same-tick ties). A correct outcome requires victim
death and shooter survival through +128, regardless of who got the kill.
At a fixed delivery delay suppress the call if either is already dead.
Never replace a suppressed call. The forecast is frozen and its original
deadline stays fixed. Observed rates after suppression measure stale-call
calibration, not a fresh prediction. No claims about live system latency.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import plans
from crocoitebranchcompare16 import DUEL, FILE, at, e, g, load, m, pair, slot
from crocoiteonsetloss16 import exchange
from crocoiteonsetnet16 import k


def timing(z):
    dead = k.events()["dead"]

    def lead(slot_id):
        key = (z["r"].astype(np.int64) * 100 + slot_id) * 10**7 + z["t"]
        delay = np.append(dead, 10**17)[np.searchsorted(dead, key)] - key
        return np.minimum(delay, 129)

    return lead(z["i"]), lead(z["j"])


def examples(d, z, sel, p, obs, source, victim, credit):
    for tag, which in dict(
        long=(obs == 2) & (victim > 32) & credit,
        other=(obs == 2) & ~credit,
        early=(obs == 2) & (victim <= 8),
        wrong=(obs != 2) & (source > 16) & (victim > 16),
    ).items():
        ids = sel[which[sel]]
        if len(ids):
            idx = ids[p[ids].argmax()]
            meta = d.iloc[z["r"][idx]]
            print(
                tag,
                meta.demo,
                meta["round"],
                z["t"][idx],
                slot(z["i"][idx]),
                slot(z["j"][idx]),
                round(float(p[idx]), 4),
                source[idx],
                victim[idx],
            )


def main():
    d, z, code = load()
    live = z["dmg"] < at(z, -1)[np.arange(len(code)), z["j"], 5]
    source, victim = timing(z)
    trade, credit = exchange(z)
    units = plans(z, live)
    rows = []
    with np.load(FILE) as f, np.load(DUEL) as b:
        for key in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[key], b[key])
        for split in ("strict", "teams", "maps"):
            scores = []
            for model, bank in [("independent", f), ("pair", b)]:
                law, obs = pair(z, bank[split + "_" + model], code)
                np.testing.assert_array_equal(obs, (source <= 128).astype(int) + 2 * (victim <= 128))
                p = law[:, 2]
                scores.append(((p - (obs == 2)) ** 2)[:, None])
                for cut in (0.5, 0.6, 0.7):
                    sel = e.first_crossing(z, np.where(live, p, -1), cut)
                    if split == "strict" and model == "pair" and cut == 0.7:
                        examples(d, z, sel, p, obs, source, victim, credit)
                    for delay in (-1, 0, 8, 16, 32):
                        delivered = sel[(source[sel] > delay) & (victim[sel] > delay)]
                        if not len(delivered):
                            continue
                        good = delivered[obs[delivered] == 2]
                        counts = np.bincount(obs[delivered], minlength=4)
                        rows.append(
                            dict(
                                panel="alerts",
                                split=split,
                                design=model,
                                cut=cut,
                                delay_ticks=delay,
                                eligible=len(units["round"][0]),
                                initial=len(sel),
                                n=len(delivered),
                                hits=len(good),
                                false_calls=len(delivered) - len(good),
                                neither=counts[0],
                                shooter_only=counts[1],
                                both=counts[3],
                                traded=trade[delivered].any(1).sum(),
                                credited_hits=credit[good].sum(),
                                observed=len(good) / len(delivered),
                                forecast=p[delivered].mean(),
                                median_lead_s=(np.median(victim[good]) - max(delay, 0)) / 64 if len(good) else np.nan,
                                lead_quarter_s=(victim[good] >= max(delay, 0) + 16).sum(),
                            )
                        )
            for scope in ("round", "first"):
                r, reduce = units[scope]
                g.summarize(
                    rows,
                    d.iloc[r].reset_index(drop=True),
                    "score",
                    split,
                    scope,
                    "independent_vs_pair",
                    ["victim_only"],
                    reduce(scores[0]),
                    reduce(scores[1]),
                )
    out = pd.DataFrame(rows)
    out.to_csv(m.OUT / "crocoiterolealert.csv", index=False, float_format="%.10f")
    print(out.query('split=="strict" and cut==0.7').iloc[:, :18].to_string(index=False))


if __name__ == "__main__":
    main()
