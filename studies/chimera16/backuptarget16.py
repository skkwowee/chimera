"""After selecting the original injury alerts, audit opposing HP damage labels.

Prior means any recorded opponent damaging the hurt ally in the final second.
Shared means both players had HP contact in either direction with that enemy
in the next five seconds. Restrict both sides of a shared-prior claim to the
same opponent. Damage includes utility and posthumous hits. No intent inferred.
"""

import numpy as np
import pandas as pd
from coachbackup16 import signals
from history16 import DEST, OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, rules = signals(h)
    keys = ["series", "demo", "round", "slot"]
    df = d.iloc[r][keys[:-1] + ["seconds"]].reset_index(drop=True).assign(slot=i)
    ix = df[rules["injury"]].sort_values("seconds").drop_duplicates(keys).index.to_numpy()
    r, i, j = r[ix], i[ix], j[ix]
    past = np.load(DEST / "contact_local.npy", mmap_mode="r")[r, -2:, :, j].any(1)
    live = h[r, -1, :, 5] > 0
    assert (live[np.arange(len(r)), i] & live[np.arange(len(r)), j]).all()
    z = np.load(OUT / "outcomes-local.npz")
    damage = z["damage"][r]
    t = np.where(damage > 0, damage, 999)
    death = z["when"][r]
    death = np.where(death > 0, death, 999)
    idx = np.arange(len(r))
    out = t[idx, i]
    inc = t[idx, :, i]
    own = np.minimum(out, inc)
    mate = np.minimum(t[idx, j], t[idx, :, j])
    shared = mate <= 320
    all_first = own.min(1)
    rows = []
    for split, g in [("scored", r < n), ("extra", r >= n)]:
        check = pd.read_csv(OUT / "coachbackup.csv")
        ref = check[(check.split == split) & (check.rule == "injury")].iloc[0]
        np.testing.assert_array_equal(
            [g.sum(), (all_first[g] <= 320).sum(), ((own[g] <= 320) & shared[g]).any(1).sum()],
            [ref.alerts, ref.contacts, ref.shared_target],
        )
        for scope, q in dict(
            all=g,
            prior_alive=g & (past & live).any(1),
            prior_dead_only=g & past.any(1) & ~(past & live).any(1),
            no_prior=g & ~past.any(1),
            multiple=g & (past.sum(1) > 1),
        ).items():
            for label, allowed in dict(
                any_enemy=np.ones_like(past),
                prior=past,
                prior_live=past & live,
                prior_dead=past & ~live,
                shared=shared,
                shared_prior=shared & past,
                shared_other=shared & ~past,
            ).items():
                outgoing = np.where(allowed, out, 999).min(1)
                incoming = np.where(allowed, inc, 999).min(1)
                first = np.minimum(outgoing, incoming)
                hit = q & (first <= 320)
                predeath = death[idx, j] > first
                target = allowed & (own == first[:, None])
                alive_pair = (target & (death > first[:, None])).any(1) & (death[idx, i] > first) & predeath
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        enemy=label,
                        alerts=q.sum(),
                        contacts=hit.sum(),
                        first_overall=(hit & (all_first == first)).sum(),
                        out_first=(hit & (outgoing < incoming)).sum(),
                        in_first=(hit & (incoming < outgoing)).sum(),
                        ties=(hit & (outgoing == incoming)).sum(),
                        out_any=(q & (outgoing <= 320)).sum(),
                        in_any=(q & (incoming <= 320)).sum(),
                        ally_alive_before=(hit & (death[idx, j] >= first)).sum(),
                        ally_dead_before=(hit & (death[idx, j] < first)).sum(),
                        postdeath_1s=(hit & (death[idx, j] < first) & (first - death[idx, j] <= 64)).sum(),
                        prior_death_out=(hit & (death[idx, j] >= first) & (outgoing < incoming)).sum(),
                        all_alive_after=(hit & alive_pair).sum(),
                        lead_1s=(hit & (first >= 64)).sum(),
                        median_seconds=np.median(first[hit]) / 64 if hit.any() else np.nan,
                        ally_out_same=(q & ((own <= 320) & allowed & (t[idx, j] <= 320)).any(1)).sum(),
                        both_out=(q & ((out <= 320) & allowed & (t[idx, j] <= 320)).any(1)).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "backuptarget.csv", index=False)


if __name__ == "__main__":
    main()
