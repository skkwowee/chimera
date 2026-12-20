"""Post-injury firearm exchange in +1..32 ticks, conditional on sampled impact.
Candidate-level races pair one living helper and original shooter. Injury
races compare the earliest follow-up on either side across all candidates,
possibly different players. Prior fire is weapon_fire at -32..-1, not
necessarily aimed at this shooter. Impact-tick exchanges are excluded from
the race; fresh excludes prior or simultaneous engagement. Distances use
poses 1..8 ticks before injury. Repeated observations are descriptive only.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from impacthelper16 import candidates


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, _, hit, lag, prior = candidates(d, h)
    data = np.load(OUT / "retaliate-local.npz")
    e = r[idx]
    v = j[idx]
    age, source = data["event"][e, v, :2].T
    race = data["race"][e, v, k]
    incoming = race[:, 1]
    before = prior[:, 0] > 0
    same_tick = data["answer"][e, v, k, 6:].any(1) | (race[:, 3] > 0)
    fresh = ~prior.any(1) & ~same_tick & (race[:, 2] == 0)
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    t = 15 - age // 8
    x = pose[e, t, k, :3]
    gap = np.linalg.norm(x - pose[e, t, v, :3], axis=1)
    dist = np.linalg.norm(x - pose[e, t, source, :3], axis=1)
    nearest = np.full(len(r), np.inf)
    np.minimum.at(nearest, idx, gap)
    close = gap == nearest[idx]
    a = np.where(hit, lag, 33)
    b = np.where(incoming > 0, incoming, 33)
    assert ((a > 0) & (a <= 33) & (b > 0) & (b <= 33)).all()
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []

    def summarize(unit, events, origin, first, second, bands):
        outgoing = first <= 32
        got = second <= 32
        both = outgoing & got
        for split, g in dict(scored=origin < n, extra=origin >= n).items():
            for axis, groups in bands.items():
                for group in np.unique(groups[g]):
                    m = g & (groups == group)
                    rows.append(
                        dict(
                            split=split,
                            unit=unit,
                            axis=axis,
                            group=group,
                            n=m.sum(),
                            injuries=len(np.unique(events[m])),
                            rounds=len(np.unique(rd[origin[m]])),
                            helper_hit=outgoing[m].sum(),
                            shooter_hit=got[m].sum(),
                            helper_first=(first[m] < second[m]).sum(),
                            shooter_first=(second[m] < first[m]).sum(),
                            tied=(both[m] & (first[m] == second[m])).sum(),
                            neither=(~outgoing[m] & ~got[m]).sum(),
                            helper_only=(outgoing[m] & ~got[m]).sum(),
                            shooter_only=(got[m] & ~outgoing[m]).sum(),
                            contested=both[m].sum(),
                            contested_helper_first=(both[m] & (first[m] < second[m])).sum(),
                            contested_shooter_first=(both[m] & (second[m] < first[m])).sum(),
                            helper_rate=outgoing[m].mean(),
                            shooter_rate=got[m].mean(),
                            helper_after6=((first[m] > 6) & outgoing[m]).sum(),
                            median_helper_ticks=np.median(first[m & outgoing]) if (m & outgoing).any() else np.nan,
                        )
                    )

    distance = np.select([gap < 250, gap < 500, gap < 1000], ["lt250", "250_499", "500_999"], default="1000plus")
    summarize(
        "candidate",
        idx,
        e,
        a,
        b,
        dict(
            all=hit | ~hit,
            distance=distance,
            near_shooter=dist < 500,
            nearest=close,
            prior_fire=before,
            prior_hit=prior[:, 1] > 0,
            fresh=fresh,
            distance_fire=np.char.add(distance, np.where(before, "_fired", "_silent")),
        ),
    )
    events, start = np.unique(idx, return_index=True)
    assert (np.diff(idx) >= 0).all()
    summarize(
        "injury",
        events,
        r[events],
        np.minimum.reduceat(a, start),
        np.minimum.reduceat(b, start),
        dict(
            all=events >= 0,
            nearest_under250=nearest[events] < 250,
            any_prior_fire=np.logical_or.reduceat(before, start),
            all_fresh=np.logical_and.reduceat(fresh, start),
        ),
    )
    out = pd.DataFrame(rows)
    assert (out.helper_first + out.shooter_first + out.tied + out.neither == out.n).all()
    assert (out.helper_only + out.shooter_only + out.contested + out.neither == out.n).all()
    out.to_csv(OUT / "allyrace.csv", index=False)
    print(
        out.query("axis=='all' or (split=='scored' and axis in ['distance','prior_fire','fresh'])")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
