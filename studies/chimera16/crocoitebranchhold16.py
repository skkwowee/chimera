"""First sampled yaw departure versus firing or dying first at injury.
Development only. Require the Onset held group. Fire and death are
exact demo events from tick zero. Turns are sampled every eight ticks
through +32, so an earlier undetected turn can precede a shot. Heading
is relative to the shooter's pre-hit location. No inferred hearing.
Support means firearm damage to the shooter by +128, not rescue.

Observed groups are descriptive. Compare within the same injury when
one teammate turns toward and another has no turn, shot or death. Both
must be alive in an ongoing round at +32. Outcomes here use +33..128.
This is a selected survival analysis, not an intervention comparison.
Average first across players in each group, then landmarks in each
round. For distance controls, aggregate all eligible pairs within each
injury before averaging. Range, yaw gap and movement thresholds use
pre-injury poses. Intervals resample series with assignments fixed. Alerts use
the highest probability at the first crossing per round. A turn score
forecasts yaw only, not support or advantage.
"""

import numpy as np
import pandas as pd
from crocoiteonsethead16 import FILE
from crocoiteonsetnet16 import at, events, k
from crocoiteonsetscore16 import data, e, g, m, masks, plans, scores, slot, targets


def main():
    d, z, bank = data(FILE)
    groups, yaw = masks(z)
    kept = groups["held"]
    y, turn = targets(z)
    actual = scores(y.astype(float), yaw)
    log = k.events()
    clock = (100 * z["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][:, None]

    def first(key):
        times = log[key]
        return np.append(times, 10**17)[np.searchsorted(times, clock)] - clock

    fire, dead = first("shot"), first("dead")
    first_time = np.minimum(turn, np.minimum(fire, dead))
    turned = (turn <= 32) & (turn < fire) & (turn < dead)
    toward = turned & (actual[:, :, 1] > 0)
    away = turned & ~toward
    fired = (fire <= 32) & (fire < turn) & (fire < dead)
    died = (dead <= 32) & (dead < turn) & (dead < fire)
    ties = (first_time <= 32) & ~(turned | fired | died)
    end = z["remaining"][:, None]
    waiting = (first_time > 32) & (end > 32)
    finished = (first_time > 32) & (end <= 32)
    branches = dict(toward=toward, away=away, fire=fired, death=died, tie=ties, hold=waiting, ended=finished)
    assert (sum(a.astype(int) for a in branches.values()) == 1).all()
    cnt = events(z)
    pair = (100 * z["r"][:, None].astype(np.int64) + 10 * np.arange(10) + z["i"][:, None]) * 10**7 + z["t"][:, None]
    aid = cnt("pair", 0, 128, pair) > 0
    late = cnt("pair", 32, 128, pair) > 0
    late_any = cnt("give", 32, 128) > 0
    loss = dead <= 128
    ownwin = d.win.to_numpy()[z["r"]] == (z["j"] < 5)
    names = ["shooter_hit", "late_shooter_hit", "late_any_hit", "death", "hit_survive", "side_win"]
    out = np.stack([aid, late, late_any, loss, aid & ~loss, np.broadcast_to(ownwin[:, None], aid.shape)], 2).astype(
        float
    )
    rows = []
    for scope in ("held", "near"):
        valid = groups[scope]
        for key, mask in branches.items():
            inside = valid & mask
            if not inside.any():
                continue
            r, reduce = plans(z, inside.any(1))["round"]
            v = reduce((out * inside[:, :, None]).sum(1) / inside.sum(1).clip(1)[:, None]).mean(0)
            print(scope, key, inside.sum(), len(r), v.round(5))
            rows.append(
                dict(
                    panel="branch",
                    scope=scope,
                    design=key,
                    n=len(r),
                    pairs=inside.sum(),
                    **dict(zip(names, v, strict=True)),
                )
            )
        for key, a, b in (
            ("toward_hold", toward, waiting),
            ("toward_away", toward, away),
            ("fire_hold", fired, waiting),
        ):
            active = valid & (dead > 32) & (end > 32)
            left, right = active & a, active & b
            ix = left.any(1) & right.any(1)
            if not ix.any():
                continue
            r, reduce = plans(z, ix)["round"]
            cols = [1, 2, 3]
            v = [reduce((out * h[:, :, None]).sum(1) / h.sum(1).clip(1)[:, None])[:, cols] for h in (left, right)]
            print(scope, key, len(r), v[0].mean(0), v[1].mean(0))
            g.summarize(
                rows, d.iloc[r].reset_index(drop=True), "shared", "observed", scope, key, [names[j] for j in cols], *v
            )

    pose = at(z, -1)
    source = pose[np.arange(len(turn)), z["i"], :3]
    dist = np.linalg.norm(pose[:, :, :3] - source[:, None], axis=2)
    motion = np.linalg.norm(pose[:, :, :3] - at(z, -16)[:, :, :3], axis=2)
    active = kept & (dead > 32) & (end > 32)
    a, l, h = np.where((active & toward)[:, :, None] & (active & waiting)[:, None, :])
    for name, dr, da, dm in (
        ("range", 300, 180, 1000),
        ("bearing", 300, 30, 1000),
        ("reach", 300, 30, 24),
        ("tight", 200, 20, 16),
    ):
        close = (
            (abs(dist[a, l] - dist[a, h]) <= dr)
            & (abs(abs(yaw[a, l]) - abs(yaw[a, h])) <= da)
            & (abs(motion[a, l] - motion[a, h]) <= dm)
        )
        b = a[close]
        r = np.unique(b)
        rr, reduce = plans(z, np.isin(np.arange(len(turn)), r))["round"]

        def average(w, reduce=reduce, b=b, close=close):
            val = out[b, w[close]][:, [1, 2, 3]]
            return reduce(
                np.column_stack(
                    [
                        np.bincount(b, weights=c, minlength=len(turn)) / np.bincount(b, minlength=len(turn)).clip(1)
                        for c in val.T
                    ]
                )
            )

        one, two = average(l), average(h)
        g.summarize(
            rows,
            d.iloc[rr].reset_index(drop=True),
            "matched",
            "observed",
            name,
            "toward_hold",
            [names[i] for i in (1, 2, 3)],
            one,
            two,
        )
        print(name, len(rr), one.mean(0), two.mean(0))

    for split in ("strict", "teams", "maps"):
        pred = scores(bank[split + "_full"], yaw)
        for q, label in ((0, "turn"), (1, "toward"), (4, "aid")):
            p = np.where(kept, pred[:, :, q], -1)
            for cut in (0.02, 0.05, 0.1) if q == 4 else (0.35, 0.45, 0.5):
                ids = e.first_crossing(z, p.max(1), cut)
                if not len(ids):
                    continue
                u = p[ids].argmax(1)
                hit = actual[ids, u, q] > 0
                n = len(ids)
                first_only = toward if q == 1 else turned
                lead = turn[ids[hit], u[hit]]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="held",
                        design=label,
                        cut=cut,
                        n=n,
                        eligible=len(np.unique(z["r"][kept.any(1)])),
                        hits=hit.sum(),
                        false=n - hit.sum(),
                        forecast=p[ids, u].mean(),
                        observed=hit.mean(),
                        median_s=np.median(lead) / 64 if q != 4 and hit.any() else np.nan,
                        first_turn=first_only[ids, u].sum(),
                        first_fire=fired[ids, u].sum(),
                        first_dead=died[ids, u].sum(),
                        shooter_contacts=aid[ids, u].sum(),
                        both=(hit & aid[ids, u]).sum(),
                        deaths=loss[ids, u].sum(),
                    )
                )
                if split == "strict" and q == 1 and cut == 0.35:
                    print(rows[-1])
                    for use in (hit & aid[ids, u], hit & ~aid[ids, u], ~hit):
                        sel = np.flatnonzero(use)
                        if not len(sel):
                            continue
                        a = sel[p[ids[sel], u[sel]].argmax()]
                        i, j = ids[a], u[a]
                        rr = d.iloc[z["r"][i]]
                        print(
                            rr.demo,
                            rr["round"],
                            z["t"][i],
                            slot(j),
                            slot(z["i"][i]),
                            p[i, j],
                            turn[i, j],
                            min(fire[i, j], 999),
                            min(dead[i, j], 999),
                            hit[a],
                            aid[i, j],
                            ownwin[i],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebranchhold.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
