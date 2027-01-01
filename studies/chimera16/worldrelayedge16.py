"""Who kills the exposed helper? Fixed-clock development diagnostics."""

import numpy as np
import pandas as pd
from worldrelayland16 import OUT, degrees, run


def main():
    rows = []

    def evaluate(clock, d, lead, i, pose, helpers, others, clear, death, trader, log, series, sample):
        tick = d.clock.to_numpy() + lead + clock
        gun = np.zeros_like(clear)
        hurt = np.zeros_like(clear)
        fire = np.zeros_like(helpers)
        for k, key in enumerate(d.key):
            lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
            _, t, a, v, g, kind, hp = log[lo:hi].T
            dt = t - tick[k]
            recent = (dt > -32) & (dt <= 0) & (a >= 0) & (a < 10)
            shot = recent & (kind == 2) & (g == 1)
            fire[k, a[shot]] = True
            valid = (a >= 0) & (a < 10) & (v >= 0) & (v < 10)
            hit = valid & recent & (kind == 0) & (hp > 0)
            hurt[k, a[hit], v[hit]] = True
            kill = valid & (kind == 1) & (g == 1) & (dt > 0) & (dt <= 64)
            gun[k, a[kill], v[kill]] = True
        edge = others[:, :, None] & helpers[:, None, :]
        actual = edge & gun & ~trader[:, None, :] & (death[:, None, :] <= clock + 64)
        miss = helpers & ~trader & (death <= clock + 64)
        original = gun[np.arange(len(i)), i, :] & miss
        assert (actual.sum(1) + original <= miss).all()
        angle = degrees(pose)
        distance = np.linalg.norm(pose[:, :, None, :3] - pose[:, None, :, :3], axis=-1)
        for group, mask in [
            ("all", helpers),
            ("multi_helper", helpers & (helpers.sum(1) > 1)[:, None]),
            ("unhurt", helpers & ~hurt.any(1)),
        ]:
            selected = edge & mask[:, None, :] & clear
            exposed = selected.any(1)
            exact = (selected & actual).any(1)
            if clock == 64 and group == "multi_helper":
                assert exposed.sum() == 191 and (exposed & miss).sum() == 61
            rows.append(
                dict(
                    clock=clock,
                    group=group,
                    helpers=mask.sum(),
                    eligible_deaths=(mask & miss).sum(),
                    eligible_other_gun=(mask & actual.any(1)).sum(),
                    flags=exposed.sum(),
                    deaths=(exposed & miss).sum(),
                    original=(original & exposed).sum(),
                    same=exact.sum(),
                    different=(exposed & actual.any(1) & ~exact).sum(),
                    median_ticks=np.median((death - clock)[exact]),
                    late=(exact & (death > clock + 16)).sum(),
                )
            )
        # Keep the same helper and clock, choose one alternative opponent using only pre-clock information.
        k, a, v = np.where(edge & clear)
        candidates = others[k] & ~clear[k, :, v]
        diff = np.abs(np.log((distance[k, :, v] + 1) / (distance[k, a, v, None] + 1)))
        turn = np.abs(angle[k, :, v] - angle[k, a, v, None])
        same_fire = fire[k] == fire[k, a, None]
        same_hurt = hurt[k, :, v] == hurt[k, a, v, None]
        cost = diff + turn / 30
        for group, allowed in [
            ("paired", candidates),
            ("matched", candidates & same_fire & same_hurt & (turn <= 30) & (diff <= np.log(2))),
        ]:
            ok = allowed.any(1)
            b = np.where(allowed, cost, np.inf).argmin(1)
            real = actual[k, a, v] & ok
            alt = actual[k, b, v] & ok
            assert not (real & alt).any()
            delta = np.bincount(series[k], weights=real.astype(int) - alt.astype(int), minlength=sample.shape[1])[
                sample
            ].sum(1)
            rows.append(
                dict(
                    clock=clock,
                    group=group,
                    pairs=ok.sum(),
                    ties=(ok & ~real & ~alt).sum(),
                    real=real.sum(),
                    alt=alt.sum(),
                    low=np.quantile(delta, 0.025),
                    high=np.quantile(delta, 0.975),
                )
            )

    run(evaluate)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "worldrelayedge16_counts.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
