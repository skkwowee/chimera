"""Quiet preplant pairs. Coarsened exact matching for demo footsteps.
Select the nearest live opponent before examining their emission.
Silence concerns that opponent only and requires covered demos.
Compare current step vs no current step, then lagged step vs no
lagged step among currently silent emitters. Neither is causal.

After 32 ticks since impact require no listener shot or damage,
no current enemy line, no line to that opponent at impact and
under 3 degrees of absolute yaw change at each of the last two
8-tick increments. Fixed subset here means feet nearly fixed
under 8 units displacement in the last quarter second. Score the
first 12-degree change in absolute gap to the frozen bearing at
8-tick samples through the next 32 ticks. Death and early endings
before crossing are negatives. The endpoint and hit measures
use the original Echo pair definitions.

Each round has unit weight within a slice before matching.
Strata use side, bearing magnitude, distance and listener travel.
Motion adds emitter travel in each of two windows. Fine halves both motion bin widths. Phase also
matches round time. Strata are weighted by harmonic overlap.
Bootstrap resamples series and recomputes overlap in every draw.
"""

import numpy as np
import pandas as pd
from crocoiteechopair16 import development, m, poses, prepare, sample, wrap


def overlap(d, r, strata, group, y):
    _, s = np.unique(d.series.to_numpy()[r], return_inverse=True)
    _, c = np.unique(strata, axis=0, return_inverse=True)
    _, inv, n = np.unique(r, return_inverse=True, return_counts=True)
    w = 1 / n[inv]
    q = 2 * c + group.astype(int)
    length = 2 * (1 + c.max())

    def rates(weight):
        mass = np.bincount(q, weight, minlength=length).reshape(-1, 2)
        den = mass.sum(1)
        other = mass[:, ::-1] / np.where(den[:, None] > 0, den[:, None], 1)
        rw = weight * other.ravel()[q]
        total = np.bincount(group.astype(int), rw, minlength=2)
        score = np.stack([np.bincount(group.astype(int), rw * b, minlength=2) for b in y.T], 1)
        return score / total[:, None], rw

    rates_main, weight = rates(w)
    draws = []
    rng = np.random.default_rng(307)
    k = s.max() + 1
    for draw in rng.multinomial(k, np.full(k, 1 / k), size=500):
        result, _ = rates(w * draw[s])
        draws.append(result[1] - result[0])
    bounds = np.nanquantile(draws, [0.025, 0.975], axis=0)
    keep = weight > 0
    return (
        rates_main,
        bounds,
        dict(
            pairs=len(r),
            kept=keep.sum(),
            step_pairs=(group & keep).sum(),
            rounds=len(np.unique(r[keep])),
            series=len(np.unique(s[keep])),
            overlap_mass=weight.sum(),
        ),
    )


def main():
    d = development()[0]
    z = sample()
    r, i, j, y, x, v = prepare(d, z)
    a = x["base"]
    off, p = poses(z)
    at = z["r"][r]
    with np.load(m.OUT / "demosound-local.npz") as f:
        covered = f["available"][at].astype(bool)
    past = p[r[:, None], np.searchsorted(off, [16, 24, 32]), i[:, None], 3]
    still = (abs(wrap(np.diff(past, axis=1))) < 3).all(1)
    now = z["x"][:, 2]
    dx = now[r, j, :2] - now[r, i, :2]
    bearing = np.rad2deg(np.arctan2(dx[:, 1], dx[:, 0]))
    nextpose = p[r[:, None], np.searchsorted(off, [40, 48, 56, 64]), i[:, None]]
    gap = a[:, 4, None] - abs(wrap(bearing[:, None] - nextpose[:, :, 3]))
    turns = np.where(nextpose[:, :, 5] > 0, gap, 0)
    first = np.where(abs(turns) >= 12, np.arange(4), 4).min(1)
    delta = np.c_[turns, np.zeros(len(r))][np.arange(len(r)), first]
    outcomes = np.c_[
        delta >= 12, delta <= -12, abs(delta) >= 12, np.sign(delta), y[:, 0], y[:, 2], a[:, 24], a[:, 26], a[:, 6]
    ]
    names = ["toward", "away", "any", "net", "endpoint", "hit", "source_travel32", "source_travel16", "distance"]
    valid = covered & still & (v[:, 0] == 0) & (a[:, 6] >= 100)
    group = v[:, 1] > 0
    close = a[:, 6] <= 1100
    cohorts = dict(
        near=close,
        fixed=close & (a[:, 25] < 8),
        far=~close,
        lag=close & ~group & (v[:, 2] == 0),
        fresh=close & (v[:, 2] == 0) & (v[:, 3] == 0),
    )
    base = np.c_[i < 5, a[:, 4] // 45, a[:, 6] // 400, a[:, 25] >= 8]
    move = np.c_[base, a[:, 24] // 35, a[:, 26] // 25]
    forms = dict(
        raw=np.zeros((len(r), 1)),
        base=base,
        motion=move,
        fine=np.c_[base, a[:, 24] // 17.5, a[:, 26] // 12.5],
        phase=np.c_[move, a[:, 31] // 45],
    )
    rows = []
    for key, mask in cohorts.items():
        g = v[:, 3] > 0 if key == "lag" else group
        use = mask & valid
        for name, cells in forms.items():
            rates, ci, meta = overlap(d, at[use], cells[use], g[use], outcomes[use])
            for col, endpoint in enumerate(names):
                b, t = rates[:, col]
                rows.append(
                    dict(
                        scope=key,
                        match=name,
                        endpoint=endpoint,
                        **meta,
                        step=t,
                        silent=b,
                        difference=t - b,
                        low=ci[0, col],
                        high=ci[1, col],
                    )
                )
            print(key, name, meta["kept"], meta["step_pairs"], np.round(rates[:, 0], 4), np.round(ci[:, 0], 4))
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteonsetsilent.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
