"""Can the shooter's teammates contest the victim's potential traders?

Pulse +16 clock. Predict a trade by +128. Fit one logistic risk per
living candidate and sum the mutually exclusive outcomes (clip to one).
Baseline includes candidate engagement and the original duel, plus
number and proximity of the shooter's living teammates. Add incoming
pressure on that candidate from those teammates. Wrong rotates cover
among living trader candidates, preserving its within-fight distribution.
Stale substitutes -1 geometry at fixed +16 membership. Unscreened
retains static wall blockage, omitting smoke and flash gating.

The finish refit is retrospective: selecting on the shooter subsequently
killing the victim cannot inform unconditional deployment. Likewise
descriptive differences do not identify effects of playing cover.
"""

import numpy as np
import pandas as pd
from crocoiteonsetnet16 import rays, rotate
from crocoiterelaytrade16 import at, degrees, development, duel, exchange, g, m, plans, prepare, refresh, sample, setup


def features(z):
    arms, masks, _ = prepare(z)
    candidate = masks["all"]
    r, u = np.where(candidate)
    i = z["i"][r]
    slot = np.arange(10)
    old = at(z, -1)
    now = at(z, 16)
    guard = (slot // 5 == i[:, None] // 5) & (slot != i[:, None]) & (now[r, :, 5] > 0)
    dist = np.linalg.norm(now[r, :, :3] - now[r, i, None, :3], axis=2)
    base = np.c_[arms["full"], duel(z)[r], guard.sum(1), (np.exp(-dist / 600) * guard).max(1)]
    # Rotate the entire cover relation while preserving each candidate's
    # own alignment to the shooter and initial duel features.
    other = rotate(candidate)[r, u]
    lookup = np.full(candidate.shape, -1, int)
    lookup[r, u] = np.arange(len(r))
    wrong = lookup[r, other]
    assert (wrong >= 0).all() and ((other != u) == (candidate.sum(1)[r] >= 2)).all()

    def pressure(a, ray, utility=True):
        clear, smoke = ray[r, :, u].transpose(2, 0, 1)
        valid = guard & (clear if utility else (clear | smoke))
        if utility:
            valid &= a[r, :, 14] <= 0
        gap = degrees(a)[r, :, u]
        aim = np.exp(-gap / 12) * valid
        distance = np.linalg.norm(a[r, :, :3] - a[r, u, None, :3], axis=2)
        return np.c_[valid.sum(1), aim.max(1), aim.sum(1), (aim * np.exp(-distance / 850)).max(1)]

    fresh = refresh(z)[:, 1]
    p = pressure(now, fresh)
    designs = {
        "base": base,
        "full": np.c_[base, p],
        "wrong": np.c_[base, p[wrong]],
        "stale": np.c_[base, pressure(old, rays(z)[:, 2])],
        "unscreened": np.c_[base, pressure(now, fresh, False)],
    }
    # Is the candidate already facing a visible shooter, with at least
    # one living defender? Contrast defender aim within 20 degrees.
    ready = fresh[r, u, i, 0] & (degrees(now)[r, u, i] <= 30) & (now[r, u, 14] <= 0) & guard.any(1)
    covered = p[:, 1] >= np.exp(-20 / 12)
    return candidate, designs, ready, covered, guard.any(1)


def main():
    z = sample()
    d = development()[0]
    b, use, _ = setup(z)
    candidate, designs, ready, covered, defended = features(z)
    r, u = np.where(candidate)
    credit, finish = exchange(z)
    credit &= candidate
    assert use[r].all()
    assert (credit.sum(1) <= 1).all()
    y = credit[r, u].astype(float)
    trade = credit[use].any(1)
    sizes = candidate[use].sum(1)
    has_guard = np.zeros(len(use), bool)
    has_guard[r] = defended
    rows = []
    for panel, mask in (("all", use), ("finish", use & finish)):
        units = plans(b, mask[use])
        units["multi"] = plans(b, mask[use] & has_guard[use] & (sizes >= 2))["round"]
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            ps = {}
            for key, x in designs.items():
                if split != "strict" and key in ("stale", "unscreened"):
                    continue
                p = np.zeros(candidate.shape)
                for tr, te in zip(*cv, strict=True):
                    train = tr[r] & mask[r]
                    test = te[r] & mask[r]
                    a, st = m.transform(x, train)
                    beta = m.logistic(a, y[train], penalty=65)
                    p[r[test], u[test]] = m.expit(st(x[test]) @ beta)
                ps[key] = p
            for scope, (rr, reduce) in units.items():
                meta = d.iloc[rr].reset_index(drop=True)
                err = {}
                for k, p in ps.items():
                    team = p[use].sum(1).clip(0, 1)
                    individual = ((p[use] - credit[use]) ** 2).sum(1) / sizes.clip(1)
                    err[k] = reduce(np.c_[(team - trade) ** 2, individual])
                for k, v in err.items():
                    if k != "full":
                        g.summarize(
                            rows, meta, panel, split, scope, k + "_vs_full", ["trade", "identity"], v, err["full"]
                        )
                if scope == "round":
                    print(panel, split, len(rr), {k: v.mean(0).round(6).tolist() for k, v in err.items()})
            if split == "strict":
                for label, sel in (("covered", covered), ("open", ~covered)):
                    take = mask[r] & ready & sel
                    if not take.any():
                        continue
                    ids = np.flatnonzero(take)
                    rr, inv = np.unique(z["r"][r[ids]], return_inverse=True)

                    def avg(a, ids=ids, inv=inv):
                        return (np.bincount(inv, weights=a[ids]) / np.bincount(inv)).mean()

                    rows.append(
                        dict(
                            panel=panel,
                            split=split,
                            scope=label,
                            design="ready",
                            endpoint="rate",
                            n=len(rr),
                            candidates=len(ids),
                            observed=avg(y),
                            baseline=avg(ps["base"][r, u]),
                            forecast=avg(ps["full"][r, u]),
                        )
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitetempocover.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
