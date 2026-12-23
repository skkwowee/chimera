"""Independently reconstruct signed movement from site distance differences.
Audit nav artifacts against Euclidean displacement and straight-line site distances."""

import numpy as np
import pandas as pd
from crocoitefocusshift16 import approach, at, development, opening, prepare, sample
from crocoitemapscore16 import m


def audit(d, z, b, allowed, target):
    q, _ = opening(z)
    n = len(q)
    row = np.arange(n)

    def measure(h):
        a = at(z, h)[q]
        result = approach(d, dict(x=np.stack([a, a], 1), r=b["r"], live=np.ones((n, 10), bool)))
        return a, -850 * np.log(result.clip(1e-12))

    anchor, dist = measure(16)
    site = dist[row, b["j"], :, 0].argmin(1)
    start = dist[row, :, site] - dist[row, :, 1 - site]
    permit = np.ones((n, 10), bool)
    permit[row, b["i"]] = False
    permit[row, b["j"]] = False
    permit[:, 5:] &= start[:, 5:, 0] > 0
    np.testing.assert_array_equal(permit, allowed)
    checks = []
    for h in (128, 192, 256, 320):
        a, now = measure(h)
        alive = (a[:, :, 5] > 0) & (z["remaining"][q, None] >= h) & (z["plant"][q, None] > b["t"][:, None] + h)
        move = np.linalg.norm(a[:, :, :3] - anchor[:, :, :3], axis=2)
        current = now[row, :, site] - now[row, :, 1 - site]
        change = current - start
        change[:, 5:] *= -1
        keep = alive & permit & (move > 150)
        nav = change[:, :, 0] > 300
        line = change[:, :, 1] > 150
        checks.append(np.stack([keep & nav, keep & line, keep & nav & line], 2))
    check = np.stack(checks)
    pairs = check[1:] & check[:-1]
    outcomes = pairs.any(0)
    np.testing.assert_array_equal(target, outcomes[:, :, 0])
    lead = np.where(pairs[:, :, :, 0], np.array([192, 256, 320])[:, None, None] - 16, 99999).min(0)
    return outcomes, lead, site


def main():
    d = development()[0]
    z = sample()
    b, allowed, target, code, _ = prepare(d, z)
    outcomes, _, _ = audit(d, z, b, allowed, target)
    maps = d.iloc[b["r"]]["map"].to_numpy()
    rows = []
    for name in ["all", *np.unique(maps)]:
        use = np.ones(len(b["r"]), bool) if name == "all" else maps == name
        for side, part in (("t", slice(0, 5)), ("ct", slice(5, 10))):
            v = outcomes[use, part]
            rows.append(
                dict(
                    map=name,
                    side=side,
                    n=use.sum(),
                    eligible=allowed[use, part].sum(),
                    nav=v[:, :, 0].sum(),
                    line=v[:, :, 1].sum(),
                    both=v[:, :, 2].sum(),
                    joint_rounds=((code == 3) & use).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefocusverify.csv", index=False)


if __name__ == "__main__":
    main()
