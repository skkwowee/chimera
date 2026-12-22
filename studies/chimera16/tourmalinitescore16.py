"""Tourmalinite. Compare all-age forecasts at the same +32 decision.

Bridge versus the simpler win-only residual on the same features
and versus conversion using linked counts. Hybrid logit substitution
isolates where the difference between a graph model and its solo
control enters. It does not measure player impact. Within each team,
separate the injury pair from everyone else, then swap each group
of action contributions in all 24 orders. Strict, development only.
"""

from math import comb

import numpy as np
import pandas as pd
from scipy.special import expit
from tourmalinitebridge16 import MAIN, SPLITS, TEST, path
from tourmaliniteprice16 import OUT, actors, bank, bootstrap, common, development, joint, prices, read, team
from tourmaliniteprice16 import path as linked


def sources(z, s):
    y = read(z, linked(s, "route"))
    q = joint(z, y)[0]
    design = common(z)
    _, rate = prices(z, s, design)
    _, future = prices(z, s, design, (3, 4, 5, 9, 10, 11))
    return dict(current=rate(q), project=future(q, actors(y)[:, :, 12:]))


def compare(z, s):
    allp = {}
    raw = {}
    for k in MAIN + (TEST if s == "strict" else ()):
        p = read(z, path(s, k))
        raw[k] = p
        allp[k] = p[:, :, 0].mean(0)
        if k not in ("direct", "multi"):
            np.testing.assert_allclose(expit(p[:, :, 2] + p[:, :, 3:].sum(2)), p[:, :, 0], atol=2e-6)
    allp["logistic"] = expit(raw["bridge"][0, :, 1])
    allp.update(sources(z, s))
    return allp, raw


def allocation(z, raw, stat, rows):
    u = raw["solo"]
    v = raw["bridge"]
    np.testing.assert_array_equal(u[:, :, 1:3], v[:, :, 1:3])
    side = team(z)
    slot = np.arange(10)[None, :]
    victim = slot == z["v"][:, None]
    shooter = slot == z["ten_k"][:, None]
    group = [victim, shooter, side[0] & ~victim, side[1] & ~shooter]
    np.testing.assert_array_equal(np.stack(group).sum(0), z["ten_live"].astype(int))
    live = z["ten_live"]
    assert not u[:, :, 3:][:, ~live].any() and not v[:, :, 3:][:, ~live].any()
    cost = []
    for i in range(16):
        mask = np.logical_or.reduce([m & bool(i & (1 << j)) for j, m in enumerate(group)])
        q = expit(u[:, :, 2] + np.where(mask[None], v[:, :, 3:], u[:, :, 3:]).sum(2)).mean(0)
        cost.append((q - z["win"]) ** 2)
    effects = []
    for j in range(4):
        b = 1 << j
        effects.append(sum((cost[k] - cost[k + b]) / (4 * comb(3, k.bit_count())) for k in range(16) if not k & b))
    np.testing.assert_allclose(sum(effects), cost[0] - cost[-1], atol=1.0e-10)
    effects.extend([effects[0] + effects[1], effects[2] + effects[3]])
    for name, d in zip(("victim", "shooter", "helpers", "opponents", "pair", "others"), effects, strict=True):
        rows.append(
            dict(
                split="strict", model="role", ref=name, n=len(d), base=cost[0].mean(), score=cost[-1].mean(), **stat(d)
            )
        )


def main():
    z = bank()
    y = z["win"]
    stat = bootstrap(development()[0], z["r"])
    rows = []
    for s in SPLITS:
        allp, raw = compare(z, s)
        if s == "strict":
            allocation(z, raw, stat, rows)
        for ref, q in allp.items():
            for k in ("bridge", "direct", "project"):
                if k == ref or (k != "bridge" and ref not in ("logistic", "multi", "direct", "current", "casualty")):
                    continue
                p = allp[k]
                a = (q - y) ** 2
                b = (p - y) ** 2
                rows.append(
                    dict(
                        split=s,
                        model=k,
                        ref=ref,
                        n=len(y),
                        base=a.mean(),
                        score=b.mean(),
                        expected=p.mean(),
                        observed=y.mean(),
                        **stat(a - b),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tourmalinitescore.csv", index=False, float_format="%.10f")
    print(df.query("model=='bridge' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
