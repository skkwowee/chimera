"""Quince. Matched strict development calls and retrospective advantage.

At first pause in a round either policy reaches .25 each names an
actor, first opponent and damage direction. The actor needs a quiet
second. Compare after dropping direction or dropping both opponent
and direction while keeping the original nomination. Also compare
first calls where the exact nominees differ. Intervals condition on
fitted policies. No held calls, outcomes or prices used in fitting.

Separately take just the Paths call, first at .25. Freeze the nominated
actor and evaluate the result of their actual first exchange with
ANY opponent. Partition retrospectively, comparing actual wins for the
actor's side to its frozen pre-exchange Sumac chance. No outcome is
used for issuing the call. These are selected histories with unresolved
differences in timing, gear and positioning, not effects of actions.
"""

import numpy as np
import pandas as pd
from birchflow16 import load
from cedarview16 import first
from history16 import OUT, development
from irokobank16 import BANK
from quincebank16 import FILE
from quincenet16 import path
from rotateroute16 import bootstrap


def main():
    d = development()[0]
    with np.load(BANK) as f:
        r, g, clock, won = [f[k] for k in ("r", "g", "clock", "won")]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], r)
        outcome = f["contact"]
        fate = f["end"]
        reply = f["answer"]
        lag = f["lag"]

    def take(key):
        with np.load(path("strict", "full" if key == "direct" else key)) as f:
            np.testing.assert_array_equal(f["r"], r)
            p = f["pred"]
        joint = p[..., 24:34] if key == "direct" else p[..., 4:14] + p[..., 14:24]
        v = joint.reshape(len(r), 100)
        return v.max(1), v.argmax(1)

    methods = {k: take(k) for k in ("full", "direct", "flat", "zero", "switch", "heading", "apart", "no_angle")}
    rows = []

    def first_call(active):
        z = np.flatnonzero(active)
        return z[first(g[z], clock[z], -z)]

    for ref, key in [
        ("direct", "full"),
        ("apart", "full"),
        ("no_angle", "full"),
        ("zero", "flat"),
        ("full", "flat"),
        ("switch", "flat"),
        ("heading", "flat"),
    ]:
        a, i = methods[ref]
        b, j = methods[key]
        common = first_call(np.maximum(a, b) >= 0.25)
        for scope, z in (("common", common), ("different", common[i[common] != j[common]])):
            if not len(z):
                continue
            boot = bootstrap(d, r[z])

            def result(k, z=z):
                y = outcome[z, k[z] // 10]
                return (y == k[z] % 10, (y < 10) & (y % 5 == k[z] % 5), y < 10)

            for task, u, v in zip(["named", "pair", "actor"], result(i), result(j), strict=True):
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        model=key,
                        ref=ref,
                        n=len(z),
                        hits=v.sum(),
                        base_hits=u.sum(),
                        **boot(v.astype(float) - u),
                    )
                )
    p, k = methods["flat"]
    z = first_call(p >= 0.25)
    ix = z, k[z] // 10
    label = outcome[ix]
    active = label < 10
    made = label < 5
    hurt = active & ~made
    traded = fate[ix] >= 4
    alive = lag[ix] == 999
    t = ix[1] < 5
    y = won[z] == t
    sumac = load("sumacblend-strict-clock", r, "average")[0][z]
    estimate = np.where(t, sumac, 1 - sumac)
    groups = dict(
        all=z >= 0,
        exact=label == k[z] % 10,
        other=~active,
        deal=made,
        take=hurt,
        deal_hold=made & alive,
        deal_die=made & ~alive,
        take_hold=hurt & alive,
        take_die=hurt & ~alive,
        answered=made & reply[ix],
        unanswered=made & ~reply[ix],
        return_hit=hurt & reply[ix],
        no_return=hurt & ~reply[ix],
        trade=traded,
        own_trade=fate[ix] == 4,
        enemy_trade=fate[ix] == 5,
    )
    for key, mask in groups.items():
        if not mask.any():
            continue
        rows.append(
            dict(
                scope="realized",
                task="win",
                model=key,
                n=mask.sum(),
                hits=y[mask].sum(),
                rate=y[mask].mean(),
                before=estimate[mask].mean(),
                **bootstrap(d, r[z][mask])(y[mask] - estimate[mask]),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "quincepolicy.csv", index=False, float_format="%.9f")
    print(df.query("scope=='common' and task=='named'").dropna(axis=1).to_string(index=False))


if __name__ == "__main__":
    main()
