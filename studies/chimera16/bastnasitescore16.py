"""Bastnasite. Do learned early odds improve joint estimates of deaths?

Primary is the strongest four-outcome active pair at impact, versus
the shared fixed penalty. Also score losing a player in ticks 1 to
79 and the identity of the opposing gun killer. Estimate round prices
using the two earlier conversions, both fixed for every comparison.
Report the effect of falling back to the original unadjusted model
when a clock has no active lines. Spectator-only development data.
"""

import numpy as np
import pandas as pd
from allaniteforce16 import path as prior
from allaniteledger16 import cached
from allanitescore16 import OUT, SPLIT, bank, boot, groups, old, read, score
from allanitewin16 import willow
from bastnasitenet16 import MAIN, TEST, path


def baseline(z, s):
    original = read(z, s, "original")
    with np.load(old(s, "joint")) as f:
        cause = f["pred"][:, 1024:1144].reshape(-1, 10, 2, 6)
        original["early"] = cause[:, :, 0].sum(2)
        original["gun"] = cause[:, :, 0, :5]
    return original


def measure(z, p, rates, table):
    q = score(z, p, *rates)
    live = z["t"]["live"]
    y = z["labels"]["who"]
    a = live.sum(1)
    if "early" in p:
        q["early"] = (((p["early"] - (y < 6)) ** 2) * live).sum(1) / a
        q["gun"] = (((p["gun"] - (y[..., None] == np.arange(5))) ** 2).sum(2) * live).sum(1) / a
        q["early_n"] = (p["early"] * live).sum(1)
    q["pure"] = ((p["count"] * table).sum(1) - z["y"]) ** 2
    return q


def study(name, main, tests, where, anchor="learn"):
    z = bank()
    masks = groups(z)
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        rates = cached(z, s)
        table, base, direct = willow(z, s)
        pred = read(z, s, anchor, where)
        full = measure(z, pred, rates, table)
        original = baseline(z, s)
        np.testing.assert_allclose(base, (original["count"] * table).sum(1), atol=2e-6)
        plain = read(z, s, "plain", prior)
        modes = ("plain", "original") + main[1:] + (tests if s == "strict" else ())
        for k in modes:
            if k == "original":
                other = original
            elif k == "plain":
                other = plain
            else:
                other = read(z, s, k, where)
            if k == "fixed":
                for col in ("death", "count", "both", "set_loss"):
                    np.testing.assert_allclose(other[col], plain[col], atol=2e-6)
            against = measure(z, other, rates, table)
            for group, i in masks.items():
                if k in tests and group not in ("all", "active", "empty", "multiple"):
                    continue
                for task, val in against.items():
                    if task in ("actual", "direct") or (
                        task in ("peak", "survive", "lines") and group in ("all", "first_all", "empty")
                    ):
                        continue
                    a, b = full[task][i], val[i]
                    rows.append(
                        dict(
                            split=s,
                            scope=group,
                            model=anchor,
                            ref=k,
                            task=task,
                            n=len(i),
                            score=a.mean(),
                            base=b.mean(),
                            **stats[group](b - a),
                        )
                    )
        for group, i in masks.items():
            for task, ref in (("win", full["direct"]), ("pure", (direct - z["y"]) ** 2)):
                a, b = full[task][i], ref[i]
                rows.append(
                    dict(
                        split=s,
                        scope=group,
                        model=anchor,
                        ref="direct",
                        task=task,
                        n=len(i),
                        score=a.mean(),
                        base=b.mean(),
                        **stats[group](b - a),
                    )
                )
        ref = measure(z, original, rates, table)
        for group in ("all", "first_all"):
            i = masks[group]
            for task in ("counts", "sets", "death", "win", "pure", "reply", "early"):
                b = ref[task][i]
                a = np.where(z["mask"][i].any(1), full[task][i], b)
                rows.append(
                    dict(
                        split=s,
                        scope=group,
                        model="route",
                        ref="original",
                        task=task,
                        n=len(i),
                        score=a.mean(),
                        base=b.mean(),
                        **stats[group](b - a),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10f")
    print(out.query("scope=='active' and ref=='plain' and task=='peak'").to_string(index=False))


if __name__ == "__main__":
    study("bastnasitescore", MAIN, TEST, path)
