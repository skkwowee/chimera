"""Allanite. Transfer alternative casualty laws to Willowfin's original prices.

Preserve fitted count prices and data folds. Switch to the new estimate
only when at least one line is active. No selection by observed kills
or trading. The routed estimate was inspired by poorer count scores in
quiet pauses. Spectator development only.
"""

import numpy as np
import pandas as pd
from allaniteforce16 import path
from allanitescore16 import OUT, SPLIT, bank, boot, groups, read, v


def willow(z, s):
    with np.load(OUT / f"willowfinvalue-{s}-local.npz") as f:
        for k in ("r", "e"):
            np.testing.assert_array_equal(f[k], z["t"][k])
        basis = np.unique(v.STATE, return_index=True)[1]
        cost = f["price"][:, basis]
        previous = f["pure"]
        direct = f["objective"]
    return cost, previous, direct


def main():
    z = bank()
    masks = groups(z)
    use = z["mask"].any(1)
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        table, base, direct = willow(z, s)
        orig = read(z, s, "original")
        np.testing.assert_allclose((orig["count"] * table).sum(1), base, atol=2e-6)
        old = (base - z["y"]) ** 2
        for name in ("active", "bias", "share", "plain"):
            p = read(z, s, name, path) if name in ("share", "plain") else read(z, s, name)
            current = (p["count"] * table).sum(1)
            for rule, est in dict(
                full=current, active=np.where(use, current, base), half=(current + direct) * 0.5
            ).items():
                err = (est - z["y"]) ** 2
                for tag, i in masks.items():
                    if rule != "full" and tag not in ("all", "first_all"):
                        continue
                    for ref, prev in dict(original=old, direct=(direct - z["y"]) ** 2).items():
                        rows.append(
                            dict(
                                split=s,
                                scope=tag,
                                model=name,
                                rule=rule,
                                ref=ref,
                                n=len(i),
                                score=err[i].mean(),
                                base=prev[i].mean(),
                                mean=est[i].mean(),
                                rate=z["y"][i].mean(),
                                **stats[tag](prev[i] - err[i]),
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allanitewin.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and rule=='full' and scope=='all' and ref=='original'").to_string(index=False))


if __name__ == "__main__":
    main()
