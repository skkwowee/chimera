"""Bastnasite. Exact count substitution in the Bayberry round model.

Compare the learned impact distribution to original forecasts using
the same conditional prices, C4 and first-clock policy. Additional
views suppress the update on quiet clocks, halve the change on all
clocks, or replace only the magnitude or the signed direction of
future losses. Direction is which side loses more given the total and
absolute difference. At an unsupported reversed outcome the original
mass was zero and both laws assign all mass to the supported side.
Equal impact weights. Spectator-only development data.
"""

import numpy as np
import pandas as pd
from allaniteforce16 import path as fixed
from allanitescore16 import OUT, SPLIT, bank, boot, groups, read
from bastnasitebay16 import path as table
from bastnasitenet16 import path


def combine(large, sign):
    rev = np.arange(36).reshape(6, 6).T.ravel()
    p = large + large[:, rev]
    q = sign + sign[:, rev]
    out = p * np.divide(sign, q, out=np.full_like(q, 0.5), where=q > 0)
    np.testing.assert_allclose(out.sum(1), 1, atol=2e-6)
    return out


def price(z, s):
    with np.load(table(s)) as f:
        for k in ("r", "e"):
            np.testing.assert_array_equal(f[k], z["t"][k])
        active = f["active"]
        cost = f["cost"]
        base = f["bay"]
        direct = f["base"]
        ground = f["free"]

    def total(p):
        assert (p * ~active).sum(1).max() < 1e-7
        return (cost * p).sum(1)

    b = read(z, s, "original")["count"]
    q = read(z, s, "learn", path)["count"]
    plain = read(z, s, "plain", fixed)["count"]
    np.testing.assert_allclose(total(b), base, atol=2e-6)
    current = total(q)
    return dict(
        learn=current,
        original=base,
        direct=direct,
        fixed=total(plain),
        half=(base + current) / 2,
        route=np.where(z["mask"].any(1), current, base),
        magnitude=total(combine(q, b)),
        direction=total(combine(b, q)),
    ), ground


def main():
    z = bank()
    masks = groups(z)
    rows = []
    for s in SPLIT:
        models, ground = price(z, s)
        masks["ground"] = np.flatnonzero(ground)
        for scope, i in masks.items():
            stat = boot(z, i)
            y = z["y"][i]
            for k, refs in dict(
                learn=("original", "fixed", "direct", "direction", "magnitude"),
                direction=("original",),
                magnitude=("original",),
                half=("original",),
                route=("original",),
            ).items():
                pred = models[k][i]
                err = (pred - y) ** 2
                for ref in refs:
                    old = (models[ref][i] - y) ** 2
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            model=k,
                            ref=ref,
                            n=len(i),
                            score=err.mean(),
                            base=old.mean(),
                            mean=pred.mean(),
                            rate=y.mean(),
                            **stat(old - err),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bastnasiteprice.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and model=='learn' and ref=='original'").to_string(index=False))


if __name__ == "__main__":
    main()
