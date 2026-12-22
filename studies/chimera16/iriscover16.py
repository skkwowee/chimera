"""Iris. Diagnostic prompted by the miss on dual casualties with help.
At the same nominated pair, when an extra player can see one opponent
use conditional independence given all other losses. Otherwise move
halfway toward the least possible overlap. Compare to always reducing
overlap or always using independence on those same visible cases.
Only the two-player interaction changes. Every other marginal remains
fixed, even conditional on each configuration of the other eight.
These hand rules were motivated by the strict results themselves.
All panels overlap. No new evidence from untouched data.
"""

import numpy as np
import pandas as pd
from heatherscore16 import (
    OUT,
    SPLITS,
    STATES,
    WEIGHTS,
    bootstrap,
    development,
    first,
    load,
    truth,
)
from iriscut16 import loss, sever
from irispair16 import pick, support
from irisscore16 import read


def limit(dist, a, c):
    # Group the column indices by the states of the other eight.
    mass = np.empty_like(dist)
    ids = np.arange(1024)
    assert ((a < 5) & (c >= 5)).all()
    for x, y in set(zip(a, c, strict=True)):
        k = np.flatnonzero((a == x) & (c == y))
        left, right = WEIGHTS[x], WEIGHTS[y]
        other = ids[(ids & (left + right)) == 0]
        cols = other[:, None, None] + np.array([[0, right], [left, left + right]])
        block = dist[k[:, None, None, None], cols]
        u = block.sum(2, keepdims=True)
        v = block.sum(3, keepdims=True)
        # Subtract exactly the smaller diagonal cell from each diagonal.
        delta = np.minimum(block[:, :, 0, 0], block[:, :, 1, 1])
        new = block + delta[:, :, None, None] * np.array([[-1, 1], [1, -1]])
        np.testing.assert_allclose(new.sum(2, keepdims=True), u, atol=1.0e-13)
        np.testing.assert_allclose(new.sum(3, keepdims=True), v, atol=1.0e-13)
        mass[k[:, None, None, None], cols] = new
    np.testing.assert_allclose(mass @ STATES, dist @ STATES, atol=1.0e-13)
    np.testing.assert_allclose(mass.sum(1), 1)
    return mass


def main():
    z, v = load()
    d = development()[0]
    t = truth(z, v)
    rows = []
    for s in SPLITS:
        i, p = read(z, s, "cross")
        a, c, strength = pick(z, s, i)
        visible, cover, _, _ = support(z, i, a, c)
        b = np.flatnonzero(visible)
        a, c, helping = a[b], c[b], cover[b].any(1)
        r = z["r"][i[b]]
        with np.load(OUT / f"heatherprice-{s}-local.npz") as f:
            np.testing.assert_array_equal(i, f["idx"])
            args = t["code"][i[b]], f["access"][b], d.win.to_numpy(float)[r], f["surface"][b]
        dist = p["dist"][b]
        flat = sever(dist, a, c)
        low = limit(dist, a, c)
        mid = (dist + low) / 2
        aware = np.where(helping[:, None], flat, mid)
        y = args[0]
        both = STATES[y, a] * STATES[y, c]
        mask = STATES[:, a].T * STATES[:, c].T

        def evaluate(q, args=args, mask=mask, both=both):
            res, _, _ = loss(q, *args)
            risk = (q * mask).sum(1)
            res["both"] = (risk - both) ** 2
            return res, risk

        scopes = dict(
            seen=np.arange(len(r)),
            third=np.flatnonzero(helping),
            solo=np.flatnonzero(~helping),
            first=first(r, z["tick"][i[b]], -i[b]),
        )
        model, risk = evaluate(aware)
        for group, k in scopes.items():
            stats = bootstrap(d, r[k])
            for key, q in dict(cross=dist, exclusive=low, half=mid, independent=flat).items():
                base, alt = evaluate(q)
                for task, rate in model.items():
                    delta = base[task][k] - rate[k]
                    rows.append(
                        dict(
                            split=s,
                            scope=group,
                            ref=key,
                            task=task,
                            n=len(k),
                            base=base[task][k].mean(),
                            score=rate[k].mean(),
                            **stats(delta),
                            both_obs=both[k].mean(),
                            both_pred=risk[k].mean(),
                            both_ref=alt[k].mean(),
                        )
                    )
    out = pd.DataFrame(rows)
    print(out.query('scope=="seen" and ref=="cross" and task=="full"').to_string(index=False))
    out.to_csv(OUT / "iriscover.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
