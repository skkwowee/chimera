"""Can the five-second state improve a win forecast at the original pause?

Hold Wake's blended sequence probabilities fixed and combine with predicted
site distributions. Price all 203 possibilities using held logistic models.
Product uses independent assignments. Couple adds the training association
between the two states with both marginals then restored. Late switches the
predicted opening time but preserves trade and survival. Switch exchanges
the two site states with a nearby carrier. These controls do not assert
physical feasibility. Compare the forecasts with the matched direct model.
Only hindsight rows explicitly substitute realized conditions at +5.
Transfer only differences between forecasts, clipped at the range allowed
by Wake's 15-second resolution masses. All estimates use development data.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import LINK, WIN
from northearly16 import FLIP
from oaknet16 import SPLITS, read
from pinescore16 import compare
from wakesite16 import path as wake
from yarnnet16 import path as current
from yarnpay16 import path


def unit(p):
    assert p.min() > -1e-7
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
    p = p.clip(min=0)
    return p / p.sum(-1, keepdims=True)


def price(q, p, f, joint, couple=False):
    if not couple:
        return np.einsum("bi,bj,bij->b", q, p, joint)
    # Iterative proportional fitting on positive training lift estimates.
    # Zero row/column mass is allowed.
    kernel = f["ratios"][f["fold"]]
    v = p.copy()
    for _ in range(60):
        u = q / np.einsum("bij,bj->bi", kernel, v)
        v = p / np.einsum("bij,bi->bj", kernel, u)
        if _ % 4 == 3 and abs(u * np.einsum("bij,bj->bi", kernel, v) - q).max() < 1e-8:
            break
    np.testing.assert_allclose(u * np.einsum("bij,bj->bi", kernel, v), q, atol=1e-6)
    np.testing.assert_allclose(v * np.einsum("bij,bi->bj", kernel, u), p, atol=1e-6)
    return np.einsum("bi,bj,bij,bij->b", u, v, kernel, joint)


def run(z, d, s, rows):
    m = z[s + "_test"].any(0)
    y = z["target"][m] % 2
    r = z["r"][m]
    j = z["code"][m]
    k = z["site"][m]
    known = z["known"][m]
    frame = d.iloc[r].reset_index(drop=True)

    def get(file, key):
        with np.load(file) as f:
            np.testing.assert_array_equal(f["r"], r)
            return unit(f[key].astype(float))

    q = get(OUT / f"wakefit-{s}-local.npz", "readout")
    f = dict(np.load(path(s)))
    np.testing.assert_array_equal(r, f["r"])
    joint = f["joint"]
    stop = get(wake(s, "readout"), "site")
    full = get(current(s, "full"), "site")
    pack = get(current(s, "pack"), "site")
    half = get(current(s, "half"), "site")
    a = np.arange(len(r))
    hindsight = dict(direct=f["direct"], gun=f["fight"][a, j], site=f["site"][a, k], both=joint[a, j, k])

    def total(p, fight=q, couple=False):
        return price(fight, p, f, joint, couple)

    avg = 0.5 * (pack + full)
    # Vary ongoing pressure alone. Preserve plant and round end exactly.
    inside = avg[:, :4]
    fix = stop.copy()
    denom = inside.sum(1, keepdims=True)
    conditional = np.divide(inside, denom, out=np.full_like(inside, 0.25), where=denom > 0)
    fix[:, :4] = conditional * stop[:, :4].sum(1, keepdims=True)
    np.testing.assert_allclose(fix.sum(1), 1)
    pred = dict(
        direct=f["direct"],
        gun=(f["fight"] * q).sum(1),
        site=(f["site"] * avg).sum(1),
        wake=total(stop),
        half=total(half),
        full=total(full),
        pack=total(pack),
        mean=total(avg),
        pressure=total(fix),
        coupled=total(avg, couple=True),
        late=total(avg, q[:, FLIP]),
        switch=total(avg[:, [0, 1, 3, 2, 4, 5, 6]]),
    )

    def errors(bank):
        assert all(p.min() >= -1e-7 and p.max() <= 1 + 1e-7 for p in bank.values())
        return {k: (p - y) ** 2 for k, p in bank.items()}

    for policy in ["review", "clock"]:

        def test(scope, book, pairs, mask=r >= 0, policy=policy):
            compare(rows, s, policy, scope, "win", frame, errors(book), pairs, mask)

        test("hindsight", hindsight, [("direct", "gun"), ("direct", "site"), ("gun", "both"), ("site", "both")], known)
        test(
            "hindsight_open",
            hindsight,
            [("direct", "gun"), ("direct", "site"), ("gun", "both"), ("site", "both")],
            known & (k < 4),
        )
        test(
            "held",
            pred,
            [("direct", key) for key in pred if key != "direct"]
            + [(key, "mean") for key in ("gun", "site", "wake", "late", "switch")]
            + [("mean", "coupled"), ("wake", "pressure")],
        )
        watch = get(OUT / f"wakeflow-{s}-{policy}-local.npz", "watch")
        flow = watch @ LINK
        ref = watch @ WIN

        def adjusted(v, ref=ref, flow=flow):
            return (ref + v).clip(flow[:, 3], 1 - flow[:, 2])

        estimates = dict(
            watch=ref,
            added=adjusted(pred["mean"] - pred["gun"]),
            replace=adjusted(pred["mean"] - pred["wake"]),
            ongoing=adjusted(pred["pressure"] - pred["wake"]),
            edge=adjusted(0.25 * (pred["mean"] - pred["switch"])),
            coupled=adjusted(pred["coupled"] - pred["mean"]),
            late=adjusted(0.5 * (pred["mean"] - pred["late"])),
            half=adjusted(0.5 * (pred["mean"] - pred["gun"])),
        )
        test("transfer", estimates, [("watch", key) for key in estimates if key != "watch"])
        np.savez(OUT / f"yarnvalue-{s}-{policy}-local.npz", r=r, **estimates)


def main():
    z = read()
    d = development()[0]
    rows = []
    for s in SPLITS:
        run(z, d, s, rows)
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "yarnvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
