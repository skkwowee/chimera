"""Propagate alternative first-kill directions through the same replies.

Keep the predicted chance of each unordered opening pair, integrate
over its possible deaths and trades and use a common value of each
resulting casualty count. Each value averages over candidate victim
identities under the original gun model. No true killer, death count
or duration is supplied. All development fits are exploratory.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from crestcount16 import MARGIN, C, T, factors, mix
from crestcount16 import path as original
from cresttail16 import baseline
from edgepick16 import sides
from history16 import OUT, development
from order16 import weights
from shorerace16 import path
from strandfit16 import SPLITS
from strandgrid16 import targets

SIGN = np.eye(3)[1 + np.sign(C - T)]


def run(s, d, deaths, opened):
    with np.load(path(s)) as f:
        z = dict(f)
    r = z.pop("r")
    with np.load(original(s)) as f:
        np.testing.assert_array_equal(f["r"], r)
        p, q, price = f["gun"], f["chain"], f["price"]
    start, _, no, old, prev = baseline(s, r)
    np.testing.assert_allclose(old, p, atol=1e-6)
    np.testing.assert_allclose(start, z["support"][:, :50])
    reference = sum(sides(start))
    truth = deaths[r]
    win = d.win.to_numpy()[r]

    def scores(v):
        np.testing.assert_allclose(v.sum(1), 1, atol=1e-6)
        assert v.min() > -1e-9
        return dict(
            win=((v * price).sum(1) - win) ** 2,
            sign=((v @ SIGN - SIGN[truth]) ** 2).sum(1),
            net=((v @ MARGIN - MARGIN[truth]) ** 2).sum(1),
            count=1 + (v * v).sum(1) - 2 * v[np.arange(len(r)), truth],
        )

    records = {}
    estimates = {}
    for k, a in z.items():
        np.testing.assert_allclose(sum(sides(a[:, :50])), reference, atol=1e-10)
        np.testing.assert_allclose(a[:, 50], z["support"][:, 50], atol=1e-10)
        v = p + np.einsum("ij,ijk->ik", a[:, :50] - start, prev)
        records[k] = scores(v)
        estimates[k] = (v * price).sum(1)
        if k == "transfer":
            # Exploratory separation of direction-only vs all counts.
            v = v.clip(min=0)
            v /= v.sum(1, keepdims=True)
            a1 = mix(factors(p, v), 16)
            a2 = mix(factors(v, q), 7)
            for label, a in [("only", a1), ("hybrid", a2)]:
                records[label] = scores(a)
                estimates[label] = (a * price).sum(1)
    with np.load(OUT / f"crestblend-{s}-local.npz") as f:
        np.testing.assert_allclose(estimates["support"], f["gun"], atol=1e-9)
        records["previous"] = dict(win=(win - f["count"]) ** 2)
    np.savez(OUT / f"shoreprice-{s}-local.npz", r=r, **estimates)
    rows = []
    for scope, m in dict(all=r >= 0, open=opened[r], hidden=~opened[r]).items():
        if scope != "all" and s != "strict":
            continue
        frame = d.iloc[r[m]]
        w = weights(frame)
        for ref, k in [
            ("support", "transfer"),
            ("full", "transfer"),
            ("wrong", "transfer"),
            ("direct", "transfer"),
            ("ridge", "transfer"),
            ("support", "direct"),
            ("support", "only"),
            ("support", "hybrid"),
            ("previous", "hybrid"),
        ]:
            for task, x in records[ref].items():
                a = x[m]
                b = records[k][task][m]
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        task=task,
                        ref=ref,
                        model=k,
                        n=len(frame),
                        base=w @ a,
                        brier=w @ b,
                        gain=w @ (a - b),
                        **compare(frame, a - b, w),
                    )
                )
    return rows


def main():
    d = development()[0]
    opened = np.zeros(len(d), bool)
    with np.load(OUT / "edgeboard-local.npz") as f:
        opened[f["r"]] = f["state"][:, :, 13].any(1)
    deaths = (targets() > 0).reshape(-1, 2, 5).sum(2) @ [6, 1]
    df = pd.DataFrame([row for s in SPLITS for row in run(s, d, deaths, opened)])
    df.to_csv(OUT / "shoreprice.csv", index=False)
    print(
        df.query("task=='win' and ref=='support' and (scope!='hidden')")[
            ["split", "scope", "model", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
