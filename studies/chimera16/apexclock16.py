"""Can we separate calls that have a second of warning from imminent hits?

Compare a constant-rate baseline, time-specific player assignments with
the older movement features restored (fused), a control holding the old
pair probabilities fixed and a dedicated logistic fit for the late
share of each match. Estimate that share on training matches only.
Sum binary Brier per clock across all 25 first personal matches.
"""

import numpy as np
import pandas as pd
from apexfit16 import read
from apexrace16 import outcomes, race, rates
from commitjoint16 import fitlog
from commitstrict16 import compare
from edgepick16 import sides
from history16 import OUT, development, load_forecasts
from prismboard16 import load
from prismfit16 import held
from prismflow16 import distribute
from prismmatch16 import features, truth
from reticleevent16 import data
from strandfit16 import SPLITS
from volleyfirst16 import folds


def direct(s, z, t, d, n, x):
    use, groups = folds(d, t["r"], n, s)
    delay = np.minimum(*sides(t["hurt"]))
    row, k = np.where(truth(t)[0])
    observed = delay[row, k] >= 64
    p = np.zeros_like(delay, float)
    for a, b in groups:
        train = a[row]
        m = fitlog(x[row[train], k[train]], observed[train], 0.2)
        p[b] = m.predict_proba(x[b].reshape(-1, x.shape[2]))[:, 1].reshape(-1, 25)
    return p[use]


def split_pair(pair, q):
    return np.stack([pair * (1 - q), pair * q], 1)


def run(s, z, t, d, n, x):
    a, m = held(s, z)
    use = a["use"]
    r = z["r"][use]
    rows, slots, left, right = distribute(z, a, m)
    intensity = np.sqrt(left * right)
    rate = intensity[:, None, :] * np.array([63 / 192, 129 / 192])[None, :, None]
    prior = race(rate, rows, slots)
    truth = outcomes(t, use)["pair"]
    old = prior["pair"].sum(1)
    with np.load(OUT / f"prismflow-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_allclose(old, f["reciprocal"], atol=1e-10)
    with np.load(OUT / f"apexrace-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        other = f["pair"]
    v = read(s, "fused")
    np.testing.assert_array_equal(v["use"], use)
    l, h, _, _ = rates(v, z)
    ans = race(np.sqrt(l * h), rows, slots)
    full = ans["pair"]
    q = full[:, 1] / full.sum(1).clip(min=1e-35)
    better = direct(s, z, t, d, n, x)
    controls = dict(
        constant=prior["pair"],
        projected=other,
        clock=split_pair(old, q),
        direct=split_pair(old, better),
        recalibrated=split_pair(full.sum(1), better),
        fused=full,
    )
    np.savez(OUT / f"apexclock-{s}-local.npz", r=r, who=ans["directed"], **controls)
    series = d.iloc[r]
    w = np.ones(len(r)) / len(r)

    def loss(v):
        diff = v - truth
        return dict(
            timed=(diff**2).sum((1, 2)),
            pair=(diff.sum(1) ** 2).sum(1),
            late=(diff[:, 1] ** 2).sum(1),
            early=(diff[:, 0] ** 2).sum(1),
        )

    res = {k: loss(p) for k, p in controls.items()}
    output = []
    for ref, model in [
        ("constant", "fused"),
        ("projected", "fused"),
        ("constant", "clock"),
        ("direct", "clock"),
        ("fused", "recalibrated"),
    ]:
        for task, base in res[ref].items():
            if task == "pair" and model in ("clock", "recalibrated"):
                continue
            b = res[model][task]
            output.append(
                dict(
                    split=s,
                    ref=ref,
                    model=model,
                    task=task,
                    n=len(r),
                    base=w @ base,
                    score=w @ b,
                    gain=w @ (base - b),
                    **compare(series, base - b, w),
                )
            )
    return output


def main():
    z = load()
    t = data()
    np.testing.assert_array_equal(z["r"], t["r"])
    d = development()[0]
    n = len(load_forecasts()[0])
    x = features(t["r"])[0]
    df = pd.DataFrame([v for s in SPLITS for v in run(s, z, t, d, n, x)])
    df.to_csv(OUT / "apexclock.csv", index=False)
    print(
        df.query("split=='strict' or (ref=='constant' and model=='fused' and task=='late')")
        .iloc[:, :8]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
