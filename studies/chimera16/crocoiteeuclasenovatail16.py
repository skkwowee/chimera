"""Stress-test Mist on a common anchor-defined tail and equal-size logit controls."""

import numpy as np
import pandas as pd
from crocoiteeuclasemistscore16 import canonical, losses, score, units
from crocoiteeuclasemistvalue16 import FILE as PRICE
from crocoiteeuclasemistvalue16 import OUT, SPLITS, load
from scipy.special import expit, logit

FILE = OUT / "crocoiteeuclasenovatail-local.npz"


def variants(f, k):
    vals = {j[len(k) :]: logit(f[j].clip(1e-6, 1 - 1e-6)) for j in f if j.startswith(k)}
    a = vals["anchor"]
    late = vals["add_finish"] - a
    q = vals["quarter"] - a
    shift = vals["sharp"] - a + q + late
    finish = a + shift
    # Taper in probability space over fixed anchor tails.
    edge = expit(-abs(a))
    taper = np.clip((edge - 0.02) / 0.08, 0, 1)
    equal = np.sqrt(np.mean(shift**2) / np.mean(a**2))

    # Cap outward movement only. Retain baseline confidence if already beyond the boundary.
    def cap(threshold):
        limit = np.maximum(abs(a), -logit(threshold))
        return finish.clip(-limit, limit)

    return {
        j: expit(p)
        for j, p in dict(
            anchor=a,
            finish=finish,
            sharp=vals["sharp"],
            equal=a * (1 + equal),
            equal_late=a * (1 + equal) + late,
            quarter=vals["quarter"],
            cap=cap(0.02),
            cap5=cap(0.05),
            taper=a + taper * shift,
            inner=a + (edge >= 0.10) * shift,
            outside=a + (edge < 0.1) * shift,
            soft=a + np.minimum(1, edge / 0.10) * shift,
            back=a - shift,
            scale=a + 0.1 * a,
        ).items()
    }


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    t = z["t"][b["s"]]
    clean = canonical(r, t)
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    rows = []
    out = {}
    with np.load(PRICE) as f:
        for split in SPLITS:
            k = split + "_"
            pred = variants(f, k)
            out.update({k + j: v for j, v in pred.items()})
            a = pred["anchor"]
            tail = np.minimum(a, 1 - a) < 0.1
            plan = units(
                dict(r=ids),
                r,
                dict(
                    all=r >= 0, canonical=clean, short=size.min(1) == 1, open=size.min(1) > 1, tail=tail, middle=~tail
                ),
            )
            costs = {name: losses(b["win"], v) for name, v in pred.items()}
            for ref in ("anchor", "finish", "equal"):
                score(
                    rows,
                    d,
                    plan if ref == "anchor" else {"all": plan["all"]},
                    split,
                    "tail",
                    costs,
                    ["win", "log"],
                    ref,
                )
            print(split)
    np.savez(FILE, **out)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenovatail.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
