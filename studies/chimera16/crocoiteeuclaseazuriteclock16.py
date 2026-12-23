"""Condition projection strength on pre-kill timing forecasts, no refit."""

import numpy as np
import pandas as pd
from crocoiteeuclaseazuriteproject16 import FILE
from crocoiteeuclaseazuritescore16 import COVER, DATA, OUT, SPLITS, components, labels, load, score, units


def main():
    b, z, d0, _ = load()
    _, _, t, _, _ = labels(b, z)
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(DATA) as obj:
        d = dict(obj)
    a, l = d["a"], d["l"]
    known = d["ok"] | (t[:, 0] > 128)
    new = (d["future"] & ~d["before"][d["obs"]]).any(1) & d["ok"]
    plan = units(dict(r=ids), r, dict(all=known))
    rows = []
    with np.load(FILE) as ray, np.load(COVER) as c:
        for split in SPLITS:
            seq, mass, _ = components(b, d, c, split)
            h = c[split + "_cover_rate"].reshape(-1, 50, 4).astype(float)
            total = h.sum(1)
            ps = np.exp(total - total.cumsum(1)) * (-np.expm1(-total)) / total.clip(1e-100)
            joint = h[a, l] * ps[a]
            cond = joint / joint.sum(1, keepdims=True).clip(1e-100)
            np.testing.assert_allclose(cond.sum(1), 1, atol=1e-7)

            def any_open(p):
                return 1 - (1 - p * (~d["before"])).prod(1)

            def marginal(w, a=a):
                return np.bincount(a, weights=w, minlength=len(r))

            predictions = {}
            base = ray[split + "_react"][:, :, 0].astype(float)
            for mode in ("react", "forward", "target", "joint", "reverse"):
                p = ray[split + "_" + mode][:, :, 0].astype(float)
                predictions[mode] = any_open(p)
                if mode in ("forward", "target", "joint"):
                    for tag, w in [("soon", cond[:, 0]), ("late", cond[:, 3]), ("half", np.full(len(a), 0.5))]:
                        predictions[mode + tag] = any_open(base + w[:, None] * (p - base))
            for prefix, w in (("sequence", mass[:, None] * cond), ("clock", joint)):
                val = {}
                for mode, p in predictions.items():
                    pred = np.stack([marginal(p * w[:, :k].sum(1)) for k in (1, 2, 4)], 1)
                    truth = new[:, None] & (t[:, :1] <= np.array([32, 64, 128]))
                    val[mode] = (pred - truth) ** 2
                for ref in ("react", "forward"):
                    score(rows, d0, plan, split, prefix, val, ["open32", "open64", "open128"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseazuriteclock.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
