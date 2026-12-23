"""Which roster features survive the same branch and single-victim calibration?"""

import numpy as np
import pandas as pd
from crocoitegarnetassign16 import BITS, assign, fuse
from crocoitegarnetfuse16 import FILE, MASK, OUT, STEP, TABLE, get, project, score, units
from crocoitegarnetisolate16 import FILE as ISO
from crocoiteirispersonal16 import development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(STEP) as step, np.load(TABLE) as prior, np.load(MASK) as b, np.load(ISO) as iso:
        s = f["s"]
        v = get(step, 32)
        ix = np.searchsorted(prior["s"], s)
        for other in (v["s"], b["s"], iso["s"], prior["s"][ix]):
            np.testing.assert_array_equal(s, other)
        live = b["live"]
        actual = b["y"][:, :, 0]
        truth = (actual @ 2 ** np.arange(10)).astype(int)
        ids, r = np.unique(z["r"][s], return_inverse=True)

        plan = units(dict(r=ids), r, dict(all=s >= 0, visible=z["view"][s, 7].any((1, 2))))
        t = live[:, :5].sum(1)[:, None] - BITS[:, :5].sum(1)
        c = live[:, 5:].sum(1)[:, None] - BITS[:, 5:].sum(1)
        both = (BITS[:, :5].sum(1) > 0) & (BITS[:, 5:].sum(1) > 0)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            edge = v[key + "full"].astype(float)
            path = project(edge, v["feed"])["path"]
            costs = {}
            for mode in ("single", "assigned", "close", "base", "early", "peer", "independent", "solo", "flat"):
                if mode in ("close", "base", "early", "peer"):
                    law = iso[key + mode].astype(float)
                elif mode == "solo":
                    law = b[key + "solo"].astype(float)
                else:
                    law = f[key + "fresh"].astype(float)
                if mode in ("independent", "flat"):
                    prob = (law @ BITS / law.sum(1, keepdims=True)).clip(1e-12, 1 - 1e-12)
                    if mode == "flat":
                        prob = np.where(live, 0.1, 1e-12)
                    law = np.exp(np.log(prob) @ BITS.T + np.log1p(-prob) @ (1 - BITS).T)
                law[(t == 0) & (c == 0)] = 0
                law /= law.sum(1, keepdims=True)
                calibrated = fuse(law, path, v["feed"], prior["illegal"][ix])
                p = assign(calibrated, edge, live, "assigned" if mode == "assigned" else "single")
                hit = p[np.arange(len(s)), truth]
                risk = p @ BITS
                costs[mode] = np.c_[
                    1 - 2 * hit + (p**2).sum(1),
                    -np.log(hit.clip(1e-12)),
                    ((risk - actual) ** 2).sum(1) / live.sum(1),
                    (p @ both - both[truth]) ** 2,
                ]
            score(rows, d, plan, split, "identity", costs, ["exact", "nll", "player", "both"], "single")
    pd.DataFrame(rows).to_csv(OUT / "crocoitegarnetablate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
