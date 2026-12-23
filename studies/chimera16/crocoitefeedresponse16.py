"""Score motion controls at +16, pairing all alternatives by round."""

import numpy as np
import pandas as pd
from crocoitefeedscore16 import OUT, development, g, norm, pack, sample, score, units
from crocoitefeedturn16 import FILE


def main():
    z = sample()
    d = development()[0]
    ids, r = np.unique(z["r"], return_inverse=True)
    rows = []
    with np.load(FILE) as f:
        a = dict(f)
    q, y = a["q"], a["y"]
    n = len(r)
    valid = np.bincount(q, minlength=n) > 0
    plan = units(dict(r=ids), r, dict(all=valid))
    actors = units(dict(r=ids), r[q], dict(all=q >= 0, controls=a["controls"], hidden=~a["seen"], clear=a["seen"]))
    target = pack(a, y[:, 0], n)
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        models = {k.removeprefix(split + "_"): v.astype(float) for k, v in a.items() if k.startswith(split + "_")}
        score(
            rows,
            d,
            actors,
            split,
            "slot",
            {k: (v - y) ** 2 for k, v in models.items()},
            ["reply", "quick", "give", "take", "dead", "shot", "first"],
            "full",
        )
        loss = {}
        for k, v in models.items():
            delta = norm(pack(a, v[:, 0], n)) - target
            loss[k] = np.c_[(delta**2).sum(1) + delta.sum(1) ** 2, delta.sum(1) ** 2]
        score(rows, d, plan, split, "board", loss, ["named", "return"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitefeedresponse.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
