"""Test moving-shooter control and remove already firing openings."""

import numpy as np
import pandas as pd
from crocoitepivottransfer16 import events
from crocoitewhoscore16 import compare, curves, m, score
from crocoitewhospace16 import FILE as SPACE
from crocoitewhovel16 import FILE, development, layout, sample


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    ok, mass, t = [v[ids] for v in pack(masks["opening"])]
    own = events(z)("shot", -32, 16)[w[take], u] > 0
    firing = np.zeros_like(ok)
    firing[ok] = own
    quiet = ~firing.any(1)
    rd = b["r"][np.unique(r)]

    def subset(mask):
        return rd[mask], lambda v: v[mask]

    anyhit = mass.sum(1) > 0
    rows = []
    with np.load(FILE) as f, np.load(SPACE) as h:
        for split in ("strict", "teams", "maps"):
            ps = curves(f, b, split)
            for k, v in curves(h, b, split).items():
                ps["static_" + k] = v
            compare(rows, d, b, r, split, ok, mass, ps, "full")
            losses = {}
            for k, p in ps.items():
                v = p[:, :4] * p[:, 4:]
                response = (p[:, 4] - anyhit) ** 2
                losses[k] = np.c_[response + ((mass - v) ** 2).sum(1), response]
            score(rows, d, dict(quiet=subset(quiet)), split, "quiet", losses, ["sum", "response"], "static_full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitewhovelcheck.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
