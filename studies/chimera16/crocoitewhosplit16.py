"""Stratify by whether a short movement could open any shot at update.
No selection by response, later movement or round result."""

import numpy as np
import pandas as pd
from crocoitewhorays16 import FILE as RAYS
from crocoitewhoscore16 import curves, m, score
from crocoitewhospace16 import FILE, development, layout, sample


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    ok, mass, _ = [v[ids] for v in pack(masks["opening"])]
    with np.load(RAYS) as f:
        open76 = f["opened"][take, :2].any((1, 2))
        any150 = f["opened"][take].any((1, 2))
    rd = b["r"][np.unique(r)]

    def subset(mask):
        return rd[mask], lambda v: v[mask]

    def groupmask(flag):
        return np.bincount(r, weights=flag, minlength=len(b["r"]))[np.unique(r)] > 0

    short = groupmask(open76)
    far = groupmask(any150)
    scopes = dict(
        short=subset(short),
        long=subset(far & ~short),
        blocked=subset(~far),
        single=subset(ok.sum(1) == 1),
        multiple=subset(ok.sum(1) > 1),
    )
    rows = []
    with np.load(FILE) as f:
        for split in ("strict", "teams", "maps"):
            err = {}
            for name, p in curves(f, b, split).items():
                reply = (p[:, 4] - mass.sum(1)) ** 2
                err[name] = np.c_[reply + ((p[:, :4] * p[:, 4:] - mass) ** 2).sum(1), reply]
            score(rows, d, scopes, split, "access", err, ["sum", "reply"], "full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitewhosplit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
