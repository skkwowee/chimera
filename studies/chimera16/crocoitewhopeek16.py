"""Held predictions with offset geometry and matched controls. Inspect
candidate likelihood by distance and alignment on openings only."""

import numpy as np
import pandas as pd
from crocoitepivothelp16 import responses
from crocoitewhorays16 import AXIS
from crocoitewhoscore16 import FILE as PRIOR
from crocoitewhoscore16 import OLD, benchmark, compare, curves, m, previous
from crocoitewhospace16 import FILE, development, geometry, layout, sample


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    ok, mass, t = [v[ids] for v in pack(masks["opening"])]
    make, opened, v = geometry(z, w, slot, pos, group, xx)
    hit, clean, protect, trade, death = responses(z, b, r, u)
    np.testing.assert_array_equal(t[ok], hit)
    rows = []
    for j, dist in enumerate((36, 76, 150)):
        ray = opened[take, j]
        align = (ray * (v[take] @ AXIS.T)).max(1)
        for k, h in dict(blocked=~ray.any(1), offset=ray.any(1) & (align < 0.7), aligned=align >= 0.7).items():
            rows.append(
                dict(
                    panel="rates",
                    scope="slots",
                    design=k,
                    distance=dist,
                    n=h.sum(),
                    hits=np.isfinite(hit[h]).sum(),
                    trade=trade[h].sum(),
                    protect=protect[h].sum(),
                )
            )
    with np.load(FILE) as f, np.load(OLD) as a, np.load(PRIOR) as n:
        for split in ("strict", "teams", "maps"):
            ps = curves(f, b, split)
            ps["base"] = curves(n, b, split)["full"]
            ps["raw"], ps["odds"] = previous(curves(a, b, split)["full"], ok)
            for k, p in benchmark(z, r, u, b, ok).items():
                ps[k] = np.c_[p, ps["full"][:, 4]]
            compare(rows, d, b, r, split, ok, mass, ps, "full")
            for key in ("full", "base", "zero", "swap", "hidden"):
                p = ps[key]
                idx = np.arange(len(ids))
                best = p[:, :4].argmax(1)
                conf = p[idx, best] * p[:, 4]
                lookup = np.zeros(ok.shape, int)
                lookup[ok] = np.arange(len(take))
                cand = lookup[idx, best]
                first = mass[idx, best] > 0
                for cut in (0.15, 0.25, 0.35, 0.45, 0.55):
                    sel = conf >= cut
                    if not sel.any():
                        continue
                    good = sel & first
                    rows.append(
                        dict(
                            panel="call",
                            scope="first",
                            design=key,
                            split=split,
                            cut=cut,
                            n=sel.sum(),
                            forecast=conf[sel].mean(),
                            hits=good.sum(),
                            trade=trade[cand[sel]].sum(),
                            protect=(protect[cand] & good).sum(),
                            lead=np.median(hit[cand[good]] - 16) / 64 if good.any() else np.nan,
                        )
                    )
                    if key == "full" and split == "strict" and cut == 0.35:
                        for flag in (good & protect[cand], good & trade[cand], sel & ~first):
                            for j in cand[flag][:2]:
                                info = d.iloc[b["r"][r[j]]]
                                print(
                                    info.demo,
                                    info["round"],
                                    b["t"][r[j]] + 16,
                                    b["i"][r[j]],
                                    b["j"][r[j]],
                                    u[j],
                                    hit[j],
                                    death[j],
                                    trade[j],
                                    protect[j],
                                    conf[np.where(cand == j)[0][0]],
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitewhopeek.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
