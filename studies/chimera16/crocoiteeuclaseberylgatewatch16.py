"""Conditional spectator queues. Every chosen contact has a known pair
but future response, helper identity and death order are unknown."""

import numpy as np
import pandas as pd
from crocoiteeuclaseberylgatecal16 import FILE as CAL
from crocoiteeuclaseberylgatenet16 import FILE as NET
from crocoiteeuclaseberylgatenet16 import FRESH
from crocoiteeuclaseberylgatespace16 import FILE as SPACE
from crocoiteeuclaseiolitescore16 import CUE, OUT, SPLITS, load
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    total = len(np.unique(z["r"][b["s"]]))
    with np.load(CUE) as f:
        c = dict(f)
    with np.load(FRESH) as f:
        stamp = f["stamp"]
    valid = c["unique"] & ~c["prior"]
    rid = c["rid"]
    n = np.arange(len(rid))
    _, g = np.unique(d.series.to_numpy()[rid], return_inverse=True)
    m = g.max() + 1
    count = np.random.default_rng(895).multinomial(m, np.ones(m) / m, size=3000)

    def draw(ix):
        return count @ np.bincount(g[ix], minlength=m)

    rows = []
    with np.load(SPACE) as a, np.load(CAL) as f, np.load(NET) as net:
        for split in SPLITS:
            for tag, src in (("space", a), ("cal", f), ("net", net)):
                age = c["lag"] - stamp
                for mode in dict(
                    space=("side", "pad", "all", "wrong", "both"),
                    cal=("maxboth", "maxsupport", "maxsoft"),
                    net=("max", "sum", "race"),
                )[tag]:
                    p = src[split + "_" + mode].astype(float)
                    for target, cuts in dict(
                        help=(0, 0.2, 0.4), before=(0.1, 0.2), after=(0.1, 0.2), named=(0.1, 0.2, 0.3)
                    ).items():
                        personal = p.sum(2) if target in ("help", "named") else p[:, :, int(target == "after")]
                        pick = personal.argmax(1)
                        match = c["winner"][n, pick]
                        risk = personal.max(1) if target == "named" else personal.sum(1)
                        truth = match if target == "named" else c[target]
                        for cut in cuts:
                            ix = first(rid, c["t"], valid & (risk >= cut), risk)
                            if not len(ix):
                                continue
                            h = ix[truth[ix]]
                            miss = ix[~truth[ix]]
                            den = draw(ix)
                            lo, hi = np.quantile(draw(h)[den > 0] / den[den > 0], [0.025, 0.975])
                            rows.append(
                                dict(
                                    split=split,
                                    frame=tag,
                                    mode=mode,
                                    target=target,
                                    cut=cut,
                                    n=len(ix),
                                    coverage=len(ix) / total,
                                    hits=len(h),
                                    false=len(miss),
                                    precision=len(h) / len(ix),
                                    low=lo,
                                    high=hi,
                                    mean=risk[ix].mean(),
                                    age=np.median(age[ix]) / 64,
                                    follow=np.median(c["allylag"][h]) / 64 if len(h) else np.nan,
                                    named_hits=match[h].sum(),
                                    any_support=c["help"][ix].sum(),
                                    **{key: c[key][h].sum() for key in ("before", "after", "immediate", "traded")},
                                )
                            )
                            if split == "strict" and mode == "side" and target == "named" and cut == 0.2:
                                for j in np.r_[
                                    h[c["before"][h]][:1],
                                    h[c["traded"][h]][:1],
                                    miss[c["help"][miss]][:1],
                                    miss[~c["help"][miss]][:1],
                                ]:
                                    print(
                                        tag,
                                        c["row"][j],
                                        5 * c["focal"][j] + c["slot"][j],
                                        risk[j],
                                        age[j],
                                        c["mates"][j, pick[j]],
                                        c["rival"][j],
                                        *[c[k][j] for k in ("help", "firstmate", "allylag", "death", "lost", "traded")],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseberylgatewatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
