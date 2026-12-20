"""First regional plant warnings on cached dev predictions. Equal volume is
retrospective (round maxima, no labels). Zone history means observed occupancy
while carrying, not a detected boundary crossing. Outside filters first calls.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    dev = load_forecasts()[0]
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = dev.seconds.to_numpy()
    carry = np.load(OUT / "inventory-local.npy", mmap_mode="r")[: len(dev), :, :5, 0] > 0
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[: len(dev), :, :5] > 0
    occupied = carry & zone
    seen = np.zeros((rd.max() + 1, 5), bool)
    prior = np.zeros_like(seen[rd])
    for i in np.lexsort((sec, rd)):
        prior[i] = seen[rd[i]] | occupied[i, :-1].any(0)
        seen[rd[i]] |= occupied[i].any(0)
    labels = np.load(OUT / "plantregion-local.npz")
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"plantcall-{split}-local.npz")
        ix = cache["ix"]
        delay = labels["delay"][ix]
        y = np.where((delay > 0) & (delay <= 20), 1 + (labels["region"][ix] != cache["order"][:, 0]).astype(int), 0)
        group = rd[ix]
        time = sec[ix]
        outside = ~occupied[ix, -1].any(1)
        same = (prior[ix] & carry[ix, -1]).any(1)
        any_prior = prior[ix].any(1)

        def first(conf, t, time=time, group=group):
            j = np.flatnonzero(conf >= t)
            j = j[np.argsort(time[j])]
            return j[np.unique(group[j], return_index=True)[1]]

        full = cache["full"][:, 1:].max(1)
        for t in (0.4, 0.5, 0.6, 0.7, 0.8):
            ref = first(full, t)
            for model in ("full", "team", "carrier", "state", "unordered", "mirror"):
                p = cache[model][:, 1:]
                conf = p.max(1)
                correct = (p.argmax(1) + 1) == y
                mx = np.zeros(rd.max() + 1)
                np.maximum.at(mx, group, conf)
                for mode, cut in (("fixed", t), ("volume", np.sort(mx)[-len(ref)])):
                    j = first(conf, cut)
                    if mode == "volume":
                        assert len(j) == len(ref)
                    for scope, mask in (
                        ("all", np.ones(len(ix), bool)),
                        ("outside", outside),
                        ("before_zone", outside & ~any_prior),
                    ):
                        k = j[mask[j]]
                        r = ref[mask[ref]]
                        _, a, b = np.intersect1d(group[k], group[r], return_indices=True)
                        hit = k[correct[k]]
                        delta = time[k[a]] - time[r[b]]
                        rows.append(
                            dict(
                                split=split,
                                model=model,
                                t=t,
                                mode=mode,
                                cut=cut,
                                scope=scope,
                                calls=len(k),
                                hits=len(hit),
                                lead5=(delay[hit] >= 5).sum(),
                                lead10=(delay[hit] >= 10).sum(),
                                prior_same=same[k].sum(),
                                prior_any=any_prior[k].sum(),
                                shared=len(a),
                                full_earlier=(delta > 0).sum(),
                                full_later=(delta < 0).sum(),
                                full_hits=((cache["full"][r[b], 1:].argmax(1) + 1) == y[r[b]]).sum(),
                                model_hits=correct[k[a]].sum(),
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "plantcalltime.csv", index=False)
    print(
        out.query(
            "t==.6 and model in ['full','team','carrier'] and scope!='before_zone' and (mode=='fixed' or model!='full')"
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
