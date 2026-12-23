"""Development spectator forecasts. First alert per round.
Lead is measured to first loss and to completion of a two-sided exchange."""

import numpy as np
import pandas as pd
from crocoitegarnetassign16 import BITS, assign, fuse
from crocoitegarnetfuse16 import FILE, MASK, OUT, STEP, TABLE, get, project, score, units
from crocoiteirispersonal16 import FILE as SELF
from crocoiteirispersonal16 import development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(STEP) as step, np.load(TABLE) as prior, np.load(MASK) as b, np.load(SELF) as actor:
        s = f["s"]
        v = get(step, 32)
        ix = np.searchsorted(prior["s"], s)
        for other in (v["s"], b["s"], actor["s"], prior["s"][ix]):
            np.testing.assert_array_equal(s, other)
        live = b["live"]
        actual = b["y"][:, :, 0]
        truth = (actual @ 2 ** np.arange(10)).astype(int)
        lag = np.full(live.shape, 999)
        lag[actor["q"], actor["w"]] = actor["lag"]
        np.testing.assert_array_equal(lag < 999, actual)
        start = lag.min(1)
        complete = np.maximum(lag[:, :5].min(1), lag[:, 5:].min(1))
        ids, r = np.unique(z["r"][s], return_inverse=True)
        tick = z["t"][s] + 32
        plan = units(dict(r=ids), r, dict(all=s >= 0, visible=z["view"][s, 7].any((1, 2))))
        t = live[:, :5].sum(1)[:, None] - BITS[:, :5].sum(1)
        c = live[:, 5:].sum(1)[:, None] - BITS[:, 5:].sum(1)
        both = (BITS[:, :5].sum(1) > 0) & (BITS[:, 5:].sum(1) > 0)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            edge = v[key + "full"].astype(float)
            path = project(edge, v["feed"])["path"]
            law = f[key + "fresh"].astype(float)
            law[(t == 0) & (c == 0)] = 0
            law /= law.sum(1, keepdims=True)
            calibrated = fuse(law, path, v["feed"], prior["illegal"][ix])
            costs = {}
            for mode in ("fused", "single", "wrong", "assigned"):
                p = calibrated if mode == "fused" else assign(calibrated, edge, live, mode)
                hit = p[np.arange(len(s)), truth]
                risk = p @ BITS
                costs[mode] = np.c_[
                    1 - 2 * hit + (p**2).sum(1), -np.log(hit.clip(1e-12)), ((risk - actual) ** 2).sum(1) / live.sum(1)
                ]
            score(rows, d, plan, split, "identity", costs, ["exact", "nll", "player"], "assigned")
            for name, p in (("both", calibrated @ both), ("killer", risk[np.arange(len(s)), v["feed"]])):
                end = complete if name == "both" else lag[np.arange(len(s)), v["feed"]]
                for cut in (0.15, 0.25, 0.35, 0.5):
                    j = np.flatnonzero(p >= cut)
                    j = j[np.lexsort((tick[j], r[j]))]
                    group = j[np.unique(r[j], return_index=True)[1]]
                    hits = group[end[group] < 999]
                    miss = group[end[group] == 999]
                    if not len(hits):
                        continue
                    rows.append(
                        dict(
                            panel="call",
                            scope="all",
                            split=split,
                            endpoint=name,
                            cut=cut,
                            n=len(group),
                            hits=len(hits),
                            possible=len(ids),
                            expected=p[group].mean(),
                            observed=len(hits) / len(group),
                            lead=np.median(end[hits]),
                            firstlead=np.median(start[hits]),
                            early=(start[hits] > 32).sum(),
                        )
                    )
                    if split == "strict" and cut == 0.25:
                        for selection in (hits[start[hits] > 32], miss):
                            for j in selection[:2]:
                                print(
                                    name, d.iloc[ids[r[j]]][["demo", "round"]].tolist(), tick[j], p[j], start[j], end[j]
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitegarnetreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
