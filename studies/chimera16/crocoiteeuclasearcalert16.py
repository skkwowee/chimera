"""First replay bookmark per round predicting sequences or a covered engagement."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcroll16 import (
    OUT,
    SPLITS,
    conditional,
    curves,
    inputs,
    load,
    path,
    prior,
    reduce,
    sequence,
    store,
    timeline,
    truth,
    zen,
)


def main():
    b, z, _, _ = load()
    ids = z["r"][b["s"]]
    ticks = z["t"][b["s"]] + 32
    rank = np.lexsort((b["killer"], ticks, ids))
    label, t, valid = truth(b)
    with np.load(path("data")) as f:
        keep = f["32_valid"] & valid
        a = dict(f)
    with np.load(prior("data")) as f:
        pair = dict(f)
    with np.load(store("data")) as f:
        arc = dict(f)
    row, col = np.where(pair["mask"])
    total = len(np.unique(ids[keep]))
    target = reduce(np.eye(11)[label])
    rows = []
    x = inputs(pair, arc, "cue")
    with (
        np.load(prior("branch")) as branch,
        np.load(prior("net")) as net,
        np.load(zen("precision")) as bank,
        np.load(store("branch")) as params,
    ):
        for split in SPLITS:
            pathset = dict(curves(timeline(net, split, a), bank, split))
            stages = pathset["forward"]
            base = branch[split + "_help_bins"]
            directed = conditional(b, pair, row, col, split, x, params[split + "_cue"])
            for tag, after in (("help", base), ("cue", directed), ("blend", (base + directed) / 2)):
                pred = reduce(sequence(row, col, stages, after))
                for mode, j in (("second", 0), ("reply", 1), ("streak", 2), ("back", 3)):
                    prob = pred[:, j]
                    for cut in (0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
                        q = rank[keep[rank] & (prob[rank] >= cut)]
                        if not len(q):
                            continue
                        q = q[np.unique(ids[q], return_index=True)[1]]
                        hit = q[target[q, j] > 0]
                        lead = (t[hit, 1] - 32) / 64
                        early = (t[hit, 0] - 32) / 64
                        rows.append(
                            dict(
                                split=split,
                                tag=tag,
                                mode=mode,
                                cut=cut,
                                total=total,
                                n=len(q),
                                hits=len(hit),
                                miss=len(q) - len(hit),
                                observed=len(hit) / len(q),
                                predicted=prob[q].mean(),
                                coverage=len(q) / total,
                                first=np.median(early) if len(hit) else np.nan,
                                lead=np.median(lead) if len(hit) else np.nan,
                                timely=(early >= 0.5).sum(),
                            )
                        )
                        if (
                            split == "strict"
                            and tag == "cue"
                            and ((mode == "reply" and cut == 0.1) or (mode == "second" and cut == 0.2))
                        ):
                            for index in (hit, q[target[q, j] == 0]):
                                for u in index[:3]:
                                    print(mode, ids[u], ticks[u], prob[u], t[u, :2], target[u])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearcalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
