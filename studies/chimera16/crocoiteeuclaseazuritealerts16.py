"""First alert per round, with unmatched transitions explicitly censored."""

import numpy as np
import pandas as pd
from crocoiteeuclaseazuriteproject16 import FILE as RAY
from crocoiteeuclaseazuritescore16 import COVER, DATA, FILE, OUT, SPLITS, components, graph, labels, load, score, units
from crocoiteeuclasespheneangle16 import links
from crocoitefeedscore16 import first


def main():
    b, z, d0, _ = load()
    y, _, t, _, tie = labels(b, z)
    f, g, *_ = graph(b)
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    tick = z["t"][s]
    with np.load(DATA) as obj:
        d = dict(obj)
    a, l = d["a"], d["l"]
    i, j, h, rr, ss = links()
    n = np.arange(len(r))
    outcome = d["future"] & ~d["before"][d["obs"]] & d["ok"][:, None]
    opened = outcome.any(1)
    known = d["ok"] | (t[:, 0] > 128)
    first_link = f.argmax(1)
    truth = np.zeros((len(n), 50))
    truth[n[:, None], rr[first_link]] = outcome
    plan = units(dict(r=ids), r, dict(evaluable=known))
    rows = []
    alerts = []
    with np.load(FILE) as obj, np.load(RAY) as ray, np.load(COVER) as c:
        for split in SPLITS:
            seq, mass, _ = components(b, d, c, split)
            val = {}
            for mode in (
                "static",
                "react",
                "wrong",
                "earlier",
                "forward",
                "reverse",
                "joint",
                "observer",
                "target",
                "scramble",
            ):
                bank = obj if mode in ("static", "react", "wrong", "earlier") else ray
                p = bank[split + "_" + mode][:, :, 0].astype(float) * (~d["before"])
                risk = np.bincount(a, weights=mass * (1 - (1 - p).prod(1)), minlength=len(n))
                assert risk.max() < 1.00001
                link = np.zeros_like(truth)
                np.add.at(link, (a[:, None], rr[l]), mass[:, None] * p)
                val[mode] = np.c_[(risk - opened) ** 2, ((link - truth) ** 2).sum(1)]
                if mode not in ("static", "forward", "joint", "react"):
                    continue
                for cut in [0.05, 0.1, 0.15, 0.2, 0.3]:
                    selected = first(r, tick, risk >= cut, risk)
                    ix = selected[known[selected]]
                    if len(ix) == 0:
                        continue
                    hit = ix[opened[ix]]
                    correct = hit[truth[hit, link[hit].argmax(1)] > 0]
                    miss = ix[~opened[ix]]
                    alerts.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            rounds=len(ids),
                            calls=len(selected),
                            censored=len(selected) - len(ix),
                            mean=risk[ix].mean(),
                            hits=len(hit),
                            correct=len(correct),
                            trades=y[hit].sum(),
                            lead_ms=np.median(t[hit, 0]) * 1000 / 64 if len(hit) else np.nan,
                        )
                    )
                    if split == "strict" and cut == 0.1 and len(correct) and len(miss):
                        for v in [correct[0], miss[0]]:
                            print(
                                mode,
                                ids[r[v]],
                                tick[v],
                                risk[v],
                                link[v].argmax(),
                                t[v, :2],
                                first_link[v] if f[v].any() else -1,
                                g[v].argmax() if g[v].any() else -1,
                                outcome[v],
                            )
            for ref in ("react", "static", "forward"):
                score(rows, d0, plan, split, "alert", val, ["any", "link"], ref)
    for key, arr in [("alerts", alerts), ("risk", rows)]:
        pd.DataFrame(arr).to_csv(OUT / ("crocoiteeuclaseazurite" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
