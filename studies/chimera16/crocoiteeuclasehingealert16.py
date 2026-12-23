"""Earliest high-probability matchup bookmark with exact first-duel outcome audit."""

import numpy as np
import pandas as pd
from crocoiteeuclaseemberhazard16 import drift
from crocoiteeuclasehingeduel16 import INDEX, OUT, SPLITS, G, R, T, V, load, store
from crocoiteeuclasehingescore16 import ember, unpack


def main():
    b, z, _, _ = load()
    ids = z["r"][b["s"]]
    ticks = z["t"][b["s"]] + 224
    with np.load(drift("clock")) as c:
        eligible = c["192_live"]
    with np.load(ember("pair")) as f:
        t = f["times"][:, 0]
        first = f["labels"][:, 0]
        keep = f["keep"]
    rows = []
    n = len(np.unique(ids[eligible]))
    with np.load(store("fuse")) as net:
        for split in SPLITS:
            for name in ("glint", "turn", "both", "soft"):
                p = net[split + "_" + name + "_first"]
                m, _ = unpack(p)
                who = m.argmax(1)
                pick = np.where(p[np.arange(len(p)), T[who]] >= p[np.arange(len(p)), R[who]], T[who], R[who])
                risk = m.max(1)
                for cut in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
                    q = np.flatnonzero(eligible & (risk >= cut))
                    q = q[np.lexsort((ticks[q], ids[q]))]
                    q = q[np.unique(ids[q], return_index=True)[1]]
                    a = q[keep[q]]
                    if not len(a):
                        continue
                    yes = (t < 193) & (INDEX[first] == who)
                    hit = a[yes[a]]
                    lead = t[hit] / 64
                    rows.append(
                        dict(
                            split=split,
                            mode=name,
                            cut=cut,
                            total=n,
                            n=len(q),
                            unknown=len(q) - len(a),
                            hits=len(hit),
                            miss=len(a) - len(hit),
                            exact=(first[hit] == pick[hit]).sum(),
                            observed=len(hit) / len(a),
                            predicted=risk[a].mean(),
                            coverage=len(q) / n,
                            lead=np.median(lead) if len(hit) else np.nan,
                            timely=(lead >= 0.5).sum(),
                        )
                    )
                    if name == "both" and split == "strict" and cut == 0.2:
                        for subset in (hit[lead >= 0.5], a[~yes[a]]):
                            for i in subset[:4]:
                                print(
                                    ids[i],
                                    ticks[i],
                                    round(risk[i], 3),
                                    G[pick[i]],
                                    V[pick[i]],
                                    t[i],
                                    G[first[i]] if t[i] < 193 else "-",
                                    V[first[i]] if t[i] < 193 else "-",
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehingealert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
