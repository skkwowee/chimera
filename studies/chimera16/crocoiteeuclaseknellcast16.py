"""Earliest spectator alerts for teammate damage and loss of the attacker."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellanswer16 import OUT, SPLITS, data, store


def main():
    b, d, v = data()
    ids = v["r"]
    ticks = v["read"]
    rows = []
    n = len(np.unique(ids))
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, g, h, gun, kind, _ = f["events"].T
    good = (kind == 1) & (gun == 1) & (g >= 0) & (h >= 0) & (g < 10) & (h < 10) & (g // 5 != h // 5)
    keys = np.r_[np.sort((r[good].astype(np.int64) * 100 + h[good]) * 10**7 + t[good]), 10**17]
    base = (ids * 100 + v["g"]) * 10**7 + ticks
    death = keys[np.searchsorted(keys, base, "right")] - base
    with np.load(store("risk")) as net:
        for split in SPLITS:
            for name in ("age100", "watch100", "visible100", "helper100"):
                p = net[split + "_" + name]
                for kind, risk, yes, lag, cuts in (
                    ("helper", p[:, 0], v["label"] == 3, v["time"], (0.08, 0.12, 0.16, 0.2)),
                    ("attacker", p[:, 2], v["targets"][:, 1] > 0, death, (0.4, 0.5, 0.6, 0.7)),
                ):
                    for cut in cuts:
                        q = np.flatnonzero(risk >= cut)
                        q = q[np.lexsort((ticks[q], ids[q]))]
                        q = q[np.unique(ids[q], return_index=True)[1]]
                        if not len(q):
                            continue
                        hit = q[yes[q]]
                        lead = lag[hit] / 64
                        rows.append(
                            dict(
                                split=split,
                                mode=name,
                                kind=kind,
                                cut=cut,
                                total=n,
                                n=len(q),
                                hits=len(hit),
                                miss=len(q) - len(hit),
                                observed=len(hit) / len(q),
                                predicted=risk[q].mean(),
                                coverage=len(q) / n,
                                lead=np.median(lead) if len(hit) else np.nan,
                                timely=(lead >= 0.5).sum(),
                            )
                        )
                        if name == "visible100" and split == "strict" and cut in (0.12, 0.5):
                            for subset in (hit, q[~yes[q]]):
                                for i in subset[:4]:
                                    print(
                                        kind,
                                        ids[i],
                                        ticks[i],
                                        round(risk[i], 3),
                                        v["g"][i],
                                        v["v"][i],
                                        v["age"][i],
                                        v["lag"][i],
                                        v["label"][i],
                                        v["time"][i],
                                        v["actor"][i],
                                        death[i] if v["targets"][i, 1] else "-",
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseknellcast.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
