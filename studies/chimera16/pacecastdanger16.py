"""Damage after frozen .40 pacecast first alerts, irrespective of future motion coverage.
Count any enemy firearm HP loss through horizon or earlier round end. Compare
to a uniform other living teammate per alert. Sight is a replay estimate.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts


def main(repaired=False):
    source = "paceprior" if repaired else "paceall"
    report = "pacecastdangerprior" if repaired else "pacecastdanger"
    dev = load_forecasts()[0]
    h = development()[1]
    stop = round_limits(dev)
    possible = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[..., 0]
    slots = np.arange(10)
    enemy = slots[:, None] // 5 != slots // 5
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"{source}-{split}-local.npz")
        r, j = data["r"], data["j"]
        f = dev.iloc[r].reset_index(drop=True)
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        p = data["fine"][:, 0]
        order = np.lexsort((j, -p, f.seconds.to_numpy(), rd))
        eligible = order[p[order] >= 0.4]
        first = eligible[np.unique(rd[eligible], return_index=True)[1]]
        r, j = r[first], j[first]
        assert len(r) == ((447 if split == "maps" else 452) if repaired else (450 if split == "maps" else 451))
        live = h[r, -1, :, 5] > 0
        i = np.arange(len(j))
        assert live[i, j].all()
        peer = live & (j[:, None] // 5 == slots // 5) & (j[:, None] != slots)
        valid = peer.any(1)
        seen = possible[r] & enemy & live[:, :, None] & live[:, None, :]
        view = seen.any(2)
        exposed = seen.any(1)
        ticks = gun[r]
        assert (ticks <= stop[r, None, None]).all()
        for sec in (1, 2):
            hit = (ticks > 0) & (ticks <= 64 * sec)
            dealt = hit.any(2)
            received = hit.any(1)
            metrics = dict(
                sees=view, seen=exposed, dealt=dealt, received=received, either=dealt | received, both=dealt & received
            )
            for scope, a in dict(
                all=j >= 0, t=j < 5, ct=j >= 5, quiet=~(view | exposed)[i, j], visible=(view | exposed)[i, j]
            ).items():
                b = a & valid
                for key, x in metrics.items():
                    own = x[i, j]
                    other = (x & peer).sum(1) / peer.sum(1).clip(min=1)
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            seconds=sec,
                            metric=key,
                            calls=a.sum(),
                            short_round=(a & (stop[r] < sec * 64)).sum(),
                            named_count=own[a].sum(),
                            named_rate=own[a].mean(),
                            paired=b.sum(),
                            paired_named=own[b].mean(),
                            teammate=other[b].mean(),
                            gap=(own - other)[b].mean(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{report}.csv", index=False)
    print(out.query("scope=='all' and split=='maps'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
