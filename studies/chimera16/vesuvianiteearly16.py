"""Vesuvianite. Evaluate forecasts before the half-second pause.

Keep injury and +16 samples separate. At each age score entire
casualty distributions, death risks and pairwise hit and safe
kill rates. Outside excludes both members of the injury and any
two opponents who exchanged recent damage. Average within each
pause then across valid pauses. Spectator development only.
"""

import numpy as np
import pandas as pd
from axiniteprice16 import OUT, bootstrap, counts, development, opposing
from tourmaliniteprice16 import joint
from vesuvianitewalk16 import MAIN, SPLITS, TEST, load, path


def main():
    z = load()
    d = development()[0]
    early = z["age"] < 32
    keys = ("r", "tick", "v", "age", "valid", "ten_live", "ten_y", "side", "edge", "ten_k", "edge_y")
    bank = {a: {k: z[k][z["age"] == a] for k in keys} for a in (0, 16)}
    stats = {}
    for a, t in bank.items():
        t["outside"] = opposing(t)
        t["enough"] = t["outside"].any((1, 2))
        t["counts"] = counts(t["ten_live"], t["ten_y"][:, :, 2].astype(float), t["side"])
        stats[a, False] = bootstrap(d, t["r"])
        stats[a, True] = bootstrap(d, t["r"][t["enough"]])
    rows = []
    for s in SPLITS:
        for k in MAIN + (TEST if s == "strict" else ()):
            with np.load(path(s, k)) as f:
                for key in ("r", "tick", "v", "age"):
                    np.testing.assert_array_equal(f["early_" + key], z[key][early])
                p = f["prior"].astype(float)
                hit = f["hit"].astype(float)
                safe = f["safe"].astype(float)
            for a, t in bank.items():
                m = z["age"][early] == a
                q, death, _ = joint(t, p[:, m])
                live = t["ten_live"]
                obj = dict(
                    counts=((t["counts"] - q) ** 2).sum(1),
                    death=(((death - t["ten_y"][:, :, 2]) ** 2) * live).sum(1) / live.sum(1),
                )
                for task, pred, j in (("hit", hit[m], 1), ("safe", safe[m], 3)):
                    err = (pred - t["edge_y"][..., j]) ** 2
                    for scope in ("valid", "outside"):
                        keep = t[scope]
                        ok = keep.any((1, 2))
                        obj[scope + "_" + task] = (err * keep).sum((1, 2))[ok] / keep.sum((1, 2))[ok]
                if k == "fresh":
                    t["model"] = obj
                    continue
                for task, b in obj.items():
                    v = t["model"][task]
                    stat = stats[a, task.startswith("outside")]
                    rows.append(
                        dict(split=s, age=a, ref=k, task=task, n=len(v), base=b.mean(), score=v.mean(), **stat(b - v))
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "vesuvianiteearly.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and ref=='here' and task in ['counts','outside_hit']").to_string(index=False))


if __name__ == "__main__":
    main()
