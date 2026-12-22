"""Xenotime. Does a common directed score help both roles?
Compare the shared refit with the independent viewpoint logits.
Check the full sequence on every living player, then the first
intervening ally and their fate. Shared input controls jointly
remove new report channels and change generic cue history.
"""

import numpy as np
import pandas as pd
from xenotimescore16 import OUT, SPLITS, bootstrap, development, focus, load, losses, names, read, targets
from xenotimeshare16 import TEST, path


def main():
    z, _ = load()
    t = targets(z)
    _, d = focus(z, t)
    frame = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        for k in ("react", "direct", "shared") + (TEST if s == "strict" else ()):
            if k in ("react", "direct"):
                i, p, w = read(z, s, k)
            else:
                i, p, w = read(z, s, k, path)
            vals, probs = losses(z, d, t, i, p, w)
            y = np.eye(5)[d["who"][i] % 5] * d["y"][i, None]
            if k == "react":
                common = probs.sum(1)
            vals.update(names(probs, y, common))
            pool[k] = vals
        sel = d["eligible"][i]
        sets = dict(
            every=np.arange(len(i)),
            all=np.flatnonzero(sel),
            multiple=np.flatnonzero(sel & d["y"][i] & (d["mates"][i].sum(1) > 1)),
        )
        for scope, g in sets.items():
            stat = bootstrap(frame, z["r"][i[g]])
            for k, v in pool.items():
                if k == "shared":
                    continue
                for name, q in v.items():
                    section = "all"
                    if name in ("given", "rank"):
                        section = "multiple"
                    if name in ("full", "direction", "timing", "safe_all", "trade_all", "win"):
                        section = "every"
                    if scope != section:
                        continue
                    a, b = q[g], pool["shared"][name][g]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=name,
                            ref=k,
                            n=len(g),
                            base=a.mean(),
                            score=b.mean(),
                            **stat(a - b),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "xenotimecompare.csv", index=False, float_format="%.10f")
    print(out.query("ref=='react' and task in ['named','full','trade_all']").to_string(index=False))


if __name__ == "__main__":
    main()
