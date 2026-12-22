"""Aster. Separate the repeated killer from competing threats.

Scores average bystanders per impact. Conditional rows consider only
actual sequences. Repeated clocks and controls are exploratory.
"""

import numpy as np
import pandas as pd
from asterlife16 import SPLITS, TEST, path
from zinnialife16 import path as earlier
from zinniascore16 import OUT, bootstrap, development, first, load, outside, read, scores


def main():
    d = development()[0]
    t, _, v = load()
    x = np.arange(len(t["r"]))
    rows = []
    for s in (*SPLITS, "clean"):
        for rule in ("rival", "end", "split"):
            model = scores(v, read(t, s, rule, path))
            for key in ("end", "timed", "survive") + (TEST if s == "strict" and rule == "rival" else ()):
                if rule == key:
                    continue
                ref = scores(
                    v, read(t, s, key) if key == "timed" else read(t, s, key, earlier if key == "survive" else path)
                )
                for scope, k in (("all", x), ("first", first(t["r"], t["clock"], -x))):
                    for known in [False, True]:
                        retain = outside(t)
                        if known:
                            retain &= v["role"] < 10
                        i = k[retain[k].any(1)]
                        w = retain[i] / retain[i].sum(-1, keepdims=True)
                        stat = bootstrap(d, t["r"][i])
                        for task, a in model.items():
                            if task.endswith("given") != known:
                                continue
                            score = (a[i] * w).sum(1)
                            base = (ref[task][i] * w).sum(1)
                            rows.append(
                                dict(
                                    model=rule,
                                    split=s,
                                    task=task,
                                    scope=scope,
                                    ref=key,
                                    n=len(i),
                                    base=base.mean(),
                                    score=score.mean(),
                                    **stat(base - score),
                                )
                            )
                            if scope == "all" and task == "named":
                                print(s, rule, key, score.mean(), base.mean(), flush=True)
        pd.DataFrame(rows).to_csv(OUT / "asterlift.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
