"""Iris. Does an explicit covering angle improve the joint forecast?
Score exact two-second casualty sets at active gun kills in development.
Compare the same width models Cross, Lane and Partner, and Heather.
All cue ablations act on the backbone. They retain Iris support terms.
Intervals use the same series resamples within each panel.
"""

import numpy as np
import pandas as pd
from gentianprice16 import law
from heatherscore16 import OUT, SPLITS, STATES, bootstrap, development, first, grade, load, truth
from heatherscore16 import read as previous
from irisnet16 import MAIN, TEST, path


def read(z, s, key):
    if key in ("graph", "independent", "counts", "sequence", "neutral"):
        return previous(z, s, key)
    with np.load(path(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["active"] & z["test"][s].any(0)))
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        p = f["pred"]
    state = p[:, 1024:1184].reshape(-1, 10, 16)
    dist = p[:, :1024].astype(float)
    dist /= dist.sum(1, keepdims=True)
    return i, dict(dist=dist, gun=state[:, :, :11], fate=state[:, :, 11:], win=p[:, 1184])


def main():
    d = development()[0]
    z, v = load()
    t = truth(z, v)
    rows = []
    for s in SPLITS:
        i = np.flatnonzero(z["active"] & z["test"][s].any(0))
        b = np.arange(len(i))
        r = z["r"][i]
        groups = dict(
            all=b,
            first=b[first(r, z["tick"][i], -i)],
            post=b[z["plant"][i]],
            last=b[z["live"][i].reshape(-1, 2, 5).sum(2).min(1) == 1],
        )
        stats = {k: bootstrap(d, r[j]) for k, j in groups.items()}
        pool = {}
        for key in MAIN + ("graph", "sequence") + (TEST if s == "strict" else ()):
            _, p = read(z, s, key)
            pool[key] = grade(z, v, t, i, p)
            if key == "cross":
                flat = law((p["dist"] @ STATES).clip(0, 1))
                pool[key + "_product"] = grade(z, v, t, i, dict(dist=flat))
        for model, refs in [
            ("cross", ("lane", "partner", "graph", "sequence", "cross_product") + (TEST if s == "strict" else ())),
            ("partner", ("lane", "graph")),
            ("lane", ("graph",) + (("plain",) if s == "strict" else ())),
        ]:
            for ref in refs:
                for group, j in groups.items():
                    for task, x in pool[model].items():
                        if task not in pool[ref] or (
                            group != "all" and task not in ("full", "counts", "double", "actor")
                        ):
                            continue
                        base = pool[ref][task][j]
                        loss = x[j]
                        rows.append(
                            dict(
                                split=s,
                                scope=group,
                                model=model,
                                ref=ref,
                                task=task,
                                n=len(j),
                                base=base.mean(),
                                score=loss.mean(),
                                **stats[group](base - loss),
                            )
                        )
                        if group == "all" and task == "full":
                            print(
                                s, model, ref, base.mean(), loss.mean(), rows[-1]["low"], rows[-1]["high"], flush=True
                            )
    pd.DataFrame(rows).to_csv(OUT / "irisscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
