"""Zirconolite. Does branching on predicted shot timing help?
Use the same post-pause goals regardless of earlier fire. Compare
the direct and conditional ridge models, the competitive neural
network, and a 50-50 forecast average. Bootstrap series with
development fits fixed. Repeated search limits interpretation.
"""

import numpy as np
import pandas as pd
from history16 import development
from rotateroute16 import bootstrap
from zirconolitechain16 import MAIN, SPLITS, TEST, load, path, sample
from zirconolitescore16 import OUT, read

TASK = ("hit", "safe", "trade")


def predictions(z, i, j, s, key):
    with np.load(path(s, key)) as f:
        np.testing.assert_array_equal(f["i"], i)
        np.testing.assert_array_equal(f["j"], j)
        p = f["pred"]
    net = read(z, s, key)[0]
    deep = np.column_stack([net[k][i, j] for k in TASK])
    return dict(direct=p[:, :3], timed=p[:, 3:6], single=p[:, 6:9], deep=deep, mix=0.5 * (deep + p[:, 3:6]))


def main():
    z = load()
    i, j, y = sample(z)
    d = development()[0]
    scopes = dict(quiet=z["quiet"][i, j], exact=z["exact"][i], broad=~z["exact"][i])
    stats = {k: bootstrap(d, z["r"][i[m]]) for k, m in scopes.items()}
    rows = []
    for s in SPLITS:
        table = {k: predictions(z, i, j, s, k) for k in MAIN + (TEST if s == "strict" else ())}
        for scope, m in scopes.items():
            for ref, t in table.items():
                if scope != "quiet" and ref not in ("joint", "own", "update"):
                    continue
                for model, base in (
                    [("timed", "timed"), ("mix", "mix"), ("deep", "deep")]
                    if ref != "joint"
                    else [("timed", "direct"), ("timed", "single"), ("timed", "deep"), ("mix", "deep")]
                ):
                    for col, name in enumerate(TASK):
                        p = table["joint"][model][m, col]
                        q = t[base][m, col]
                        obs = y[m, col + 2]
                        a = (obs - p) ** 2
                        b = (obs - q) ** 2
                        rows.append(
                            dict(
                                split=s,
                                scope=scope,
                                task=name,
                                model=model,
                                ref=ref,
                                method=base,
                                n=len(p),
                                observed=obs.sum(),
                                expected=p.sum(),
                                base=b.mean(),
                                score=a.mean(),
                                **stats[scope](b - a),
                            )
                        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "zirconolitefire.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and scope=='quiet' and task=='hit' and ref=='joint'").to_string(index=False))


if __name__ == "__main__":
    main()
