"""Aster. Compare intercept and teammate-race features, development only."""

import pandas as pd
from asterpace16 import TEST, path
from asterscore16 import OUT, SPLITS, bootstrap, data, development, groups, labels, read, score


def main():
    t, b = data()
    d = development()[0]
    mark = labels(t, b)[0]
    masks = groups(t, b)
    stats = {k: bootstrap(d, t["r"][i]) for k, i in masks.items()}
    rows = []
    for s in (*SPLITS, "clean"):
        j, drop = read(t, s, "race", path)
        a = score(b, mark, j, drop)
        for key in ("chain", "stop") + (TEST if s == "strict" else ()):
            q = score(b, mark, *read(t, s, key)) if key == "chain" else score(b, mark, *read(t, s, key, path))
            for scope, i in masks.items():
                if scope in ("manual", "fatal") and (s != "strict" or key not in ("chain", "stop")):
                    continue
                for task, v in q.items():
                    if task == "release" and not scope.startswith("held"):
                        continue
                    if task not in ("full", "pickup", "name") and ("first" in scope):
                        continue
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            ref=key,
                            n=len(i),
                            pickups=(b["who"][i] < 5).sum(),
                            base=v[i].mean(),
                            score=a[task][i].mean(),
                            **stats[scope](v[i] - a[task][i]),
                        )
                    )
                    if scope == "ground" and task in ("full", "pickup") and key in ("chain", "stop"):
                        print(s, key, task, v[i].mean(), a[task][i].mean(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "asterrace.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
