"""Kalmia. Price victory before allocating probability to touch paths.
Evaluate the same named law and the implied T win on active kill
clocks. Half is an exploratory equal blend with Jasmine Finish.
Regular and tactical comparisons share the Kalmia score definitions.
All results development only.
"""

import numpy as np
import pandas as pd
from kalmianet16 import path as earlier
from kalmiapath16 import MAIN, TEST, path
from kalmiascore16 import OUT, SPLITS, bootstrap, compare, data, development, panels, rate, read


def main():
    z = data()
    d = development()[0]
    rows = []
    for s in SPLITS:
        controls = TEST if s == "strict" else ()
        pool = {}
        win = {}
        for key in MAIN + ("linked", "direct") + controls:
            i, p = read(z, s, key, earlier if key in ("direct", "linked") else path)
            pool[key] = rate(z, i, p)
            win[key] = p["derived"]
        tests = [("deadline", key) for key in ("winner", "hazard", "linked", "direct") + controls]
        tests.extend([("winner", "direct"), ("winner", "linked")])
        compare(d, z, i, s, pool, tests, rows)
        groups = panels(z, i)
        with np.load(OUT / f"jasminevalue-{s}-local.npz") as f:
            source = f["idx"]
            baseline = f["finish"]
        y = z["win"][i]
        for label, j in groups.items():
            if label == "regular":
                continue
            idx = z["idx"][i[j]]
            h = np.searchsorted(source, idx)
            np.testing.assert_array_equal(source[h], idx)
            prior = baseline[h]
            old = (prior - y[j]) ** 2
            stat = bootstrap(d, z["r"][i[j]])
            for key in MAIN + ("linked", "direct"):
                p = win[key][j]
                for task, value in dict(raw=p, half=(p + prior) / 2).items():
                    new = (value - y[j]) ** 2
                    rows.append(
                        dict(
                            split=s,
                            scope=label,
                            task=task,
                            model=key,
                            ref="finish",
                            n=len(j),
                            base=old.mean(),
                            score=new.mean(),
                            **stat(old - new),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "kalmiastage.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
