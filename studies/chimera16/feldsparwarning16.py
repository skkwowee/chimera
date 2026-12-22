"""Feldspar. Timely first contact and recombined conditional help.

Score all side pauses including nulls with the same development
series resamples. For support use the first network's wounded
teammate distribution instead of that of the response network.
"""

import numpy as np
import pandas as pd
from feldsparscore16 import OUT, bootstrap, combine, development, load, losses, read, tasks, truth
from feldspartimer16 import MAIN, SPLITS, TEST, path, recode


def timer(z, s, k, h):
    with np.load(path(s, k)) as f:
        for field in ("r", "side", "tick"):
            np.testing.assert_array_equal(z[field], f[field])
        return restrict(f["pred"].astype(float), h)


def restrict(p, h):
    a = p[:, :180].reshape(-1, 5, 3, 12).copy()
    a[:, :, :h] = 0
    return a.reshape(-1, 180)


def main():
    z = load()
    trial = bootstrap(development()[0], z["r"])
    rows = []

    def compare(s, study, h, k, b, a, ref):
        rows.append(
            dict(
                split=s,
                study=study,
                warning=h,
                metric=k,
                ref=ref,
                n=len(b),
                base=a.mean(),
                score=b.mean(),
                **trial(a - b),
            )
        )

    for s in SPLITS:
        for h in (1, 2):
            gold = tasks(restrict(np.eye(183)[recode(z)], h))
            np.testing.assert_array_equal(gold["any"] > 0, (z["lead"] >= 32 * h) & (z["code"] < 180))
            b = losses(timer(z, s, "timer", h), gold)
            for ref in MAIN[1:] + (TEST if s == "strict" else ()):
                a = losses(timer(z, s, ref, h), gold)
                for k in ("joint", "actor", "dealer", "hurt", "safe", "lost", "any"):
                    compare(s, "timer", h * 32, k, b[k], a[k], ref)
        arm = read(z, s, "chronology")
        joint = read(z, s, "chain", True)
        target = truth(z, True)
        best = losses(combine(arm, joint), target, True)
        refs = dict(
            direct=read(z, s, "direct", True),
            chain=joint,
            place=combine(arm, read(z, s, "place", True)),
            silent=combine(read(z, s, "motion"), read(z, s, "motion", True)),
            basic=combine(read(z, s, "basic"), joint),
        )
        if s == "strict":
            for key in ("wrong", "prior", "team"):
                refs[key] = combine(read(z, s, key), read(z, s, key, True))
        for ref, p in refs.items():
            other = losses(p, target, True)
            for k in ("joint", "helper", "pair", "trade", "survive", "any"):
                compare(s, "combine", 0, k, best[k], other[k], ref)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "feldsparwarning.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
