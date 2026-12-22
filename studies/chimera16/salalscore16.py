"""Salal held development scoring. Lower losses are better.

Primary = sum of six squared errors for the identity of the first
teammate to hit the shooter if this occurs in +33..128 ticks. The
sixth outcome includes all earlier and absent hits. Fixed at impact
for all three clocks. Keep early conclusions and round endings in the
primary. Open restricts to undecided episodes at +16, for comparisons
at that time only. Series intervals hold predictions fixed. Secondary
projections use identical fit sizes within each clock. Round outcomes
are for the injured side and are scored on an injury-weighted sample.
"""

import sys

import numpy as np
import pandas as pd
import salalnet16 as base
import salalplus16 as plus
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap


def read(t, s, key, model=base):
    with np.load(model.path(s, key)) as f:
        for k in ("r", "e"):
            np.testing.assert_array_equal(t[k], f[k])
        return f["pred"].astype(float)


def loss(t, p):
    def joint(y, q):
        return ((np.eye(q.shape[1])[y] - q) ** 2).sum(1)

    late = (t["first"] > 32) & (t["first"] <= 128)
    name = np.where(late, t["name"], 5)
    return dict(
        named=joint(name, p[:, :6]),
        any=(late - (1 - p[:, 5])) ** 2,
        fate=joint(t["outcome"], p[:, 12:16]),
        trade=((t["outcome"] == 3) - p[:, 15]) ** 2,
        kill=((t["outcome"] >= 2) - p[:, 14:16].sum(1)) ** 2,
        death=((t["taken"] <= 128) - p[:, 17]) ** 2,
        conversion=(t["lost"] - p[:, 18]) ** 2,
        win=(t["won"] - p[:, 16]) ** 2,
    )


def open_cases(t):
    row = np.arange(len(t["r"]))
    live = t["alive"][:, :, 2]
    return (t["first"] > 16) & live[row, t["threat"]] & (live[:, :5] & t["ally"]).any(1)


def main():
    with np.load(base.FILE) as f:
        t = dict(f)
    d = development()[0]
    r = t["r"]
    n = len(r)
    k = np.arange(n)
    at = first(r, t["clock"], -k)
    ready = open_cases(t)
    checks = dict(all=k, first=at, open=k[ready])
    boot = {name: bootstrap(d, r[v]) for name, v in checks.items()}
    rows = []
    for s in base.SPLITS:
        strict = s == "strict"
        fits = {key: read(t, s, key) for key in base.MAIN + (base.TEST if strict else ())}
        compare = [("full", key) for key in fits if key != "full"]
        if "--base" not in sys.argv:
            for key in plus.MAIN + (plus.TEST if strict else ()):
                fits["project_" + key] = read(t, s, key, plus)
            compare += [
                ("project_motion", "project_" + key)
                for key in (plus.MAIN + (plus.TEST if strict else ()))
                if key != "motion" and not key.endswith("0")
            ]
            compare += [("project_motion", "full"), ("project_motion0", "start"), ("project_motion0", "project_hold0")]
            if strict:
                compare += [("project_motion0", "project_reverse0")]
        weights = {key: loss(t, p) for key, p in fits.items()}
        for model, ref in compare:
            for scope, ix in checks.items():
                if scope != "all" and (
                    not strict
                    or ref not in ("stale", "direct", "project_hold", "project_reverse", "local", "still", "delay")
                ):
                    continue
                for name, a in weights[model].items():
                    if ref == "winner" and name != "win":
                        continue
                    b = weights[ref][name]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            target=name,
                            model=model,
                            ref=ref,
                            n=len(ix),
                            pred=a[ix].mean(),
                            base=b[ix].mean(),
                            **boot[scope]((b - a)[ix]),
                        )
                    )
        q = fits["full"]
        valid = (t["first"] > 32) & (t["first"] <= 128)
        prop = q[:, :5].max(1)
        print(
            s, n, len(at), ready.sum(), valid.sum(), prop.sum(), (q[:, :5].argmax(1)[valid] == t["name"][valid]).sum()
        )
    frame = pd.DataFrame(rows)
    print(frame[(frame.target == "named") & (frame.scope == "all")].to_string(index=False))
    if "--base" not in sys.argv:
        frame.to_csv(OUT / "salalscore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
