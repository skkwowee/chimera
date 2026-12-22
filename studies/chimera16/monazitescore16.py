"""Monazite. Score timing, casualty sets, trades and round result.

Primary for acoustics is joint opponent and time Brier for the
two-period bearings versus existing four-bin anonymous channels
at twice the original training duration. Primary for guns is the
same score for Timer versus the integrated model with original
updates. Report fixed-prediction paired series intervals. Within a
clock each live player gets equal weight on personal targets.
Use the same count-conditioned Bayberry conversion throughout.
All development clocks retained. Spectator forecasts only.
"""

import numpy as np
import pandas as pd
from allanitescore16 import OUT, SPLIT, bank, boot, groups, read, score
from bastnasitebay16 import path as bay
from bastnasiteclock16 import path as old
from bastnasitetime16 import labels, timing
from monaziteear16 import TEST as sound
from monaziteear16 import path as ear
from monazitenet16 import TEST as guns
from monazitenet16 import path as timer


def predictions(z, s):
    with np.load(bay(s)) as f:
        np.testing.assert_array_equal(f["e"], z["t"]["e"])
        cost, active, base, original = f["cost"], f["active"], f["base"], f["bay"]

    def evaluate(p):
        live = z["t"]["live"]
        y = z["time"]
        time = p["time"].astype(float)
        np.testing.assert_allclose(time.sum(3), p["gun"], atol=1e-6)
        a = timing(time, y, live)
        e = score(z, p, cost, base)
        assert (p["count"] * ~active).sum(1).max() < 1e-7
        for k in ("death", "counts", "sets", "hit", "reply", "win", "head", "peak", "lines"):
            a[k] = e[k]

        def avg(x):
            return (x * live).sum(1) / live.sum(1)

        late = p["death"] - p["early"]
        truth = (z["loss"] > 0) & (z["t"]["dt"] >= 80)
        assert late.min() > -1e-5
        a["late"] = avg((late - truth) ** 2)
        window = time[:, :, :, 3].sum(2) + late
        target = y[:, :, :, 3].sum(2) + truth
        a["window"] = avg((window - target) ** 2)
        return a

    return evaluate, dict(direct=(base - z["y"]) ** 2, original=(original - z["y"]) ** 2)


def study(acoustic=False):
    z = bank()
    z["time"] = labels(z)
    masks = groups(z)
    mask = z["t"]["signal"][:, :, :4, 4:] > 0
    for i, k in enumerate(["step", "fire"]):
        masks[k] = np.flatnonzero((mask[..., i].any(2) & z["t"]["live"]).any(1))
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in ("strict",) if acoustic else SPLIT:
        evaluate, base = predictions(z, s)
        if acoustic:
            root, where, controls = "bearing", ear, sound[1:]
            refs = [("anonymous", "long", old)]
        else:
            root, where, controls = "timer", timer, guns if s == "strict" else ()
            refs = [("integrate", "integrate", old)]
            if s == "strict":
                refs.append(("old_long", "long", old))
        refs.extend((k, k, where) for k in controls)
        primary = evaluate(read(z, s, root, where))
        losses = {name: evaluate(read(z, s, k, src)) for name, k, src in refs}
        if not acoustic:
            losses.update({k: dict(win=u) for k, u in base.items()})

        def add(model, name, tag, i, task, a, b, s=s):
            rows.append(
                dict(
                    split=s,
                    scope=tag,
                    model=model,
                    ref=name,
                    task=task,
                    n=len(i),
                    score=a[i].mean(),
                    base=b[i].mean(),
                    **stats[tag](b[i] - a[i]),
                )
            )

        for name, loss in losses.items():
            for tag, i in masks.items():
                if name in controls and tag not in ("all", "active", "empty", "step", "fire", "multiple"):
                    continue
                for task, u in loss.items():
                    if task in ("peak", "lines") and tag not in (
                        "active",
                        "first",
                        "single",
                        "shared",
                        "separate",
                        "multiple",
                    ):
                        continue
                    add(root, name, tag, i, task, primary[task], u)
        if not acoustic and s == "strict":
            for name, ref in [("long", "old_long"), ("angle", "quiet")]:
                for task in losses[name]:
                    tag = "active" if task in ("peak", "lines") else "all"
                    add(name, ref, tag, masks[tag], task, losses[name][task], losses[ref][task])
    out = pd.DataFrame(rows)
    out.to_csv(OUT / ("monazitesound.csv" if acoustic else "monazitescore.csv"), index=False, float_format="%.10f")
    print(out.query("scope=='all' and task=='joint'").to_string(index=False))


if __name__ == "__main__":
    study()
