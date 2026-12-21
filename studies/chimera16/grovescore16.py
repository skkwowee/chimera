"""Held development checks for the three timed GPU forecasts.

One vote per series, round and injury. Living actors receive equal
weight at impact. Fixed-prediction series bootstrap. The strict focus
is step 224. All three checkpoints are exploratory. The local ablation
drops only the round outcome. Its win logit has no predictive head
training so it is omitted from the win comparisons.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from grovegrid16 import ACTIONS, FILE, HORIZONS
from grovenet16 import KEYS, POINTS, SPLITS, file
from history16 import OUT, development
from leanwarn16 import first
from order16 import weights


def main():
    d = development()[0]
    with np.load(FILE) as f:
        g = dict(f)
    with np.load(OUT / "estuarybank-local.npz") as f:
        z = {k: f[k] for k in ["live", "r", "tick", *(s + "_test" for s in SPLITS)]}
    for k in ["r", "tick"]:
        np.testing.assert_array_equal(z[k], g[k])
    rows = []
    for split in SPLITS:
        use = z[split + "_test"].any(0)
        r = z["r"][use]
        live = z["live"][use]
        tick = z["tick"][use]
        truth = g["y"][use]
        frame = d.iloc[r]

        def read(path, r=r, tick=tick):
            with np.load(path) as f:
                np.testing.assert_array_equal(r, f["r"])
                np.testing.assert_array_equal(tick, f["tick"])
                return dict(f)

        pred = {k: read(file(split, k)) for k in KEYS}
        old = read(OUT / f"fordpath-{split}-pure-local.npz")
        base = read(OUT / f"fordvalue-{split}-local.npz")
        scopes = dict(all=np.arange(len(r)))
        if split == "strict":
            scopes["first"] = first(r >= 0, r, tick)
        for scope, idx in scopes.items():
            sample = frame.iloc[idx]
            w = weights(sample)

            def assess(
                task,
                t,
                values,
                target,
                key,
                ref,
                step,
                w=w,
                idx=idx,
                sample=sample,
                live=live,
                scope=scope,
                split=split,
            ):
                def stats(p):
                    raw = p[idx].astype(float)
                    loss = (raw - target[idx]) ** 2
                    if raw.ndim == 1:
                        return loss, raw, target[idx]
                    mass = live[idx] / live[idx].sum(1)[:, None]
                    return tuple((x * mass).sum(1) for x in (loss, raw, target[idx]))

                a = stats(values[ref])[0]
                b, p, y = stats(values[key])
                diff = a - b
                ci = compare(sample, diff, w)
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        n=len(idx),
                        ticks=t,
                        step=step,
                        task=task,
                        ref=ref,
                        model=key,
                        base=w @ a,
                        score=w @ b,
                        gain=w @ diff,
                        forecast=w @ p,
                        observed=w @ y,
                        low=ci["series_low"],
                        high=ci["series_high"],
                    )
                )

            for step in POINTS:
                if scope != "all" and step != 224:
                    continue
                for t, task, label in [(0, "win", frame.win.to_numpy()), (960, "plant", g["plant"][use] <= 960)]:
                    values = {k: v[task + str(step)] for k, v in pred.items()}
                    if task == "win":
                        values.update(direct=base["direct"], counts=base["mechanics"])
                        refs = ["direct", "counts", "peer", "plain"]
                    else:
                        refs = ["peer", "local", "stale", "plain"]
                    for ref in refs:
                        assess(task, t, values, label, "drive", ref, step)
                for j, t in enumerate(HORIZONS):
                    for k, task in enumerate(ACTIONS):
                        if (step != 224 or scope != "all") and (
                            t == 32 or task not in ["death", "trade", "deal", "occupy", "close"]
                        ):
                            continue
                        values = {m: v["actor" + str(step)][:, :, j, k] for m, v in pred.items()}
                        refs = ["local"]
                        if step == 224:
                            refs += ["plain", "muted", "stale", "peer"] if scope == "all" else ["peer"]
                            if t == 128 and k < 3:
                                values["ford"] = old["player224"][:, :, k]
                                refs += ["ford"]
                        for ref in refs:
                            assess(task, t, values, truth[:, :, j, k], "drive", ref, step)
        print(split, len(rows), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "grovescore.csv", index=False, float_format="%.9f")
    print(
        table[
            (table.split == "strict")
            & (table.scope == "all")
            & (table.ref == "peer")
            & (table.ticks == 320)
            & (table.step == 224)
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
