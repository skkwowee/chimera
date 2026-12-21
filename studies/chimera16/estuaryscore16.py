"""Held development comparison for the ten-player actor networks.

Use equal weights per series, round and injury for the win score.
For individual outcomes average squared error among living players at
each injury before the same weighting. The main comparator is the
separate focal and remaining pools in estuaryvalue. Single-seed rows
show training variation. The bootstrap resamples series, holding model
selection, fits and ensembles fixed. All checkpoints are exploratory.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from estuarynet16 import MODELS, POINTS, SPLITS, TARGETS, file
from history16 import OUT, development
from leanwarn16 import first
from order16 import weights


def assess(d, z, split, files, keys, points, seeds=True):
    use = z[split + "_test"].any(0)
    r = z["r"][use]
    live = z["live"][use]
    tick = z["tick"][use]
    y = z["win"][use]
    labels = z["labels"][use][:, :, [0, 1, 2, 3, 7, 8]]
    with np.load(OUT / f"estuaryvalue-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_array_equal(tick, f["tick"])
        win = dict(roster=f["0"], focal=f["focal"], pooled=f["direct"], split=f["split"])
    with np.load(OUT / f"deltarisk-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        base = f["cover"][:, :, [0, 1, 2, 3, 7, 8]]
    with np.load(OUT / "deltatrade-local.npz") as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        base[:, :, 2] = f["current"][use, :, 0]
    frame = d.iloc[r]
    w = weights(frame)
    result = []
    firstcase = first(r >= 0, r, tick)
    level = live[:, :5].sum(1) == live[:, 5:].sum(1)
    scopes = dict(all=(np.arange(len(r)), w))
    if split == "strict":
        for key, idx in [("first", firstcase), ("even", np.flatnonzero(level)), ("uneven", np.flatnonzero(~level))]:
            scopes[key] = (idx, weights(frame.iloc[idx]))

    def losses(p):
        return (((p - labels) ** 2) * live[:, :, None]).sum(1) / live.sum(1)[:, None]

    for point in points:
        person = dict(linear=losses(base))
        for name in keys:
            v = files[name]
            np.testing.assert_array_equal(r, v["r"])
            np.testing.assert_array_equal(tick, v["tick"])
            pred = v["win" + str(point)]
            win[name] = pred
            person[name] = losses(v["player" + str(point)])
            if seeds:
                for k, one in enumerate(v["seeds" + str(point)]):
                    win[name + str(k)] = one
        focus = keys[0]
        win["blend"] = (win["split"] + win[focus]) / 2
        for scope, (idx, mass) in scopes.items():
            for ref, key in [(k, focus) for k in ["roster", "focal", "pooled", "split", *keys[1:]]] + [
                ("split", "blend")
            ]:
                if scope != "all" and ref not in ("split", "pooled"):
                    continue
                before = (win[ref][idx] - y[idx]) ** 2
                after = (win[key][idx] - y[idx]) ** 2
                result.append(
                    dict(
                        split=split,
                        scope=scope,
                        n=len(idx),
                        step=point,
                        task="win",
                        ref=ref,
                        model=key,
                        base=mass @ before,
                        score=mass @ after,
                        gain=mass @ (before - after),
                        forecast=mass @ win[key][idx],
                        observed=mass @ y[idx],
                        **compare(frame.iloc[idx], before - after, mass),
                    )
                )
        if seeds:
            for name in keys:
                for k in range(len(files[name]["seeds" + str(point)])):
                    score = w @ (win[name + str(k)] - y) ** 2
                    result.append(
                        dict(
                            split=split,
                            scope="all",
                            n=len(r),
                            step=point,
                            task="seed",
                            model=name + str(k),
                            score=score,
                        )
                    )
        for ref in ["linear", *keys[1:]]:
            if ref == "direct":
                continue
            for j, task in enumerate(TARGETS):
                diff = person[ref][:, j] - person[focus][:, j]
                result.append(
                    dict(
                        split=split,
                        scope="all",
                        step=point,
                        n=len(r),
                        task=task,
                        ref=ref,
                        model=focus,
                        base=w @ person[ref][:, j],
                        score=w @ person[focus][:, j],
                        gain=w @ diff,
                        **compare(frame, diff, w),
                    )
                )
    return result


def report(filefn, keys, points, name):
    d = development()[0]
    with np.load(OUT / "estuarybank-local.npz") as f:
        z = {k: f[k] for k in f if k.endswith("_test") or k in ("live", "r", "tick", "labels", "win")}
    rows = []
    for split in SPLITS:
        files = {}
        for k in keys:
            with np.load(filefn(split, k)) as f:
                files[k] = dict(f)
        rows.extend(assess(d, z, split, files, keys, points))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.9f")
    keep = (
        (frame.scope == "all")
        & (frame.split == "strict")
        & frame.ref.isin(["linear", "split", "direct", "solo", "rotate"])
    )
    print(
        frame.loc[
            keep & ((frame.task == "win") | (frame.step == points[-1])),
            ["step", "task", "ref", "model", "base", "score", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    report(file, MODELS, POINTS, "estuaryscore")
