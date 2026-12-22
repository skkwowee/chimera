"""Orpiment. Compare integrated transfer forecasts, development only.

Primary event race against direct plant on the same clocks and
budget. Combine carrier race and direct and logistic in equal shares
within each casualty branch, then estimate win chances given plant
or no plant. Other contrasts exploratory. Bootstrap fixed series.
"""

import numpy as np
import pandas as pd
from history16 import development
from orpimentbank16 import BINS, OUT, SPLIT, read
from orpimentcargo16 import FILE as CARGO
from orpimentfire16 import FILE as FIRE
from orpimentprice16 import FILE as PRICE
from orpimentreach16 import FILE as REACH
from tidetail16 import intervals

FILE = OUT / "orpimentscore-review-local.npz"


def gather(file, z, s):
    with np.load(file) as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(f[k], z[k])
        return {k[len(s) + 1 :]: f[k].astype(float) for k in f.files if k.startswith(s + "_")}


def assess(rows, z, frame, s, target, actual, pred, primary):
    names = list(pred)
    costs = np.stack([((q - actual) ** 2).reshape(len(q), -1).sum(1) for q in pred.values()], 1)
    first = np.unique(z["r"], return_index=True)[1]
    for mode, ix in [("all", np.arange(len(costs))), ("first", first)]:
        sub = costs[ix]
        mean = sub.mean(0)
        for main in primary:
            j = names.index(main)
            r = intervals(frame.iloc[ix], np.ones(len(ix)), sub - sub[:, j : j + 1])
            for i, k in enumerate(names):
                if k == main:
                    continue
                rows.append(
                    dict(
                        split=s,
                        scope=mode,
                        task=target,
                        n=len(ix),
                        model=main,
                        ref=k,
                        score=mean[j],
                        base=mean[i],
                        gain=mean[i] - mean[j],
                        forecast=pred[main][ix].mean() if actual.ndim == 1 else None,
                        observed=actual[ix].mean() if actual.ndim == 1 else None,
                        **{key: v[i] for key, v in r.items()},
                    )
                )


def main():
    z = read()
    frame = development()[0].iloc[z["r"]]
    rows = []
    cause = np.eye(5)[z["case"]]
    event = cause[:, :4, None] * (np.searchsorted(BINS, z["clock"])[:, None] == np.arange(4))[:, None]
    label = np.c_[event.transpose(0, 2, 1).reshape(-1, 16), cause[:, 4]]
    plant = z["case"] == 0
    for s in SPLIT:
        f = gather(FIRE, z, s)
        r = gather(REACH, z, s)
        price = gather(PRICE, z, s)
        with np.load(CARGO) as c:
            logit = c[s]
        risk = {k: q[:, :5] for k, q in f.items() if k not in ("direct", "single")}
        risk.update(direct=f["direct"][:, 22:27], head=f["race"][:, 22:27], full=r["full"][:, :5])
        assess(rows, z, frame, s, "cause", cause, risk, ["race", "full"])
        time = {k: np.c_[q[:, 6:22], q[:, 4]] for k, q in f.items() if k not in ("direct", "single")}
        assess(rows, z, frame, s, "clock", label, time, ["race"])
        for j, b in enumerate(BINS[:3]):
            a = {k: v[:, : 4 * (j + 1) : 4].sum(1) for k, v in time.items()}
            assess(rows, z, frame, s, "plant" + str(b), plant & (z["clock"] <= b), a, ["race"])
        for j, k in enumerate(["plant", "sweep", "deny", "other", "open"]):
            if j:
                assess(rows, z, frame, s, k, cause[:, j], {key: v[:, j] for key, v in risk.items()}, ["full"])
        plans = {k: q[:, 0] for k, q in risk.items()}
        plans["direct_soft"] = plans["direct"]
        plans.update(
            direct=f["direct"][:, 27],
            head_binary=f["race"][:, 27],
            previous=price["oldplant"],
            logistic=price["plant"],
            cargo=(logit * z[s]).sum(1),
        )
        if "single" in f:
            plans["single"] = f["single"][:, 27]
        for k, v in r.items():
            if k.endswith("_plant") and k != "full_plant":
                plans["zone_" + k[:-6]] = (v * z[s]).sum(1)
        mix = (r["full_plant"] + r["direct_plant"] + logit) / 3
        plans["blend"] = (mix * z[s]).sum(1)
        win = {k: q[:, 5] for k, q in f.items() if k not in ("direct", "single")}
        win.update(direct=f["direct"][:, 28], full=r["full"][:, 5], zone_direct=r["direct"][:, 7])
        for k, v in price.items():
            if k not in ("plant", "oldplant", "yes", "no", "blocked", "preempt", "open"):
                win["cpu_" + k] = v
        for k, p in [("staged", mix), ("given", plant[:, None]), ("cargo", logit), ("zone", r["full_plant"])]:
            win[k] = ((price["yes"] * p + price["no"] * (1 - p)) * z[s]).sum(1)
        win["blend"] = (win["cpu_old"] + win["staged"]) / 2
        assess(rows, z, frame, s, "plant", plant, plans, ["race", "full", "blend"])
        assess(rows, z, frame, s, "win", z["win"], win, ["race", "staged", "blend"])
        print(s, np.mean((plans["blend"] - plant) ** 2), np.mean((win["blend"] - z["win"]) ** 2), flush=True)
        if s == "strict":
            np.savez_compressed(
                FILE,
                r=z["r"],
                tick=z["tick"],
                phase=risk["full"],
                plant=plans["blend"],
                previous=plans["previous"],
                time=time["race"],
                win=win["blend"],
                stage=win["staged"],
            )
    pd.DataFrame(rows).to_csv(OUT / "orpimentscore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
