"""Does route coverage change who is at risk after ordinary combat forecasts?

Apply a held correction to the casualty set distribution. Within each
side, refit which living player becomes one of the first two casualties,
with or without route rays. If both casualties are on that side, split
the conditional target. Transport the change in log scores to each set
at half magnitude. Hold the probability of each pair of team counts
fixed. Also measure the effects on the C4-access forecast.
"""

import numpy as np
import pandas as pd
from breachgrid16 import MASK, grid
from commitjoint16 import data
from commitstrict16 import compare
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from replymix16 import load
from triggercue16 import refit
from volleyfirst16 import folds


def features(g):
    r = g["r"]
    n = len(r)
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        s = f["state"][:, 5 * J + I % 5]
        near = s[:, :, 0]
        aim = s[:, :, 2] * s[:, :, 16]
        opening = np.maximum(f["forward"][:, 5 * J + I % 5, 0], f["side"][:, 5 * J + I % 5, :2].max(2))
        local = np.stack(
            [near, aim, aim * near, aim * s[:, :, 9], opening, aim * opening, s[:, :, 13], s[:, :, 9]], axis=2
        ).reshape(n, 10, 5, -1)
    p = 5 * np.where(I < 5, I, J) + np.where(I < 5, J % 5, I % 5)
    with np.load(OUT / "triggerpath-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        path = f["x"][:, p].reshape(n, 10, 5, -1).max(2)

    def site(v):
        return v.swapaxes(1, 2).reshape(n, 10, -1)

    base = np.concatenate(
        [
            local.max(2),
            local.sum(2),
            path,
            g["signals"][:, 1],
            np.stack([g["health"], g["gear"], g["carrier"], g["stride"][:, -1]], axis=2),
            site(np.exp(-g["route"] / 1200)),
            site(g["step"]),
            site(g["align"][:, :, :, [0, 3]]),
        ],
        axis=2,
    )
    bank = dict(base=base)
    with np.load(OUT / "breachlane-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        for name, key in [("full", "x"), ("wrong", "wrong"), ("back", "back")]:
            v = f[key]
            weighted = v[:, :, :, 6, None] * g["align"][:, :, :, [0, 3]]
            bank[name] = np.concatenate([base, site(v), site(weighted)], axis=2)
    return {k: x.reshape(2 * n, 5, -1).astype("f") for k, x in bank.items()}


def project(base, delta):
    # Six possible combinations of losses on the two sides.
    code = MASK[:, :5].sum(1) * 3 + MASK[:, 5:].sum(1)
    out = base * np.exp(0.5 * (delta @ MASK.T))
    for k in np.unique(code):
        ix = code == k
        mass = base[:, ix].sum(1)
        local = out[:, ix]
        out[:, ix] = local * (mass / local.sum(1).clip(min=1e-70))[:, None]
        np.testing.assert_allclose(out[:, ix].sum(1), mass, atol=1e-12)
    return out


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = grid()
    g, _ = data()
    r = g["r"]
    np.testing.assert_array_equal(r, t["r"])
    target = MASK[t["code"]]
    valid = g["live"].reshape(-1, 5)
    y = target.reshape(-1, 5)
    q = y / y.sum(1, keepdims=True).clip(min=1)
    ok = (y.sum(1) > 0) & (valid.sum(1) > 1)
    ids = np.flatnonzero(ok)
    x = features(g)
    train = {k: z[ids] for k, z in x.items()}
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        keys = list(x) if split == "strict" else ["base", "full"]
        raw = {k: np.zeros((len(r), 10)) for k in keys}
        for it, (a, b) in enumerate(groups):
            tr = a[ids // 2]
            ii = ids[tr]
            for key in keys:
                beta = refit(train[key][tr], valid[ii], q[ii])
                raw[key][b] = (x[key][np.repeat(b, 2)] @ beta).reshape(-1, 10)
            if it % 25 == 0:
                print(split, it, flush=True)
        base = load("breachgrid", split, r[use])["pressure"]
        flow = load("breachflow", split, r[use])
        bank = {"base": base}
        for key in keys[1:]:
            bank[key] = project(base, raw[key][use] - raw["base"][use])
        wt = np.ones(use.sum()) / use.sum()
        frame = d.iloc[r[use]]
        for task in ["slots", "sets", "access"]:
            err = {}
            for name, p in bank.items():
                if task == "slots":
                    e = p @ MASK - target[use]
                elif task == "sets":
                    e = p - np.eye(56)[t["code"][use]]
                else:
                    e = (p[:, :, None] * flow["table"]).sum(1) - np.eye(4)[t["state"][use]]
                err[name] = (e**2).sum(1)
            for ref in keys:
                if ref == "full":
                    continue
                gain = err[ref] - err["full"]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        ref=ref,
                        n=use.sum(),
                        base=wt @ err[ref],
                        brier=wt @ err["full"],
                        gain=wt @ gain,
                        **compare(frame, gain, wt),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "breachrisk.csv", index=False)
    print(df.iloc[:9, :7].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
