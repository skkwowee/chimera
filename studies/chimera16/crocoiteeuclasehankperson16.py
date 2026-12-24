"""Hold everything else fixed while testing one player's angle update against later role labels."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, filament, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    f = read("fit", filament)
    rows = []

    from crocoiteeuclasehankdistill16 import weave
    from crocoiteeuclaseheddlefield16 import axis, project

    h = read("data", weave)
    p = read("pair", filament)
    a = read("refresh", store)
    i, j = np.where(a["live"])
    opp = a["live"][i] & (np.arange(10) // 5 != j[:, None] // 5)
    past = h["x"][: len(r), 0]
    gap = past[i, :, 2:5] - past[i, j, None, 2:5]
    dist = np.linalg.norm(gap, axis=-1)
    near = np.argmin(np.where(opp, dist, np.inf), axis=1)
    source = np.where(opp, np.arange(10), -1)
    assert (source.max(1) >= 0).all()
    wrong = a["alt"][i, near]

    def cue(slot):
        return h["cues"][i, :16, slot].any(1)

    fire, step = cue(near).T
    other = cue(wrong).any(1)
    clear = h["wall32"][i, j, near] & ~h["smoke32"][i, j, near]
    delta = project(axis(past.astype(float))[i, j], axis(h["x"][: len(r), -1].astype(float))[i, j])
    big = delta >= 15
    triggered = fire | step
    masks = dict(
        all=i >= 0,
        large=big,
        small=~big,
        fire=fire,
        step=step,
        quiet=~triggered,
        clear=clear,
        hidden=~clear,
        hiddenCue=~clear & triggered,
        hiddenQuiet=~clear & ~triggered,
        nearest=triggered & ~other,
        alternate=other & ~triggered,
    )
    actual = np.eye(3)[f["state"][i]]
    valid = f["state"][i] > 0
    target = np.c_[valid & (f["a"][i] == j), valid & (f["v"][i] == j), y[i], y[i]]
    for k, _, _ in forecasts(b, src):
        m = f[k + "nowmass"]
        e = p["i"]
        prob = p[k + "now"] * m[e, 1 + (p["u"] >= 5).astype(int)]

        def total(slot, prob=prob, e=e):
            return np.bincount(e * 10 + slot, weights=prob, minlength=len(r) * 10).reshape(-1, 10)[i, j]

        current = np.c_[total(p["u"]), total(p["v"]), f[k + "nowdirect"][i], (m * f[k + "nowprice"]).sum(1)[i], m[i]]
        preds = {"now": current}
        for name in ["fixed", "wrong", "moved"]:
            preds[name] = a[k + name][i, j]
        err = {tag: np.c_[(q[:, :4] - target) ** 2, ((q[:, 4:] - actual) ** 2).sum(1)] for tag, q in preds.items()}
        for scope, mask in masks.items():
            if not mask.any():
                continue
            compare(
                rows,
                d,
                r[i],
                mask,
                0,
                scope,
                k[:-1],
                err,
                [("now", "fixed"), ("now", "wrong"), ("now", "moved")],
                ["shooter", "victim", "round", "integrated", "state"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehankperson.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
