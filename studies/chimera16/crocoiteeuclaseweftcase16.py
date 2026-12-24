"""Illustrative first-attempt sequences and observed defuse commitment by cover."""

import numpy as np
import pandas as pd
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseweft" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("tap", store)
    p = read("probe", store)
    s = read("answer", store)
    q = read("ray", store)
    ix = p["actual"]
    live = o["x"][ix, 32, :, 0] > 0
    j = o["j"][ix]
    off = live[:, 5:] & (np.arange(5, 10) != j[:, None])
    valid = off[:, :, None] & live[:, None, :5]
    visible = q["wall0"][ix, 5:, :5] & ~q["smoke0"][ix, 5:, :5] & valid
    angle = q["angle0"][ix, 5:, :5]
    clear = visible & (q["flash0"][ix, 5:, None] <= 0)
    guard = clear & (angle <= 15)
    other = off.any(1)
    for tag, mask in dict(
        all=ix >= 0,
        solo=~other,
        guard=guard.any((1, 2)),
        line=clear.any((1, 2)) & ~guard.any((1, 2)),
        blocked=other & ~clear.any((1, 2)),
    ).items():
        if not mask.any():
            continue
        rows.append(
            dict(
                scope=tag,
                n=mask.sum(),
                held=p["hold"][mask].sum(),
                won=p["win"][mask].sum(),
                died=p["death"][mask].sum(),
            )
        )
        if tag in ("guard", "blocked"):
            for h in [True, False]:
                for a in np.flatnonzero(mask & (p["hold"] == h))[:2]:
                    u = ix[a]
                    pair = np.where(s["i"] == u)[0]
                    print(
                        tag,
                        o["r"][u],
                        o["tick"][u],
                        j[a],
                        np.argwhere(guard[a]) + [5, 0],
                        p["hold"][a],
                        p["win"][a],
                        s["g"][pair],
                        s["hit"][pair],
                        s["help"][pair],
                    )
    for v in np.flatnonzero(
        o["actual"][s["i"]]
        & (s["error"][:, 32] >= 20)
        & (s["error"][:, 32] <= 135)
        & s["live"][:, 64]
        & s["defender"][:, 64]
        & (s["error"][:, 64] < 10)
    )[:4]:
        u = s["i"][v]
        print(
            "turn",
            s["r"][v],
            o["tick"][u],
            s["j"][v],
            s["g"][v],
            s["error"][v, [16, 32, 40, 48, 64]].round(1),
            s["fire"][v],
            s["hit"][v],
            o["cue"][u, 17:33, s["j"][v], :2].any(0),
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweftcase.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
