"""Tanzanite. What would the next flash exchange tell us about the round?

Fit on observed action branches on training episodes. Replace them with
their predicted expectations at inference. An additive probability
model before clipping keeps this substitution exact without assuming
independence between shooters or teams. Compare matched direct, team
event sums, player-specific gear terms, and the same role with players
rotated. Observed rows are retrospective diagnostics. No future branch
is needed to predict. Series intervals use fixed development forecasts.
"""

import numpy as np
import pandas as pd
from tanzanitescore16 import OUT, SPLIT, data, masks, read, stats


def design(z):
    now = z["pos"][:, :, :, 3]
    ready = (now[..., 8] > 0) & (now[..., 9] == 0)
    u = np.stack(
        [
            now[..., 5] / 100,
            now[..., 6] / 100,
            now[..., 7] / 5000,
            ready,
            now[..., 10],
            now[..., 14] > 0,
            now[..., 14] / 3,
        ],
        -1,
    )
    t = z["order"][:, 0, 0] < 5
    delta = u[:, 0].mean(1) - u[:, 1].mean(1)
    side = 2 * t.astype(int) - 1
    maps = pd.get_dummies(z["frame"]["map"]).to_numpy(float)
    basic = np.column_stack([side, maps * side[:, None], z["seconds"] / 90, delta, u.mean((1, 2))])
    basic = np.c_[basic, delta[:, :3] * np.sqrt(z["seconds"][:, None] / 90)]
    a = z["linear"][:, :, [10, 12, 18, 19, 20, 21, 22, 23, 26, 33, 34, 35, 39, 40, 41, 42]]
    return basic, np.c_[basic, a.max(1), a.mean(1)], u


def action(p, u):
    g = p[..., 0, :] if p.ndim == 5 else p
    diff = g[:, 0] - g[:, 1]
    simple = diff.sum(1)
    w = u[..., 2] - u[..., 2].mean(2, keepdims=True)
    role = (g[:, :, :, [1, 3, 5]] * w[..., None]).sum(2)
    return dict(simple=4 * simple, role=np.c_[4 * simple, 6 * (role[:, 0] - role[:, 1])])


def forecasts(z, s):
    base, rich, u = design(z)
    truth = action(z["label"].astype(float), u)
    p = read(z, s)
    a = p[..., 0]
    events = {
        "tree": action(a, u),
        "direct_head": action(p[..., 1], u),
        "rotated": action(np.roll(a, 1, axis=2), u),
        "observed": truth,
    }
    y = z["win"].astype(float)
    out = {}
    for tr, te in zip(*z[s], strict=True):
        for k, x in [("material", base), ("direct", rich), ("simple", rich), ("role", rich)]:
            raw = (x - x[tr].mean(0)) / x[tr].std(0).clip(0.08)
            raw = np.column_stack([np.ones(len(x)), raw.clip(-4, 4)])
            design_train = np.c_[raw, truth[k]] if k in truth else raw
            a0 = design_train[tr]
            penalty = np.eye(a0.shape[1]) * 225
            penalty[0, 0] = 0
            w = np.linalg.solve(a0.T @ a0 + penalty, a0.T @ (y[tr] - 0.5))
            fixed = 0.5 + raw[te] @ w[: raw.shape[1]]
            if k in truth:
                for name, q in events.items():
                    key = k + "_" + name
                    out.setdefault(key, np.zeros(len(y)))[te] = (fixed + q[k][te] @ w[raw.shape[1] :]).clip(0, 1)
            else:
                out.setdefault(k, np.zeros(len(y)))[te] = fixed.clip(0, 1)
    return out


def main():
    z = data()
    rows = []
    for s in SPLIT:
        p = forecasts(z, s)
        for scope, i in masks(z).items():
            for k in ("simple_tree", "role_tree", "role_observed", "direct"):
                refs = ["direct", "material"]
                if k == "role_tree":
                    refs += ["simple_tree", "role_rotated", "role_direct_head"]
                for ref in refs:
                    if k == ref:
                        continue
                    u, w = [(p[name][i] - z["win"][i]) ** 2 for name in [k, ref]]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            model=k,
                            ref=ref,
                            n=len(u),
                            score=u.mean(),
                            base=w.mean(),
                            gain=(w - u).mean(),
                            **stats(z["frame"][i], w - u),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tanzanitewin.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and model=='simple_tree' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
