"""Do recorded enemy shots locate the next turn of a quiet teammate?
Use only rows with no clear enemy ray at -1,+8,+16. Compare source
rotation, stale events and omitted direction at equal cue weight.
Conditional direction is retrospective among observed 12-degree turns.
"""

import numpy as np
import pandas as pd
from crocoiteonsetnet16 import rays
from crocoiterelaysound16 import at, development, events, g, m, prepare, refresh, rotate, sample, wrap


def data(z):
    r, u, arms, _, masks = prepare(z)
    a, b, c = [at(z, h) for h in (-1, 8, 16)]
    slot = np.arange(10)
    opp = slot // 5 != u[:, None] // 5
    seen = rays(z)[r, 2, u, :, 0] | refresh(z)[r, 0, u, :, 0]
    keep = masks["dark"][r, u] & ~(seen & opp).any(1)
    r, u, opp = r[keep], u[keep], opp[keep]
    count = events(z)
    live = c[:, :, 5] > 0
    right = wrap(c[r, u, 3] - b[r, u, 3])
    old = wrap(b[r, u, 3] - a[r, u, 3])
    diff = c[r, :, :3] - c[r, u, None, :3]
    yaw = np.deg2rad(c[r, u, 3])
    theta = np.arctan2(diff[:, :, 1], diff[:, :, 0]) - yaw[:, None]
    reach = np.exp(-np.linalg.norm(diff, axis=2) / 850) * opp * live[r]
    lateral = np.sin(theta)
    move = c[r, u, :2] - a[r, u, :2]
    side = move[:, 1] * np.cos(yaw) - move[:, 0] * np.sin(yaw)
    loc = np.arange(len(r))
    peer = rotate(live)[r]
    prior = np.c_[
        arms["mute"][keep],
        np.tanh(old / 5),
        np.tanh(right / 5),
        side,
        (reach * lateral).sum(1),
        lateral[loc, z["i"][r]],
        lateral[loc, z["j"][r]],
        reach[loc, z["i"][r]],
    ]

    def signals(name, mode):
        v = count(name, -16, 0) if mode == "older" else count(name, 0, 16)
        v = v[r].clip(0, 3)
        if mode == "wrong":
            v = np.take_along_axis(v, peer, 1)
        if mode == "others":
            v[loc, z["i"][r]] = 0
        w = reach * v
        magnitude = np.c_[w.max(1), w.sum(1), (w * np.cos(theta)).sum(1)]
        if mode == "scalar":
            return magnitude
        return np.c_[magnitude, (w * lateral).sum(1), ((w > 0) * reach * lateral).sum(1)]

    def both(k):
        return np.c_[signals("shot", k), signals("step", k)]

    features = {k: np.c_[prior, both(k)] for k in ("full", "scalar", "wrong", "older", "others")}
    features.update(quiet=prior, shot=np.c_[prior, signals("shot", "full")], step=np.c_[prior, signals("step", "full")])
    turn = np.zeros(len(r))
    for h in (24, 32, 40, 48):
        v = at(z, h)[r, u]
        dy = wrap(v[:, 3] - c[r, u, 3])
        hit = (turn == 0) & (v[:, 5] > 0) & (abs(dy) >= 12)
        turn[hit] = np.sign(dy[hit])
    return features, turn, r


def main():
    d, z = development()[0], sample()
    features, turn, r = data(z)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for scope, sel in (("all", np.ones(len(r), bool)), ("turn", turn != 0)):
            rr, ix = np.unique(z["r"][r[sel]], return_inverse=True)
            y = np.c_[turn > 0, turn < 0, turn == 0].astype(float)
            if scope == "turn":
                y = y[:, :1]
            err = {}
            for k, x in features.items():
                if split != "strict" and k in ("older", "others", "step"):
                    continue
                pred = np.zeros_like(y)
                for tr, te in zip(*cv, strict=True):
                    train, test = tr[r] & sel, te[r] & sel
                    a, st = m.transform(x, train)
                    coef = np.column_stack([m.logistic(a, v[train], penalty=90) for v in y.T])
                    pred[test] = m.expit(st(x[test]) @ coef)
                if scope == "all":
                    pred[sel] /= pred[sel].sum(1, keepdims=True)
                loss = ((pred[sel] - y[sel]) ** 2).sum(1)
                err[k] = (np.bincount(ix, weights=loss) / np.bincount(ix))[:, None]
            for k, v in err.items():
                if k != "full":
                    g.summarize(
                        rows,
                        d.iloc[rr].reset_index(drop=True),
                        "yaw",
                        split,
                        scope,
                        k + "_vs_full",
                        ["brier"],
                        v,
                        err["full"],
                    )
                    rows[-1].update(actors=int(sel.sum()))
            print(split, scope, sel.sum(), {k: round(float(a.mean()), 6) for k, a in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterelayorient.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
