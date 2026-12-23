"""Compare direct round odds against first-kill paths. Add known
resources of the specific victim and players left standing at decision time.
Train on actual paths and sum over predicted paths only outside the fold."""

import numpy as np
import pandas as pd
from crocoitecontestjoint16 import margin
from crocoitecontestlocal16 import FILE as LOCAL
from crocoitecontestvalue16 import OUT, context, development, g, integrate, m, read, sample, score
from crocoitetriobase16 import K, R, V
from crocoitetrioscore16 import EDGE, FILE, lift, rotate


def price(x, y, cv, pose, original, truth):
    n = len(x)
    k = np.r_[K, np.repeat(K, 4)]
    v = np.r_[V, np.repeat(V, 4)]
    r = np.r_[np.zeros(50, int), R.ravel()]
    traded = (np.arange(len(k)) >= 50).astype(float)
    sign = np.where(k < 5, 1.0, -1.0)

    def resource(w):
        return np.stack([pose[:, w, 5] / 100, pose[:, w, 7] / 4500, pose[:, w, 14] > 0, original[:, w]], 2)

    cost = resource(v) - resource(k) * traded[None, :, None]
    actors = resource(k) * (1 - traded)[None, :, None] - resource(r) * traded[None, :, None]
    state = np.concatenate([cost, actors], axis=2) * sign[None, :, None]
    state = np.concatenate(
        [np.broadcast_to(np.column_stack([sign, sign * traded, traded]), (n, len(k), 3)), state], axis=2
    )
    state = np.concatenate([state, np.zeros((n, 1, state.shape[2]))], axis=1)
    observed = state[np.arange(n), truth]
    result = np.zeros((n, len(k) + 1))
    for train, test in zip(*cv, strict=True):
        xx, st = m.transform(x, train)
        beta = m.logistic(np.c_[xx, 3 * observed[train]], y[train], penalty=120)
        result[test] = m.expit((st(x[test]) @ beta[: xx.shape[1]])[:, None] + state[test] @ (3 * beta[xx.shape[1] :]))
    return result


def main():
    a = read()
    z = sample()
    d = development()[0]
    s, h, u, i = [a[k] for k in ("s", "h", "u", "i")]
    _, x, y, plan = context(z, d, s, h, u)
    pose = z["x"][s, np.searchsorted(z["off"], h)]
    original = (np.arange(10) == u[:, None]) | (np.arange(10) == i[:, None])
    rows = []
    with np.load(EDGE) as f, np.load(FILE) as b, np.load(LOCAL) as l:
        pair, slot, trade, live = [f[k] for k in ("pair", "slot", "trade", "live")]
        truth = np.where(pair == 50, 250, np.where(trade, 50 + pair * 4 + slot, pair))
        side = np.where(pair == 50, 0, 1 + (pair >= 25).astype(int))
        path = side + trade * 2
        perm = rotate(live)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            direct, branch = integrate(x, y, cv, path, 5)
            _, first = integrate(x, y, cv, side, 3)
            _, board = integrate(x, y, cv, a["margin"], 11)
            fine = price(x, y, cv, pose, original, truth)
            dynamic = (margin(l[split + "_dynamic"]) * board).sum(1)
            pred = dict(direct=direct, dynamic=dynamic)
            for mode in ("full", "basic", "still", "mute", "rotate"):
                arm = "full" if mode == "rotate" else mode
                start = f[split + "_" + arm].astype(float)
                triple = lift(f, b, split, arm)
                if mode == "rotate":
                    triple = np.take_along_axis(triple, perm, axis=2)
                mass = triple.sum(2)
                unanswered = start[:, :50] - mass
                p = np.c_[unanswered, triple.reshape(len(s), -1), start[:, 50]]
                np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-5)
                pred[mode] = (p * fine).sum(1)
                if mode == "full":
                    cells = np.c_[
                        start[:, 50],
                        unanswered[:, :25].sum(1),
                        unanswered[:, 25:].sum(1),
                        mass[:, :25].sum(1),
                        mass[:, 25:].sum(1),
                    ]
                    pred["sequence"] = (cells * branch).sum(1)
                    pred["first"] = (np.c_[start[:, 50], start[:, :25].sum(1), start[:, 25:50].sum(1)] * first).sum(1)
            pred["blend"] = (pred["full"] + dynamic) / 2
            pred["simple"] = (direct + dynamic) / 2
            loss = {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}
            for ref in ("direct", "full", "simple"):
                score(rows, d, plan, split, ref, loss, ["win"], ref)
            print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoitetriovalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
