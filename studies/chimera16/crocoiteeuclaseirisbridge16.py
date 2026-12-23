"""Price the five-second retrieval branch using only training outcomes."""

import numpy as np
import pandas as pd
from crocoiteeuclasegalenet16 import target
from crocoiteeuclaseirischase16 import FILE as ONE
from crocoiteeuclaseirischase16 import inputs
from crocoiteeuclaseirisclock16 import FILE, OUT, SPLITS, data
from crocoiteeuclasejadeeval16 import losses, m, score
from crocoitefeedscore16 import units


def main():
    b, z, d, active, path = data()
    rows = []
    mask, live, y, models = inputs(z, path, 0)
    s = path["s"][mask]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    plan = units(dict(r=ids), r, dict(all=r >= 0))
    age = path["age"][mask]
    route = path["route"][mask, 4]
    access = np.exp(-route / 750)
    near = access * path["live"][mask, 4]
    t, c = near[:, :5], near[:, 5:]
    pressure = np.c_[t.max(1), c.max(1), t.sum(1), c.sum(1), np.exp(-age / 320)]
    mat = 4 * pressure
    with np.load(FILE) as f, np.load(ONE) as one, np.load(OUT / "crocoiteeuclasegalecompare-local.npz") as ref:
        np.testing.assert_array_equal(f["ix"], np.flatnonzero(mask))
        np.testing.assert_array_equal(f["ix"], one["0_ix"])
        event = f["y"]
        yes = event.any((1, 2))
        actor = y[mask]
        at = np.arange(4)[None, None, :]
        h = np.ones(event.shape)
        options = dict(
            retrieve=h[:, :, :, None],
            time=np.stack([h, h * (at < 2)], 3),
            role=np.stack([h, h * (at < 2), h * t[:, :, None], h * (z["x"][s, 4, :5, 5] / 100)[:, :, None]], 3),
        )
        for split in SPLITS:
            k = split + "_"
            rates = {tag: f[k + tag] for tag in ("move", "face", "wrong", "free", "constant", "route", "contact")}
            vals = {}
            for name, p in rates.items():
                reach = p.sum(2)
                anytime = reach.sum(1)
                pi = np.where(yes, (p * event).sum((1, 2)), 1 - anytime)
                vals[name] = np.c_[
                    ((reach - actor) ** 2).sum(1),
                    (anytime - yes) ** 2,
                    ((p.sum(1).cumsum(1)[:, :3] - event.sum(1).cumsum(1)[:, :3]) ** 2).mean(1),
                    -np.log(pi.clip(1e-12)),
                ]
            score(rows, d, plan, split, "law", vals, ["actor", "any", "early", "log"], "move")
            for endpoint, truth in (("win", b["win"]), ("plant", target(b, z).astype(float))):
                obs = truth[active][mask]
                base = b["state"][active][mask]
                preds = {name: np.zeros(len(s)) for name in ("state", "pressure", "direct")}
                cond = {j: np.empty((len(s), 21)) for j in options}
                direct = models["move"][mask] * live[mask, :, None]
                aux = 4 * np.c_[direct[:, :, 14:].sum(1), direct[:, :, 14:].max(1)]
                for tr, te in zip(b[k + "tr"][:, active][:, mask], b[k + "te"][:, active][:, mask], strict=True):
                    xx, st = m.transform(base, tr)
                    xt = st(base[te])
                    for name, x in dict(state=mat[:, :0], pressure=mat, direct=np.c_[mat, aux]).items():
                        beta = m.logistic(np.c_[xx, x[tr]], obs[tr], penalty=120)
                        preds[name][te] = m.expit(np.c_[xt, x[te]] @ beta)
                    for name, x in options.items():
                        lab = np.einsum("ijk,ijkl->il", event[tr], x[tr])
                        w = np.c_[xx, mat[tr]]
                        beta = m.logistic(np.c_[w, 4 * lab], obs[tr], penalty=120)
                        intercept = np.c_[xt, mat[te]] @ beta[: w.shape[1]]
                        val = (4 * x[te] @ beta[w.shape[1] :]).reshape(len(intercept), 20)
                        cond[name][te] = m.expit(np.c_[intercept, intercept[:, None] + val])
                for name, v in cond.items():
                    for mode, p in rates.items():
                        pmf = np.c_[1 - p.sum((1, 2)), p.reshape(len(s), 20)]
                        preds[name + "_" + mode] = (v * pmf).sum(1)
                q = one["0_" + k + "move"].sum(1)
                preds["single"] = cond["retrieve"][:, 0] * (1 - q) + cond["retrieve"][:, 1] * q
                preds["gale"] = ref[k + ("spread_scaled" if endpoint == "win" else "strong_plant")][active][mask]
                costs = {name: losses(obs, p) for name, p in preds.items()}
                for refname in ("pressure", "retrieve_move"):
                    score(rows, d, plan, split, "bridge", costs, [endpoint, endpoint + "_log"], refname)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseirisbridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
