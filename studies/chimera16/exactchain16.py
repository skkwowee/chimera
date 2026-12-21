"""Does the first follow-up survive the rest of a five-second exchange?

Predict the signed change in the opening side's 5v4 lead at +5 s from
the first death. A held scene sees only estimates for the next-death
role, and the win forecast integrates over a second predicted transition.
Label all later casualties, including environmental and simultaneous deaths.
"""

import numpy as np
import pandas as pd
from exactrole16 import design, read
from exactvalue16 import inputs
from fuserisk16 import sets
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from popwin16 import fit
from scipy.special import expit
from sklearn.preprocessing import StandardScaler


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r, age, k = t["r"], t["age"], t["k"]
    won = (d.win.to_numpy(int)[r] == (k < 5)).astype(int)
    dead = t["dying"] <= 320
    net = (dead * np.where(k[:, None] // 5 == np.arange(10) // 5, -1, 1)).sum(1)
    y = np.sign(net) + 1
    forms, _ = design(t)
    inputs_ = inputs(d, t, forms)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        with np.load(OUT / f"exactrole-{split}-local.npz") as z:
            np.testing.assert_array_equal([r[use], age[use]], [z["r"], z["age"]])
            prob = {key: z[key] for key in ("full", "action", "opening", "peer_aim")}
        role = np.select(
            [t["tags"][:, 0] == k, t["tags"][:, 0] // 5 == k // 5, t["tags"][:, 1] == k], [0, 1, 2], default=3
        )
        role = np.where(t["tags"][:, 2:3] > 0, role[:, None], 4)
        role = np.where(t["tags"][:, 2:3] <= np.array([128, 320]), role, 4)
        with np.load(OUT / f"exactrole-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["truth"].argmax(1), role[use])
        with np.load(OUT / f"exactvalue-{split}-local.npz") as z:
            base = z["base"]
            single = (prob["full"] * z["base_values"]).sum(1)
        pred = {}
        for key, x in inputs_.items():
            simple = np.full((len(r), 3), np.nan)
            branch = np.full((len(r), 2, 5, 3), np.nan)
            value = np.full((len(r), 3), np.nan)
            for a, b in sets(d, n, r, split):
                sc = StandardScaler().fit(x[a])
                train, test = sc.transform(x[a]), sc.transform(x[b])
                c = 0.006 if key == "base" else 0.001
                simple[b] = fit(train, y[a], c).predict_proba(test)
                reg = fit(np.c_[train, 4 * (y[a] - 1)], won[a], c)
                value[b] = expit(
                    (test @ reg.coef_[0, :-1] + reg.intercept_[0])[:, None] + 4 * np.arange(-1, 2) * reg.coef_[0, -1]
                )
                for index in (0, 1):
                    opt = np.c_[np.eye(5) * 4, [5, 5, -5, -5, 0]]
                    model = fit(np.c_[train, opt[role[a, index]]], y[a], c)
                    for u in range(5):
                        branch[b, index, u] = model.predict_proba(np.c_[test, np.tile(opt[u], (b.sum(), 1))])
            pred[key] = simple[use]
            for index, horizon in enumerate((2, 5)):
                for model, p in prob.items():
                    pred[f"{key}_{horizon}_{model}"] = np.einsum("ni,nij->nj", p[:, :, index], branch[use, index])
            if key == "base":
                win = {key_: (v * value[use]).sum(1) for key_, v in pred.items()}
                win.update(economy=base, single2=single[:, 0], single5=single[:, 1])
        np.savez_compressed(
            OUT / f"exactchain-{split}-local.npz",
            r=r[use],
            age=age[use],
            tick=t["tick"][use],
            net=net[use],
            **pred,
            **{"win_" + name: p for name, p in win.items()},
        )
        for scope, mask in (("all", use), ("at_kill", age == 0), ("half", age == 32), ("second", age == 64)):
            m = use & mask
            diff = setup(d, r[m])
            for task, f, label in (("edge", pred, np.eye(3)[y[m]]), ("win", win, won[m, None])):
                loss = {key: ((p[m[use]].reshape(len(label), -1) - label) ** 2).sum(1) for key, p in f.items()}
                for key, l in loss.items():
                    ref = "economy" if task == "win" else key.split("_")[0]
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            model=key,
                            ref=ref,
                            n=m.sum(),
                            behind=(net[m] < 0).sum(),
                            level=(net[m] == 0).sum(),
                            ahead=(net[m] > 0).sum(),
                            loss=l.mean(),
                            **diff(loss[ref] - l),
                        )
                    )
                for model, ref in (
                    [("base_5_full", "single5"), ("base_2_full", "single2")]
                    if task == "win"
                    else [("base_5_full", "base_5_opening"), ("base_2_full", "base_2_opening")]
                ):
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            model=model,
                            ref=ref,
                            n=m.sum(),
                            loss=loss[model].mean(),
                            **diff(loss[ref] - loss[model]),
                        )
                    )
    report = pd.DataFrame(rows)
    report.round(8).to_csv(OUT / "exactchain.csv", index=False)
    print(report.query("scope=='half' and model=='base_5_full'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
