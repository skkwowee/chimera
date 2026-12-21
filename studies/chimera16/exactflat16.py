"""Can a direct model get the same lead-change signal from all four roles?

Score the +32 tick landmark with all nine still alive. Compare the complete
flattened feature set with the two-transition model. Separate its error
into the component invariant to exchanging loss and gain, and the component
predicting direction. Fixed predictions, series bootstrap, development only.
"""

import numpy as np
import pandas as pd
from exactrole16 import design, read
from exactvalue16 import inputs
from fuserisk16 import sets
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from popwin16 import fit
from sklearn.preprocessing import StandardScaler


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    forms, _ = design(t)
    base = inputs(d, t, forms)["base"]
    k = t["k"]
    dead = t["dying"] <= 320
    net = (dead * np.where(k[:, None] // 5 == np.arange(10) // 5, -1, 1)).sum(1)
    y = np.sign(net) + 1
    x = np.c_[base, forms["full"].reshape(len(r), -1)]
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        m = use & (t["age"] == 32)
        diff = setup(d, r[m])
        with np.load(OUT / f"exactchain-{split}-local.npz") as z:
            np.testing.assert_array_equal([r[use], t["age"][use], net[use]], [z["r"], z["age"], z["net"]])
            pred = {
                key: z[key][m[use]]
                for key in ("base", "direct", "direct_5_full", "base_5_opening", "base_5_peer_aim", "base_5_full")
            }
        fits = {c: np.zeros((len(r), 3)) for c in (0.0003, 0.003, 0.03)}
        for a, b in sets(d, n, r, split):
            s = StandardScaler().fit(x[a])
            train, test = s.transform(x[a]), s.transform(x[b])
            for c, f in fits.items():
                f[b] = fit(train, y[a], c).predict_proba(test)
        pred.update({str(c): f[m] for c, f in fits.items()})
        loss = {}
        for key, p in pred.items():
            np.testing.assert_allclose(p.sum(1), 1)
            err = p - np.eye(3)[y[m]]
            shared = (((err + err[:, ::-1]) / 2) ** 2).sum(1)
            directional = (err[:, 2] - err[:, 0]) ** 2 / 2
            total = (err**2).sum(1)
            np.testing.assert_allclose(shared + directional, total)
            loss[key] = dict(total=total, direction=directional, shared=shared)
        for key, values in loss.items():
            for task, l in values.items():
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        task=task,
                        n=m.sum(),
                        score=l.mean(),
                        **diff(l - loss["base_5_full"][task]),
                    )
                )
        p = pred["base_5_full"]
        select = np.where(p[:, 0] > p[:, 2], 0, 2)
        for cutoff in (0.35, 0.5, 0.65):
            q = p[np.arange(len(p)), select]
            call = q >= cutoff
            right = select == y[m]
            won = d.win.to_numpy(int)[r[m]] == (k[m] < 5)
            rows.append(
                dict(
                    split=split,
                    model="base_5_full",
                    task="call",
                    n=m.sum(),
                    cut=cutoff,
                    calls=call.sum(),
                    correct=right[call].sum(),
                    false=(~right[call]).sum(),
                    unchanged=(y[m][call] == 1).sum(),
                    mean_score=q[call].mean(),
                    grow=(call & (select == 2)).sum(),
                    win_grow=won[call & (select == 2)].sum(),
                    win_shrink=won[call & (select == 0)].sum(),
                )
            )
            if split == "maps" and cutoff == 0.5:
                for idx in np.flatnonzero(call)[:10]:
                    pos = np.flatnonzero(m)[idx]
                    f = d.iloc[r[pos]]
                    print(
                        f.demo,
                        f["round"],
                        t["tick"][pos],
                        k[pos],
                        t["tags"][pos],
                        select[idx],
                        round(q[idx], 2),
                        net[pos],
                        won[idx],
                    )
    report = pd.DataFrame(rows)
    report.round(8).to_csv(OUT / "exactflat.csv", index=False)
    print(report.query("task=='call'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
