"""Can predicted casualties in the next 5 or 10 seconds explain a retake?
Learn value from the training round's realized casualty counts.
Score held rounds by averaging over all 36 combinations of counts.
The two teams and players are treated as conditionally independent.
Check closely against direct models, including a compact resource model.
"""

import numpy as np
import pandas as pd
from fuserisk16 import counts, inputs, labels, sets
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from recoverrace16 import binary
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def value(x, change, y, branch, a, b):
    sc = StandardScaler().fit(x[a])
    common = sc.transform(x)
    tr = change[np.flatnonzero(a), branch[a]]
    ft = StandardScaler().fit(tr)
    fit = LogisticRegression(C=0.04, max_iter=300).fit(np.c_[common[a], ft.transform(tr)], y[a])
    assert fit.n_iter_[0] < 300
    rows = np.c_[common[b].repeat(36, axis=0), ft.transform(change[b].reshape(-1, change.shape[-1]))]
    return fit.predict_proba(rows)[:, 1].reshape(-1, 36)


def frame():
    r, t, live, _, base = inputs()
    first = labels(r, t)
    with np.load(OUT / "fuseclock-local.npz") as z:
        np.testing.assert_array_equal((r, t), (z["r"], z["tick"]))
        wait = z["wait"]
    number = live.reshape(len(r), 2, 5).sum(2)
    left = (number[:, None] - np.indices((6, 6)).reshape(2, 36).T).clip(min=0)
    change = np.concatenate([left, (left == 0), np.diff(left, axis=2)], axis=2)
    state = base["roster"]
    # Compact controls emphasize relative resources and avoid a large
    # number of correlated predictors at modest training sample sizes.
    relative = state[:, 2:9:2] - state[:, 1:9:2]
    base["lean"] = np.c_[relative, state[:, 1:3], state[:, -1]]
    return r, t, live, base, first, wait, change


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, t, live, base, first, wait, change = frame()
    y = dict(start=wait >= 0, win=1 - d.win.to_numpy()[r])
    assert not (y["win"] > (wait >= 0)).any()
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        diff = setup(d, idx)
        groups = list(sets(d, n, r, split))
        saved = {}
        with np.load(OUT / f"fuserisk-{split}-local.npz") as z:
            np.testing.assert_array_equal((idx, t[use]), (z["r"], z["tick"]))
            forecast = {k: z[k] for k in z.files if k not in ("r", "tick")}
        for task, target in y.items():
            truth = target[use]
            plain = {k: np.full(len(r), np.nan) for k in base}
            for a, b in groups:
                for k, f in base.items():
                    plain[k][b] = binary(f, target, a, b)
            direct = {k: v[use] for k, v in plain.items()}
            saved.update({f"{task}_{k}": v for k, v in direct.items()})
            for sec in (5, 10):
                loss = ((first > 0) & (first <= 64 * sec)).reshape(-1, 2, 5).sum(2)
                branch = loss[:, 0] * 6 + loss[:, 1]
                pred = direct.copy()
                for k in ("lean", "direct"):
                    outcome = np.full((len(r), 36), np.nan)
                    for a, b in groups:
                        outcome[b] = value(base[k], change, target, branch, a, b)
                    for model in ("roster", "place", "motion", "other", "full"):
                        mass = counts(forecast[f"{model}_{sec}"])
                        assert (mass[:, 0] > 0).all()
                        pred[k + "_" + model] = (mass * outcome[use]).sum(1)
                        saved[f"{task}_{k}_{model}_{sec}"] = pred[k + "_" + model]
                assert all(np.isfinite(v).all() for v in pred.values())
                score = {k: (v - truth) ** 2 for k, v in pred.items()}
                for k, v in pred.items():
                    row = dict(
                        split=split,
                        task=task,
                        seconds=sec,
                        model=k,
                        n=len(idx),
                        rate=truth.mean(),
                        forecast=v.mean(),
                        brier=score[k].mean(),
                    )
                    for ref in ("lean", "roster", "direct", "lean_motion", "direct_motion", "direct_other"):
                        row.update({ref + "_" + f: w for f, w in diff(score[ref] - score[k]).items()})
                    rows.append(row)
        np.savez_compressed(OUT / f"fusevalue-{split}-local.npz", r=idx, tick=t[use], **saved)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusevalue.csv", index=False)
    print(
        out.query("task=='win' and model in ('lean_full','direct_full')")[
            [
                "split",
                "seconds",
                "model",
                "rate",
                "forecast",
                "brier",
                "lean_gain",
                "lean_low",
                "lean_high",
                "direct_gain",
                "direct_low",
                "direct_high",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
