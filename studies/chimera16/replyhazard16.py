"""Will another gun kill follow the first by five seconds from the pause?

At training, the first shooter, victim and delay are observed. At
prediction, average over the four forecast intervals for each of fifty
possible first directed links. Compare the same links without time, the
reversed interval weights, another shooter's helpers and reversed paths.
Use the previous no-second-kill mask when no opposing player would remain.
The diagnostic gives the true first interval and is never propagated.
"""

import numpy as np
import pandas as pd
from cascadegrid16 import BACK, load
from commitstrict16 import compare
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from triggergrid16 import bins
from volleyfirst16 import folds
from volleygrid16 import SECOND, read, sequences


def features(r):
    z = load()
    np.testing.assert_array_equal(z["r"], r)
    with np.load(OUT / "coststate-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        v = f["valid"]
        core = np.concatenate(
            [z["base"], f["pair"], z["pool"], z["pool"][:, BACK], z["duel"], z["duel"][:, BACK]], axis=2
        )
    possible = v & z["possible"][:, BACK]
    np.testing.assert_array_equal(possible, v & v[:, SECOND].any(2))
    del z
    pair = np.where(I < 5, 5 * I + J % 5, 5 * J + I % 5)
    with np.load(OUT / "triggerteam-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        site = f["x"][:, pair, 11:]
    with np.load(OUT / "replypath-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        additions = {k: f[k] for k in ["x", "back", "wrong"]}
    return core, site, additions, possible


def delay(q):
    return 2 * np.eye(4)[q]


def fit(x, y, w):
    m = LogisticRegression(C=0.12, solver="newton-cholesky", max_iter=60, tol=2e-6).fit(x, y, sample_weight=w)
    assert m.n_iter_.max() < 60
    return m.coef_[0], m.intercept_[0]


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    g = bins(t)
    idx, w, k, l = sequences(t)
    hit = k >= 0
    idx, w, k, l = idx[hit], w[hit], k[hit], l[hit]
    y = l >= 0
    core, site, added, possible = features(r)
    ok = possible[idx, k]
    assert not y[~ok].any()
    terms = dict(old=core, site=site, **added)
    sampled = {k0: v[idx, k].astype(float) for k0, v in terms.items()}
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        with np.load(OUT / f"triggerjoint-{split}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r[use])
            prior = f["pooled"][:, :50]
            timed = f["timed"][:, :50]
            mix = f["time"] / timed[:, None].clip(min=1e-50)
        np.testing.assert_allclose(mix.sum(1)[possible[use]], 1)
        forms = dict(flat=["old", "site", "x"], full=["old", "site", "x"], delay=["old"])
        if split == "strict":
            forms.update(back=["old", "site", "back"], wrong=["old", "site", "wrong"], static=["old", "site"])
        bank = {k: np.zeros_like(prior) for k in [*forms, "reverse"]}
        diagnostic = np.zeros(len(idx))
        bytime = np.zeros_like(mix)
        for step, (a, b) in enumerate(groups):
            train = a[idx] & ok
            test = b[use]
            bx = np.flatnonzero(b)
            obs = np.flatnonzero(b[idx])
            held = {k0: u[b].astype(float) for k0, u in terms.items()}
            for name, keys in forms.items():
                x = np.column_stack([sampled[f][train] for f in keys])
                dim = x.shape[1]
                if name != "flat":
                    x = np.c_[x, delay(g[idx[train]])]
                beta, base = fit(x, y[train], w[train])
                out = base
                j = 0
                for key in keys:
                    width = held[key].shape[2]
                    out = out + held[key] @ beta[j : j + width]
                    j += width
                assert j == dim
                if name == "flat":
                    bank[name][test] = expit(out) * possible[b]
                    continue
                p = expit(out[:, None, :] + 2 * beta[j:][None, :, None]) * possible[b, None, :]
                bank[name][test] = (mix[test] * p).sum(1)
                if name == "full":
                    bytime[test] = p
                    bank["reverse"][test] = (mix[test, ::-1] * p).sum(1)
                    diagnostic[obs] = p[np.searchsorted(bx, idx[obs]), g[idx[obs]], k[obs]]
            if step % 20 == 0:
                print(split, step, flush=True)
        with np.load(OUT / f"volleyfollow-{split}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r[use])
            bank["old"] = f["full"]
        np.savez(OUT / f"replyhazard-{split}-local.npz", r=r[use], bytime=bytime, **bank)
        for task in ["conditional", "two", "timed_two"]:
            if task == "conditional":
                held = use[idx]
                ii = idx[held]
                jj = np.searchsorted(np.flatnonzero(use), ii)
                prob = {key: p[jj, k[held]] for key, p in bank.items()}
                prob["diagnostic"] = diagnostic[held]
                truth = y[held]
                wt = w[held] / w[held].sum()
            else:
                ii = np.flatnonzero(use)
                first = prior if task == "two" else timed
                prob = {key: (p * first).sum(1) for key, p in bank.items()}
                truth = t["l"][use] >= 0
                wt = np.ones(len(ii)) / len(ii)
            frame = d.iloc[r[ii]]
            pairs = [("full", key) for key in prob if key not in ("full", "diagnostic")] + [
                ("delay", "old"),
                ("flat", "old"),
            ]
            if task == "conditional":
                pairs.append(("diagnostic", "full"))
            for model, ref in pairs:
                base, err = [(prob[key] - truth) ** 2 for key in (ref, model)]
                gain = base - err
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=model,
                        ref=ref,
                        n=len(frame),
                        observed=wt @ truth,
                        predicted=wt @ prob[model],
                        base=wt @ base,
                        brier=wt @ err,
                        gain=wt @ gain,
                        **compare(frame, gain, wt),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "replyhazard.csv", index=False)
    print(df.query("task=='two' and split=='strict'").iloc[:, :10].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
