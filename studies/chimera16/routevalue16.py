"""Score forecasts of the first opposing elimination and its round implications."""

import numpy as np
import pandas as pd
from allocate16 import design
from firstrike16 import I, J
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from routefall16 import targets
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    post = h[:, -1, 0, 13] > 0
    ix = np.flatnonzero(post[:n])
    y = targets(live[:, I] & live[:, J])
    print(len(ix), y[ix, :50].sum())
    _, _, kit, state, _ = design(h)
    ct = np.maximum(I, J) - 5
    victim = I < 5
    last = (state[:, 4:5] == 1) & (kit[:, ct] > 0)
    event = np.stack(
        np.broadcast_arrays(victim, ~victim, kit[:, ct] * victim, last * victim, kit[:, ct] * ~victim), 2
    ).astype(float)
    measured = (y[:, :50, None] * event).sum(1)
    w = weights(dev)
    wt = weights(dev.iloc[ix])
    t = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        value = np.zeros((n, 50))
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = tr[post[tr]], te[post[te]]
            fit = LogisticRegression(C=0.5, max_iter=300).fit(np.c_[state[a], measured[a]], d.win.to_numpy()[a])
            s = state.shape[1]
            z = (state[b] @ fit.coef_[0, :s] + fit.intercept_[0])[:, None]
            value[b] = expit(z + event[b] @ fit.coef_[0, s:]) - expit(z)
        data = np.load(OUT / f"routefall-{split}-local.npz")
        prior = np.load(OUT / f"fallcredit-{split}-local.npz")
        inc = prior["pred"]
        joint = prior["joint"][ix].reshape(len(ix), 50)
        probs = dict(data)
        probs["prior"] = np.c_[joint, 1 - joint.sum(1)]
        # Preserve both killer and victim marginals, removing pair dependence.
        q = probs["route"][:, :50].reshape(-1, 2, 5, 5)
        independent = q.sum(2, keepdims=True) * q.sum(3, keepdims=True) / q.sum((2, 3), keepdims=True).clip(min=1e-30)
        probs["product"] = np.c_[independent.reshape(len(ix), 50), probs["route"][:, -1]]

        def costs(p, ix=ix):
            err = p - y[ix]
            return dict(
                pair=(err**2).sum(1),
                victim=((err[:, :50] @ np.eye(10)[J]) ** 2).sum(1),
                side=(err[:, :50].reshape(-1, 2, 25).sum(2) ** 2).sum(1),
            )

        for ref, key in [
            ("base", "route"),
            ("straight", "route"),
            ("swapCT", "route"),
            ("swapT", "route"),
            ("product", "route"),
            ("base", "hidden"),
            ("prior", "route"),
        ]:
            a, b = costs(probs[ref]), costs(probs[key])
            for task in a:
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=ref,
                        model=key,
                        reference=wt @ a[task],
                        brier=wt @ b[task],
                        **interval(dev.iloc[ix], wt, a[task] - b[task]),
                    )
                )
            if ref == "product":
                continue
            diff = probs[key][:, :50] - probs[ref][:, :50]
            p = inc.copy()
            p[ix] = np.clip(inc[ix] + (diff * value[ix]).sum(1), 0, 1)
            loss = (inc - t) ** 2 - (p - t) ** 2
            rows.append(
                dict(
                    split=split,
                    task="winner",
                    control=ref,
                    model=key,
                    reference=w @ ((inc - t) ** 2),
                    brier=w @ ((p - t) ** 2),
                    ece=score(p, t, w)["ece"],
                    **interval(dev, w, loss),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "routevalue.csv", index=False)
    print(out[out.task.isin(["pair", "winner"])].to_string(index=False))


if __name__ == "__main__":
    main()
