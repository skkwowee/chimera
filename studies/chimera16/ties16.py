"""Test the path to a reduced tie using only the last eight observed seconds."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, history, load_forecasts
from reliability16 import score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index

# isort: split
from firstweight15 import interval
from swing15 import weights


def inputs(d, h, r):
    a, _, z = history(d, h, r)
    counts = (h[:, :, :, 5] > 0).reshape(len(d), 17, 2, 5).sum(3)
    balance = counts[:, :, 0] - counts[:, :, 1]
    tie = (balance[:, -1] == 0) & (counts[:, -1, 0] < 5) & (h[:, -1, 0, 13] == 0)
    rev = balance[:, ::-1]
    lag = np.argmax(rev != 0, axis=1)
    prior = rev[np.arange(len(d)), lag]
    assert (prior[tie & (lag == 0)] == 0).all()
    active = z[:, :, -1:].reshape(-1, 2, 5, 1)

    def mean(x):
        return (x.reshape(len(d), 2, 5, -1) * active).sum(2) / active.sum(2).clip(min=1)

    def diff(v):
        return v[:, 0] - v[:, 1]

    cur = mean(z[:, :, :8])
    state = np.column_stack([d.seconds, counts[:, -1, 0], diff(cur), cur.mean(1)])
    paths = np.column_stack(
        [
            state,
            prior,
            np.sign(prior),
            lag,
            prior * lag,
            balance.mean(1),
            counts[:, 0, 0] - counts[:, -1, 0],
            counts[:, 0, 1] - counts[:, -1, 1],
        ]
    )
    act = a[:, :, [1, 3, 4, 5, 6, 7, 10, 14, 16]]
    team = np.column_stack([paths, diff(mean(act)), mean(act).mean(1)])

    def role(action):
        residual = z[:, :, :8].reshape(len(d), 2, 5, 8) - cur[:, :, None]
        x = action.reshape(len(d), 2, 5, -1)
        cross = np.einsum("nsij,nsik->nsjk", x * active, residual[:, :, :, [0, 2, 4, 6]])
        return np.column_stack([team, diff(cross).reshape(len(d), -1)])

    swapped = act[np.arange(len(d))[:, None], peer_index(z[:, :, -1] > 0)]
    np.testing.assert_allclose(mean(act), mean(swapped), atol=2e-6)
    return tie, prior, dict(state=state, path=paths, team=team, person=role(act), peer=role(swapped))


def main():
    d, h, r, endpoint = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    tie, prior, x = inputs(d, h, r)
    y = d.win.to_numpy()
    # Five-second lead direction or terminal winner, crossed with ultimate winner.
    direction = np.select([endpoint == 3, endpoint == 4], [0, 2], default=endpoint)
    joint = 2 * direction + y
    assert np.isin(joint, np.arange(6)).all()
    frame = dev[tie[:n]]
    first = frame.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    assert len(frame) == 1037
    rows = []
    events = []
    for split in ("teams", "maps"):
        p = {"base": np.load(OUT / f"bridge-{split}-local.npz")["base"]}
        p["shrink"] = 0.5 * p["base"] + 0.25
        p["neutral"] = np.full(n, 0.5)
        for mode in [*x, "direct"]:
            p[mode] = np.full(n, np.nan)
        probs = {mode: np.full((n, 3), np.nan) for mode in x}
        for _, _, tr, te in folds(d, split == "maps"):
            train = tr[tie[tr]]
            test = te[tie[te]]
            if not len(test):
                continue
            assert not set(d.series.iloc[train]) & set(d.series.iloc[test])
            w = weights(d.iloc[train]) * len(train)
            for mode, features in x.items():
                sc = StandardScaler().fit(features[train])
                u, v = [sc.transform(features[idx]).clip(-4, 4) for idx in (train, test)]
                clf = LogisticRegression(C=0.001, max_iter=400).fit(u, joint[train], sample_weight=w)
                np.testing.assert_array_equal(clf.classes_, np.arange(6))
                q = clf.predict_proba(v).reshape(-1, 3, 2)
                probs[mode][test] = q.sum(2)
                p[mode][test] = q[:, :, 1].sum(1)
                if mode == "person":
                    p["direct"][test] = (
                        LogisticRegression(C=0.001, max_iter=400)
                        .fit(u, y[train], sample_weight=w)
                        .predict_proba(v)[:, 1]
                    )
        p["blend"] = (p["person"] + p["base"]) / 2
        for sample, f in dict(
            tied=frame,
            tiedfirst=first,
            tiedrecent=frame[prior[frame.index] != 0],
            tiedsteady=frame[prior[frame.index] == 0],
        ).items():
            ix = f.index.to_numpy()
            w = weights(f)
            truth = np.eye(3)[direction[ix]]
            for mode, v in probs.items():
                pred = v[ix]
                np.testing.assert_allclose(pred.sum(1), 1)
                err = ((pred - truth) ** 2).sum(1)
                np.testing.assert_allclose(err, (pred**2).sum(1) + 1 - 2 * pred[np.arange(len(ix)), direction[ix]])
                ref = ((probs["state"][ix] - truth) ** 2).sum(1)
                events.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(ix),
                        mode=mode,
                        state=w @ ref,
                        brier=w @ err,
                        **interval(f, w, ref - err),
                    )
                )
            pairs = (
                [("base", k) for k in p if k != "base"]
                + [(k, "person") for k in ["state", "path", "team", "peer", "direct"]]
                + [("state", "path")]
            )
            for a, b in pairs:
                old = (p[a][ix] - y[ix]) ** 2
                new = (p[b][ix] - y[ix]) ** 2
                stats = score(p[b][ix], y[ix], w)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(ix),
                        control=a,
                        recipe=b,
                        reference=w @ old,
                        brier=w @ new,
                        ece=stats["ece"],
                        auc=stats["auc"],
                        **interval(f, w, old - new),
                    )
                )
        p["gated"] = np.where(tie[:n], p["shrink"], p["base"])
        wt = weights(dev)
        old = (p["base"] - y[:n]) ** 2
        new = (p["gated"] - y[:n]) ** 2
        stats = score(p["gated"], y[:n], wt)
        rows.append(
            dict(
                split=split,
                sample="all",
                windows=n,
                control="base",
                recipe="gated",
                reference=wt @ old,
                brier=wt @ new,
                ece=stats["ece"],
                auc=stats["auc"],
                **interval(dev, wt, old - new),
            )
        )
        np.savez(OUT / f"ties-{split}-local.npz", **p)
    for name, records, ref in [("ties", rows, "reference"), ("tieevents", events, "state")]:
        t = pd.DataFrame(records)
        np.testing.assert_allclose(t[ref] - t.brier, t.gain, atol=1e-9)
        print(name, len(t))
        print(t[t["sample"] == "tiedfirst"].round(5).to_string(index=False))
        t.to_csv(OUT / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
