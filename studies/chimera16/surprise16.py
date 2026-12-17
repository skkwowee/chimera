"""Cross-fit expected player behavior from earlier state, then test deviations for round wins."""

import numpy as np
import pandas as pd

# Import history16 first to register the earlier studies.
# isort: split
from history16 import OUT, development, folds, history, load_forecasts, make_blocks, windows

# isort: split
from firstweight15 import interval
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from swing15 import round_weights, weights


def deviations(d, x, a, tr, te):
    result = np.full_like(a, np.nan)

    def fit(train, test):
        assert not set(d.series.iloc[train]) & set(d.series.iloc[test])
        before = x[train].reshape(-1, x.shape[-1])
        scaler = StandardScaler().fit(before)
        reg = Ridge(alpha=500).fit(scaler.transform(before), a[train].reshape(-1, a.shape[-1]))
        result[test] = a[test] - reg.predict(scaler.transform(x[test].reshape(-1, x.shape[-1]))).reshape(a[test].shape)

    k = pd.factorize(d.series.iloc[tr], sort=True)[0] % 3
    for j in range(3):
        fit(tr[k != j], tr[k == j])
    fit(tr, te)
    return result


def aggregate(a, context):
    z = a.reshape(len(a), 2, 5, -1)
    return np.column_stack(
        [
            z.mean(2).reshape(len(a), -1),
            z.std(2).reshape(len(a), -1),
            np.einsum("nspa,nspb->nsab", z, context).reshape(len(a), -1) / 5,
        ]
    )


def main():
    d, h, r, _ = development()
    dev, _, models = load_forecasts()
    n = len(dev)
    prev, g = windows(d, h)
    eligible = g["stable"]
    a, _, z = history(d, h, r)
    blocks = make_blocks(d, h, r)
    base = np.column_stack([blocks["state"][:, :16], blocks["phase"][:, :10], blocks["economy"], blocks["route"]])
    before = z[prev]
    side = np.broadcast_to(np.arange(10) // 5, (len(d), 10))
    clock = np.broadcast_to(d.seconds.to_numpy()[:, None], side.shape)
    x = np.concatenate(
        [
            before,
            np.broadcast_to(base[prev, None, :], (len(d), 10, base.shape[1])),
            side[:, :, None],
            clock[:, :, None],
        ],
        2,
    )
    context = before[:, :, [0, 2, 4, 6]].reshape(-1, 2, 5, 4)
    context -= context.mean(2, keepdims=True)
    y = d.win.to_numpy()
    alive = (h[:, -1, :, 5] > 0).reshape(-1, 2, 5)
    order = np.argsort(~alive, axis=2, kind="stable")
    rank = alive.cumsum(2) % alive.sum(2, keepdims=True).clip(min=1)
    peer = np.where(alive, np.take_along_axis(order, rank, 2), np.arange(5))
    np.testing.assert_array_equal(np.take_along_axis(alive, peer, 2), alive)
    assert (np.sort(peer, axis=2) == np.arange(5)).all()
    rows = []
    for split in ("teams", "maps"):
        pred = {k: np.full(n, np.nan) for k in ("state", "raw", "shift", "surprise")}
        for f, name, tr, te in folds(d, split == "maps"):
            train = tr[eligible[tr]]
            test = te[eligible[te]]
            assert np.isin(prev[train], tr).all() and np.isin(prev[test], te).all()
            residual = deviations(d, x, a, train, test)
            shifted = np.take_along_axis(residual.reshape(len(d), 2, 5, -1), peer[..., None], 2).reshape(a.shape)
            for key, v in [("state", None), ("raw", a), ("shift", shifted), ("surprise", residual)]:
                design = base if v is None else np.column_stack([base, aggregate(v, context)])
                scaler = StandardScaler().fit(design[train])
                model = LogisticRegression(C=0.002, max_iter=500)
                model.fit(scaler.transform(design[train]), y[train], sample_weight=round_weights(d.iloc[train]))
                pred[key][test] = model.predict_proba(scaler.transform(design[test]))[:, 1]
            print(split, f, name, flush=True)
        assert all(np.isfinite(v[eligible[:n]]).all() for v in pred.values())
        np.savez(OUT / f"surprise-{split}-local.npz", **pred)
        if split == "teams":
            pred["incumbent"] = models["candidate"]["win"][:, 1]
        quiet = dev[g["quiet"][:n]]
        first = quiet.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
        for sample, frame in dict(
            stable=dev[eligible[:n]], first=first, quiet=quiet, other=dev[g["other"][:n]]
        ).items():
            ix = dev.index.get_indexer(frame.index)
            w = weights(frame) if sample != "quiet" else np.full(len(ix), 1 / len(ix))
            loss = {k: (v[ix] - y[ix]) ** 2 for k, v in pred.items()}
            for name, old in loss.items():
                if name == "surprise":
                    continue
                new = loss["surprise"]
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(ix),
                        control=name,
                        recipe="surprise",
                        reference=w @ old,
                        brier=w @ new,
                        **interval(frame, w, old - new),
                    )
                )
    table = pd.DataFrame(rows)
    assert len(table) == 28 and np.isfinite(table.select_dtypes("number")).all().all()
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-10)
    table.to_csv(OUT / "surprise.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
