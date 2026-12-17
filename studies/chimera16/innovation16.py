"""Test anticipation of future value changes beyond the present state estimate."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, history, load_forecasts, make_blocks, windows
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from surprise16 import aggregate
from value16 import future, targets

# isort: split
from firstweight15 import interval
from swing15 import round_weights, weights


def main():
    d, h, r, _ = development()
    dev, _, models = load_forecasts()
    n = len(dev)
    y = d.win.to_numpy()
    prev, g = windows(d, h)
    links = future(prev)
    blocks = make_blocks(d, h, r)
    x = np.column_stack([blocks["state"][:, :16], blocks["phase"][:, :10], blocks["economy"], blocks["route"]])
    a, _, z = history(d, h, r)
    context = z[:, :, [0, 2, 4, 6]].reshape(-1, 2, 5, 4).copy()
    context -= context.mean(2, keepdims=True)
    group = a.reshape(-1, 2, 5, a.shape[2])
    own = aggregate(a, context)
    common = group.mean(2).reshape(len(d), -1)
    spread = group.std(2).reshape(len(d), -1)
    live = h[:, -1, :, 5].reshape(-1, 2, 5) > 0
    rank = live.cumsum(2) % live.sum(2, keepdims=True).clip(min=1)
    order = np.argsort(~live, axis=2, kind="stable")
    rotated = np.where(live, np.take_along_axis(order, rank, 2), np.arange(5))
    assert (np.sort(rotated, axis=2) == np.arange(5)).all()
    peer = aggregate(np.take_along_axis(group, rotated[..., None], axis=2).reshape(a.shape), context)
    designs = dict(totals=np.c_[common, spread], own=own, peer=peer, scene=x)
    rows = []
    quiet = dev[g["quiet"][:n]]
    first = quiet.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    for split in ("teams", "maps"):
        pred = {k: np.full(n, np.nan) for k in ("base", "hard", *designs)}
        for f, name, tr, te in folds(d, split == "maps"):
            values = targets(d, x, links, tr, te)
            # The zero horizon holds 30% hard labels and 70% cross-fitted state scores.
            now = (values[0][tr] - 0.3 * y[tr]) / 0.7
            assert now.min() > -1e-6 and now.max() < 1.000001
            delta = values[10][tr] - now
            w = round_weights(d.iloc[tr])
            scaler = StandardScaler().fit(x[tr])
            base = LogisticRegression(C=0.02, max_iter=500).fit(scaler.transform(x[tr]), y[tr], sample_weight=w)
            ref = base.predict_proba(scaler.transform(x[te]))[:, 1]
            pred["base"][te] = ref
            for key, zeta in designs.items():
                scale = StandardScaler().fit(zeta[tr])
                train = scale.transform(zeta[tr]).clip(-5, 5)
                test = scale.transform(zeta[te]).clip(-5, 5)
                for target, recipe in [(delta, key)] + ([(y[tr] - now, "hard")] if key == "own" else []):
                    correct = Ridge(alpha=50000).fit(train, target, sample_weight=w)
                    pred[recipe][te] = (ref + correct.predict(test)).clip(0.001, 0.999)
            print(split, f, name, flush=True)
        assert all(np.isfinite(v).all() for v in pred.values())
        np.savez(OUT / f"innovation-{split}-local.npz", **pred)
        if split == "teams":
            pred["incumbent"] = models["candidate"]["win"][:, 1].astype(float)
        for sample, frame in dict(all=dev, first=first, quiet=quiet, stable=dev[g["stable"][:n]]).items():
            ix = dev.index.get_indexer(frame.index)
            w = weights(frame) if sample != "quiet" else np.full(len(ix), 1 / len(ix))
            loss = {k: (v[ix] - y[ix]) ** 2 for k, v in pred.items()}
            for k, old in loss.items():
                if k == "own":
                    continue
                new = loss["own"]
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(ix),
                        control=k,
                        recipe="own",
                        reference=w @ old,
                        brier=w @ new,
                        **interval(frame, w, old - new),
                    )
                )
    table = pd.DataFrame(rows)
    assert len(table) == 44 and np.isfinite(table.select_dtypes("number")).all().all()
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-10)
    table.to_csv(OUT / "innovation.csv", index=False)
    print(table[table["sample"] == "all"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
