"""Distinguish direct recovery, teammate intervention and delayed trades after first damage."""

import numpy as np
import pandas as pd
from convert16 import product
from firstrike16 import I, J, design, labels
from history16 import OUT, development, folds, load_forecasts
from reliability16 import score
from sklearn.linear_model import LogisticRegression
from social16 import peer_index

# isort: split
from firstweight15 import interval
from swing15 import weights


def events(valid, live):
    links = labels(valid)[:, :-1]
    r, e = np.where(links)
    a, b = I[e], J[e]
    cache = np.load(OUT / "outcomes-local.npz")
    when = cache["when"]
    t = np.where(when > 0, when, 999)
    who = cache["who"]
    first = t[r].min(1)
    clean = (first >= cache["damage"][r, a, b]) & (first <= 192) & ((t[r] == first[:, None]).sum(1) == 1)
    down = clean & (t[r, b] == first) & (who[r, b] == a)
    response = who[r, a]
    c = response.clip(min=0)
    ally = (response >= 0) & (c // 5 == b // 5) & (c != b) & live[r, c] & (t[r, c] >= t[r, a])
    trade = down & ally & (t[r, a] <= first + 128)
    reverse = clean & (t[r, a] == first)
    y = np.select([trade, down, reverse & (response == b), reverse & ally], [2, 1, 3, 4], default=0)
    return r, e, links[r, e].astype(float), y


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    valid, feat = design(h)
    r, e, m, y = events(valid, live)
    unique = (r < n) & (m == 1)
    print("unique", np.bincount(y[unique]))
    np.testing.assert_array_equal(np.bincount(y[unique]), [497, 704, 110, 172, 23])
    use = r < n
    actual = np.zeros((n, 5))
    np.add.at(actual, (r[use], y[use]), m[use])
    hit = actual.sum(1) > 0
    actual[:, 0] += 1 - actual.sum(1)
    idx = peer_index(live)
    order = idx[:, I] * 5 + idx[:, J] % 5
    np.testing.assert_array_equal(np.take_along_axis(valid, order, 1), valid)
    other = np.take_along_axis(feat["social"][..., -4:-2], order[..., None], 1)
    feat["shuffled"] = np.concatenate([feat["direct"], other, other * feat["direct"][..., 10:12]], -1)
    w = weights(dev)
    win = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        q = np.load(OUT / f"firstrike-{split}-local.npz")["direct"][:, :-1]
        independent = product(q)
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        effect = (raw[..., 23] - raw[:, :, 0, 24, None]).mean(0)
        old = np.load(OUT / f"convert-{split}-local.npz")
        predictions = {name: old[name] for name in ("timing", "inc", "social_only")}
        losses = {}
        for key in ("direct", "shuffled", "social"):
            counts = live.reshape(-1, 2, 5).sum(2)
            x = np.dstack([feat[key], counts[:, I // 5], counts[:, J // 5], counts[:, J // 5] == 1]).astype(np.float32)
            z = np.full((n, 50, 5), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                ok = np.isin(r, tr)
                assert not np.isin(r[ok], te).any()
                model = LogisticRegression(C=0.3, max_iter=300).fit(x[r[ok], e[ok]], y[ok], sample_weight=m[ok])
                np.testing.assert_array_equal(model.classes_, np.arange(5))
                z[te] = model.predict_proba(x[te].reshape(-1, x.shape[-1])).reshape(len(te), 50, 5)
            alone = counts[:n, J // 5] == 1
            for k in (2, 4):
                z[..., k][alone] = 0
            z /= z.sum(2, keepdims=True)
            assert not z[alone][:, [2, 4]].any()
            np.testing.assert_allclose(z.sum(2), 1, atol=1e-10)
            p = (q[..., None] * z).sum(1)
            p[:, 0] += 1 - q.sum(1)
            assert p.min() >= 0
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-10)
            parts = np.zeros((n, 5))
            np.add.at(parts, r[use], m[use, None] * (z[r[use], e[use]] - np.eye(5)[y[use]]) ** 2)
            losses[key] = dict(
                conditional=parts.sum(1),
                conditional_trade=parts[:, 2],
                conditional_intervention=parts[:, 4],
                all=((actual - p) ** 2).sum(1),
                trade=(actual[:, 2] - p[:, 2]) ** 2,
                intervention=(actual[:, 4] - p[:, 4]) ** 2,
            )
            value = (z[..., 1] + z[..., 2]) * effect[:, J] + (z[..., 3] + z[..., 4]) * effect[:, I]
            for kind, v in (("first", value), ("trade", value + z[..., 2] * effect[:, I])):
                predictions[key + "_" + kind] = np.clip(old["timing"] + ((q - independent) * v).sum(1), 0, 1)
        for ref in ("direct", "shuffled"):
            for task, loss in losses["social"].items():
                mask = hit if task.startswith("conditional") else np.ones(n, bool)
                frame = dev[mask]
                wt = weights(frame)
                a, b = losses[ref][task][mask], loss[mask]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        recipe="social",
                        control=ref,
                        windows=len(frame),
                        reference=wt @ a,
                        brier=wt @ b,
                        **interval(frame, wt, a - b),
                    )
                )
        for ref, p in predictions.items():
            if ref == "social_trade":
                continue
            v = predictions["social_trade"]
            a, b = (p - win) ** 2, (v - win) ** 2
            rows.append(
                dict(
                    split=split,
                    task="winner",
                    recipe="social_trade",
                    control=ref,
                    windows=n,
                    reference=w @ a,
                    brier=w @ b,
                    ece=score(v, win, w)["ece"],
                    **interval(dev, w, a - b),
                )
            )
        np.savez(OUT / f"rescue-{split}-local.npz", **predictions)
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-12)
    print(table[table.split == "maps"].round(7).to_string(index=False))
    table.to_csv(OUT / "rescue.csv", index=False)


if __name__ == "__main__":
    main()
