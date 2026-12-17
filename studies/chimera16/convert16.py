"""Predict which endpoint falls first after a possible opening hit."""

import numpy as np
import pandas as pd
from firstrike16 import I, J, design, labels
from history16 import OUT, development, folds, load_forecasts
from reliability16 import score
from sklearn.linear_model import LogisticRegression
from social16 import peer_index

# isort: split
from firstweight15 import interval
from swing15 import weights


def outcomes(valid, horizon=64):
    mass = labels(valid, horizon)[:, :-1].astype(float)
    data = np.load(OUT / "outcomes-local.npz")
    when = data["when"]
    t = np.where(when > 0, when, 999)
    first = t.min(1, keepdims=True)
    unique = ((t == first).sum(1, keepdims=True) == 1) & (first <= 320)
    after = first >= data["damage"][:, I, J]
    target = np.where(unique & after & (t[:, J] == first), 1, np.where(unique & after & (t[:, I] == first), 2, 0))
    return mass, target


def product(q):
    joint = q.reshape(-1, 2, 5, 5)
    m = joint.sum(3, keepdims=True) * joint.sum(2, keepdims=True) / joint.sum((2, 3), keepdims=True).clip(min=1e-30)
    for axis in (2, 3):
        np.testing.assert_allclose(m.sum(axis), joint.sum(axis), atol=1e-12)
    return m.reshape(q.shape)


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    valid, features = design(h)
    idx = peer_index(h[:, -1, :, 5] > 0)
    order = idx[:, I] * 5 + idx[:, J] % 5
    np.testing.assert_array_equal(np.sort(order, axis=1), np.broadcast_to(np.arange(50), order.shape))
    np.testing.assert_array_equal(np.take_along_axis(valid, order, 1), valid)
    other = np.take_along_axis(features["social"][..., -4:-2], order[..., None], axis=1)
    features["shuffled"] = np.concatenate([features["direct"], other, other * features["direct"][..., 10:12]], -1)
    mass, target = outcomes(valid)
    row, edge = np.where(mass)
    w = weights(dev)
    win = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        plans = {}
        for key in ("context", "direct", "shuffled", "social"):
            prob = np.full((n, 50, 3), np.nan)
            x = features[key]
            for _, _, tr, te in folds(d, split == "maps"):
                ok = np.isin(row, tr)
                a, b = row[ok], edge[ok]
                assert not np.isin(a, te).any()
                model = LogisticRegression(C=0.3, max_iter=200).fit(x[a, b], target[a, b], sample_weight=mass[a, b])
                np.testing.assert_array_equal(model.classes_, np.arange(3))
                prob[te] = model.predict_proba(x[te].reshape(-1, x.shape[-1])).reshape(len(te), 50, 3)
            np.testing.assert_allclose(prob.sum(2), 1, atol=1e-10)
            plans[key] = prob
        np.savez(OUT / f"conversion-{split}-local.npz", **plans)
        strikes = np.load(OUT / f"firstrike-{split}-local.npz")
        q = strikes["direct"][:, :-1]
        p = product(q)
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        effects = (raw[..., 23] - raw[:, :, 0, 24, None]).mean(0)
        base = np.load(OUT / f"spotfit-{split}-local.npz")["timing"]
        forecasts = dict(timing=base, inc=np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"])
        m = mass[:n]
        observed = np.eye(3)[target[:n]]
        hit = m.sum(1) > 0
        print(split, "hit windows", hit.sum())

        def compare(task, key, ref, a, b, cal, mask=None, split=split):
            frame, weight = dev, w
            if mask is not None:
                frame = dev[mask]
                weight = weights(frame)
                a, b = a[mask], b[mask]
            rows.append(
                dict(
                    split=split,
                    task=task,
                    recipe=key,
                    control=ref,
                    windows=len(frame),
                    reference=weight @ a,
                    brier=weight @ b,
                    ece=cal,
                    **interval(frame, weight, a - b),
                )
            )

        conditional = {}
        for key, z in plans.items():
            conditional[key] = (m * ((z - observed) ** 2).sum(2)).sum(1)
            if key != "context":
                compare("given_hit", key, "context", conditional["context"], conditional[key], None, hit)
            if key == "social":
                for ref in ("direct", "shuffled"):
                    compare("given_hit", key, ref, conditional[ref], conditional[key], None, hit)
            value = z[..., 1] * effects[:, J] + z[..., 2] * effects[:, I]
            for name, dist in (("joint", q), ("product", p)):
                forecasts[key + "_" + name] = np.clip(base + ((dist - strikes["context"][:, :-1]) * value).sum(1), 0, 1)
            forecasts[key + "_only"] = np.clip(base + ((q - p) * value).sum(1), 0, 1)
            for j, label in ((1, "victim"), (2, "attacker")):
                y = (m * observed[..., j]).sum(1)
                joint = (q * z[..., j]).sum(1)
                independent = (p * z[..., j]).sum(1)
                assert np.isfinite(joint).all() and joint.max() <= 1
                compare(label, key, "product", (independent - y) ** 2, (joint - y) ** 2, None)
        for key, pred in forecasts.items():
            if key in ("timing", "inc") or key.endswith("_product"):
                continue
            refs = ["timing", "inc"]
            if key.endswith("_joint"):
                refs.append(key.replace("_joint", "_product"))
            if key.startswith("social_"):
                refs.extend([key.replace("social", name) for name in ("direct", "shuffled")])
            for ref in refs:
                compare("winner", key, ref, (forecasts[ref] - win) ** 2, (pred - win) ** 2, score(pred, win, w)["ece"])
        np.savez(OUT / f"convert-{split}-local.npz", **forecasts)
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-12)
    print(table[(table.split == "maps") & (table.control != "inc")].round(8).to_string(index=False))
    table.to_csv(OUT / "convert.csv", index=False)


if __name__ == "__main__":
    main()
