"""Marginalize predicted five-second loss sequences before scoring round winners."""

import numpy as np
import pandas as pd
from firstrike16 import I, J, design
from history16 import DEST, OUT, development, folds, load_forecasts
from reliability16 import score
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

# isort: split
from firstweight15 import interval
from swing15 import weights


def sequence():
    when = np.load(OUT / "outcomes-local.npz")["when"]
    t = np.where(when > 0, when, 999)
    order = np.argsort(t, axis=1)
    a, b, c = np.take_along_axis(t, order[:, :3], 1).T
    first, second = (order[:, :2] // 5).T
    # None, T, CT, TT, T-CT, CT-T, CT-CT, ambiguous.
    return np.select(
        [a == 999, (a == b) | ((b == c) & (b < 999)), b == 999], [0, 7, 1 + first], default=3 + 2 * first + second
    )


def context(d, h):
    live = h[:, -1, :, 5] > 0
    count = live.reshape(-1, 2, 5).sum(2)
    fields = [count / 5, (count == 1).astype(float)]
    for channel, scale in ((5, 500), (6, 500), (7, 25000)):
        fields.append((h[:, -1, :, channel] * live).reshape(-1, 2, 5).sum(2) / scale)
    phase = h[:, -1, 0, 13]
    clock = d.seconds.to_numpy() / 100
    fields.extend([clock, phase, clock * phase, phase[:, None] * count / 5])
    state = np.column_stack(fields)
    valid, feat = design(h)
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -1]
    x = feat["direct"]
    speed = np.linalg.norm(h[:, -1, :, :3] - h[:, -2, :, :3], axis=2) / 120
    signals = []
    for v in (
        x[..., 1],
        x[..., 3],
        x[..., 10],
        x[..., 10] * x[..., 1],
        x[..., 10] * x[..., 11],
        hit[:, I, J],
        speed[:, I],
    ):
        scores = (v * valid).reshape(-1, 2, 25)
        signals.extend([scores.max(2), scores.mean(2)])
    need = np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [1, 1], [0, 2], [0, 0]])
    possible = (count[:, None] >= need).all(2)
    possible[:, 7] = count.sum(1) >= 2
    return state, np.column_stack([state, *signals]), possible


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    y = d.win.to_numpy(float)
    np.testing.assert_array_equal(y[:n], dev.win)
    label = sequence()
    np.testing.assert_array_equal(np.bincount(label[:n]), [9026, 1181, 1020, 351, 356, 266, 189, 7])
    state, full, valid = context(d, h)
    assert valid[np.arange(len(d)), label].all()
    w = weights(dev)
    records = []
    for split in ("teams", "maps"):
        q = {k: np.full((n, 8), np.nan) for k in ("state", "geometry", "full")}
        values = np.full((n, 8), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            assert not np.intersect1d(tr, te).size
            for key, x in (("state", state), ("geometry", full[:, : state.shape[1] + 4]), ("full", full)):
                model = LogisticRegression(C=1, max_iter=300).fit(x[tr], label[tr])
                z = np.zeros((len(te), 8))
                z[:, model.classes_] = model.predict_proba(x[te])
                z *= valid[te]
                q[key][te] = z / z.sum(1, keepdims=True)
            # Shared state slopes with a separate intercept per loss sequence.
            model = LogisticRegression(C=1, max_iter=300).fit(np.column_stack([full[tr], np.eye(8)[label[tr]]]), y[tr])
            values[te] = expit((full[te] @ model.coef_[0, :-8] + model.intercept_[0])[:, None] + model.coef_[0, -8:])
        assert np.isfinite(values).all()
        prob = q["full"]
        np.testing.assert_allclose(prob.sum(1), 1, atol=1e-10)
        assert not prob[~valid[:n]].any()
        q["equal"] = prob.copy()
        q["equal"][:, 4:6] = prob[:, 4:6].mean(1, keepdims=True)
        q["reverse"] = prob.copy()
        q["reverse"][:, 4:6] = prob[:, 5:3:-1]
        q["prior"] = prob.copy()
        ratios = q["state"][:, 4:6]
        q["prior"][:, 4:6] = prob[:, 4:6].sum(1, keepdims=True) * ratios / ratios.sum(1, keepdims=True).clip(min=1e-30)
        for matrix in q.values():
            np.testing.assert_allclose(matrix.sum(1), 1, atol=1e-10)
        expected = {k: (v * values).sum(1) for k, v in q.items()}
        correction = expected["full"] - expected["equal"]
        np.testing.assert_allclose(
            correction, (prob[:, 4] - prob[:, 5]) * (values[:, 4] - values[:, 5]) / 2, atol=1e-12
        )
        old = np.load(OUT / f"convert-{split}-local.npz")
        base = old["social_only"]
        pred = dict(
            inc=old["inc"],
            base=base,
            order=np.clip(base + correction, 0, 1),
            reverse=np.clip(base - correction, 0, 1),
            residual_order=np.clip(base + expected["full"] - expected["prior"], 0, 1),
            behavior=np.clip(base + expected["full"] - expected["geometry"], 0, 1),
            events=np.clip(base + expected["full"] - expected["state"], 0, 1),
        )
        errors = {k: ((v - np.eye(8)[label[:n]]) ** 2).sum(1) for k, v in q.items()}
        for task, items, pairs in (
            ("sequence", errors, [("full", k) for k in ("state", "geometry", "prior", "equal", "reverse")]),
            (
                "mixture",
                {k: (p - y[:n]) ** 2 for k, p in expected.items()},
                [("full", k) for k in ("state", "geometry", "prior", "equal", "reverse")],
            ),
            (
                "winner",
                {k: (p - y[:n]) ** 2 for k, p in pred.items()},
                [
                    ("order", "base"),
                    ("order", "inc"),
                    ("order", "reverse"),
                    ("events", "base"),
                    ("events", "inc"),
                    ("behavior", "base"),
                    ("residual_order", "base"),
                ],
            ),
        ):
            for key, ref in pairs:
                a, b = items[ref], items[key]
                cal = (
                    None
                    if task == "sequence"
                    else score((pred if task == "winner" else expected)[key], y[:n], w)["ece"]
                )
                records.append(
                    dict(
                        split=split,
                        task=task,
                        recipe=key,
                        control=ref,
                        reference=w @ a,
                        brier=w @ b,
                        ece=cal,
                        **interval(dev, w, a - b),
                    )
                )
        np.savez(
            OUT / f"order-{split}-local.npz", **pred, prob=prob, values=values, state=q["state"], geometry=q["geometry"]
        )
    t = pd.DataFrame(records)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t.round(8).to_string(index=False))
    t.to_csv(OUT / "order.csv", index=False)


if __name__ == "__main__":
    main()
