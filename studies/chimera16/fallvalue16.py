"""How much do specific first-loss pairings change the conditional round forecast?"""

import numpy as np
import pandas as pd
from fallpair16 import I, J, design, labels
from hazard16 import GROUP
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression


def value_inputs(d, h):
    valid, feat = design(h)
    r, e = np.where(labels(valid))
    state = context(d, h)[0]
    z = feat["social"]
    live = h[:, -1, :, 5] > 0
    ally = J[:, None] // 5 * 5 + (J[:, None] + np.arange(1, 5)) % 5
    seen = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    near = np.exp(-np.linalg.norm(h[:, -1, ally, :3] - h[:, -1, I, None, :3], axis=-1) / 600) * live[:, ally]
    support = seen[:, ally, I[:, None]].sum(2)
    extra = np.dstack([z, near.max(2), support, support * z[..., 1]])
    return valid, r, e, state, extra


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    valid, r, e, state, extra = value_inputs(d, h)
    live = h[:, -1, :, 5] > 0
    sign = np.where(I < 5, 1.0, -1.0)
    features = np.concatenate(
        [
            np.broadcast_to(state[:, None], (len(d), 50, state.shape[1])),
            np.dstack([extra, extra * sign[None, :, None]]),
        ],
        2,
    )
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        value = np.full((n, 50), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.isin(r, tr)
            model = LogisticRegression(C=0.25, max_iter=300).fit(features[r[a], e[a]], d.win.to_numpy()[r[a]])
            value[te] = model.predict_proba(features[te].reshape(-1, features.shape[-1]))[:, 1].reshape(-1, 50)
        assert np.isfinite(value).all()
        old = np.load(OUT / f"order-{split}-local.npz")
        base = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        p = np.clip(old["base"] + ((base - old["geometry"]) * old["values"]).sum(1), 0, 1)
        # Pair blocks are indexed by killer side. Reverse the first-loss team axis.
        mass = base[:, GROUP].sum(2)[:, ::-1, None, None]

        def scale(v, mass=mass):
            a = v.reshape(n, 2, 5, 5).astype(float)
            return a * mass / a.sum((2, 3), keepdims=True).clip(min=1e-30)

        data = np.load(OUT / f"fallpair-{split}-local.npz")
        q = scale(data["actual"])
        prod = q.sum(2, keepdims=True) * q.sum(3, keepdims=True) / q.sum((2, 3), keepdims=True).clip(min=1e-30)
        for axis in (2, 3):
            np.testing.assert_allclose(q.sum(axis), prod.sum(axis), atol=1e-12)
        uniform = scale(valid[:n])
        v = value.reshape(q.shape)
        wm = uniform.sum((2, 3), keepdims=True)
        centered = v - (v * uniform).sum((2, 3), keepdims=True) / wm.clip(min=1e-30)
        by_killer = (centered * uniform).sum(3, keepdims=True) / uniform.sum(3, keepdims=True).clip(min=1e-30)
        by_victim = (centered * uniform).sum(2, keepdims=True) / uniform.sum(2, keepdims=True).clip(min=1e-30)
        interaction = centered - by_killer - by_victim
        delta = q - uniform
        terms = np.stack([(delta * z).reshape(n, 50) for z in (by_killer, by_victim, interaction)], axis=2)
        np.testing.assert_allclose(terms.sum((1, 2)), (delta * v).sum((1, 2, 3)), atol=1e-12)
        players = (terms[:, :, 0] + terms[:, :, 2] / 2) @ np.eye(10)[I] + (
            terms[:, :, 1] + terms[:, :, 2] / 2
        ) @ np.eye(10)[J]
        assert abs(players[~live[:n]]).max() < 1e-12
        forecast = np.clip(p + players.sum(1), 0, 1)
        clipping = forecast - p - players.sum(1)
        np.savez(
            OUT / f"fallcredit-{split}-local.npz",
            players=players,
            value=value,
            joint=q,
            uniform=uniform,
            terms=terms,
            base=p,
            pred=forecast,
            clipping=clipping,
        )
        for key, control in (
            ("product", prod),
            ("uniform", uniform),
            ("basic_vs_uniform", uniform),
            ("independent_vs_uniform", uniform),
            ("killer_component", uniform),
            ("victim_component", uniform),
            ("interaction_component", uniform),
            ("basic", scale(data["basic"])),
            ("rotated", scale(data["rotated"])),
        ):
            diff = (q - control).reshape(n, 50)
            np.testing.assert_allclose(diff.reshape(n, 2, 25).sum(2), 0, atol=1e-12)
            adjustment = diff * value
            if key == "basic_vs_uniform":
                adjustment = (scale(data["basic"]) - uniform).reshape(n, 50) * value
            if key == "independent_vs_uniform":
                adjustment = (prod - uniform).reshape(n, 50) * value
            if key.endswith("_component"):
                adjustment = terms[:, :, ["killer_component", "victim_component", "interaction_component"].index(key)]
            updated = np.clip(p + adjustment.sum(1), 0, 1)
            if key == "uniform":
                np.testing.assert_allclose(updated, forecast, atol=1e-12)
            a, b = (p - y) ** 2, (updated - y) ** 2
            rows.append(
                dict(
                    split=split,
                    control=key,
                    reference=w @ a,
                    brier=w @ b,
                    ece=score(updated, y, w)["ece"],
                    mean_abs_shift=w @ abs(updated - p),
                    **interval(dev, w, a - b),
                )
            )
            if key == "product":
                np.savez(OUT / f"fallvalue-{split}-local.npz", adjustment=adjustment, pred=updated)
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT / "fallvalue.csv", index=False)


if __name__ == "__main__":
    main()
