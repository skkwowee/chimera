"""Exact orthogonal decomposition of development Brier differences."""

import numpy as np
import pandas as pd
from candidate15 import construct
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    d, y, m = load_forecasts()
    _, h, _, labels = development()
    np.testing.assert_array_equal(labels[: len(y)], y)
    ten = (h[: len(y), -1, :, 5] > 0).all(1)
    basis = np.array([[-1, 0, 1, 0, 0], [1, -2, 1, 0, 0], [0, 0, 0, -1, 1], [2, 2, 2, -3, -3]], float)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    np.testing.assert_allclose(basis.T @ basis, np.eye(5) - 0.2, atol=1e-10)
    selected = update(construct(m["candidate"])["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    models = {"selected": selected}
    for key in ["static", "clock", "dynamic", "shuffle", "fixed"]:
        a = np.load(DEST / f"swarm-{key}.npy")
        models[key] = 0.75 * selected + 0.25 * a
        signed = selected.copy()
        mass = selected[:, 0] + selected[:, 2]
        gap = np.clip(models[key][:, 2] - models[key][:, 0], -mass, mass)
        signed[:, 0] = (mass - gap) / 2
        signed[:, 2] = (mass + gap) / 2
        models[key + "_signed"] = signed
    errors = {}
    for k, p in models.items():
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        residual = p - np.eye(5)[y]
        parts = (residual @ basis.T) ** 2
        total = (residual**2).sum(1)
        np.testing.assert_allclose(parts.sum(1), total, atol=1e-10)
        errors[k] = np.column_stack([total, parts])
    rows = []
    for group, mask in [("all", np.ones(len(y), bool)), ("ten", ten), ("reduced", ~ten)]:
        w = weights(d[mask])
        for base, key in [("selected", k) for k in models if k != "selected"] + [
            ("static", "clock"),
            ("clock", "dynamic"),
            ("fixed", "dynamic"),
            ("shuffle", "dynamic"),
        ]:
            for j, metric in enumerate(["total", "signed", "stable", "winner", "terminal"]):
                a, b = errors[base][mask, j], errors[key][mask, j]
                by = pd.Series(w * (a - b)).groupby(d.series.to_numpy()[mask]).sum().to_numpy()
                assert len(by) == 16
                lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        group=group,
                        control=base,
                        recipe=key,
                        metric=metric,
                        windows=len(a),
                        baseline=w @ a,
                        value=w @ b,
                        gain=by.sum(),
                        lower=lo,
                        upper=hi,
                        improved=(by > 0).sum(),
                    )
                )
    table = pd.DataFrame(rows)
    print(
        table.query("group=='all' and (metric=='total' or (control=='selected' and recipe=='dynamic'))")
        .round(6)
        .to_string(index=False)
    )
    table.to_csv(DEST / "swarm.csv", index=False)


if __name__ == "__main__":
    main()
