"""Compare the value of the current snapshot, teammate assignment and temporal order."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from historyorder15 import MODES, check
from integrate15 import offset
from roundrank15 import pairs
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def main(test, study=None):
    from features14 import development

    d, y, m = load_forecasts()
    f, h, r, labels = development()
    np.testing.assert_array_equal(y, labels[: len(y)])
    a, b = pairs(f, h, labels, np.arange(len(y))).T
    assert len(a) == 1383 and len(np.unique([a, b])) == 624
    assert (d.series.to_numpy()[a] == d.series.to_numpy()[b]).all()
    change = np.isin(y, [0, 2])
    ten = change & (h[: len(y), -1, :, 5] > 0).all(1) & (targets(f, h, r)[0][: len(y), :, 1] > 0).any(1)
    assert ten.sum() == 658

    def read(name):
        data = np.load(DEST / f"{name}.npy")
        assert data.shape == (6, len(y)) and ((data >= 0) & (data <= 1)).all()
        return data

    raw = {"state": read("proxyroles-state"), "original": read("proxyroles-sign"), "pair": read("proxyroles-pair0")}
    raw.update({f"whole{i}": read(f"proxyroles-pair{i}") for i in range(1, 5)})
    target = "pair"
    rotations = ("whole", "swap")
    name = "historyorder"
    if study:
        name, modes, target, rotations = study
        raw = {k: read(f"{name}-{k}") for k in modes}
        raw["history"] = read("historyorder-pair")
        np.testing.assert_allclose(raw["freeze"], read("historyorder-freeze"), rtol=0, atol=1e-6)
        pd.testing.assert_frame_equal(
            pd.read_csv(DEST / f"{name}_coverage.csv"), pd.read_csv(DEST / "historyorder_coverage.csv")
        )
    elif not test:
        raw.update({k: read(f"historyorder-{k}") for k in MODES})
        np.testing.assert_allclose(raw["pair"], read("proxyroles-pair0"), rtol=0, atol=1e-6)
    prior = m["candidate"]
    base = update(construct(prior)["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    rows = []
    for block, s in [("first", slice(3)), ("second", slice(3, 6)), ("six", slice(6))]:
        specialist = {k: v[s].mean(0) for k, v in raw.items()}
        blend = {
            k: offset(0.75 * prior["direction"][:, 1].astype(float) + 0.25 * v, 0.15) for k, v in specialist.items()
        }
        for task, mask, data in [
            ("ten", ten, blend),
            ("all", change, blend),
            ("order", None, blend),
            ("specialist_order", None, specialist),
            ("endpoint", None, blend),
            ("gated", None, blend),
        ]:
            scores = {}
            for k, p in data.items():
                if mask is not None:
                    frame = d[mask]
                    cost = weights(frame) * (p[mask] - (y[mask] == 2)) ** 2 * 16
                elif task in ("endpoint", "gated"):
                    frame = d
                    out = base.copy()
                    out[:, [0, 2]] = base[:, [0, 2]].sum(1, keepdims=True) * np.column_stack([1 - p, p])
                    if task == "gated":
                        reduced = ~(h[: len(y), -1, :, 5] > 0).all(1)
                        out[reduced] = base[reduced]
                    cost = weights(frame) * ((out - np.eye(5)[y]) ** 2).sum(1) * 16
                else:
                    frame = d.iloc[a]
                    cost = (p[a] < p[b]).astype(float) + 0.5 * (p[a] == p[b])
                grouped = pd.Series(cost).groupby(frame.series.to_numpy())
                scores[k] = (grouped.mean() if task.endswith("order") else grouped.sum()).to_numpy()
                assert len(scores[k]) == 16
            for prefix in rotations:
                if prefix + "1" in scores:
                    scores[prefix] = np.mean([scores.pop(prefix + str(i)) for i in range(1, 5)], axis=0)
            for control, v in scores.items():
                if control == target:
                    continue
                delta = v - scores[target]
                lo, hi = np.quantile(np.random.default_rng(1515).choice(delta, (20000, 16)).mean(1), [0.025, 0.975])
                rows.append(
                    dict(
                        block=block,
                        task=task,
                        control=control,
                        reference=v.mean(),
                        aligned=scores[target].mean(),
                        gain=delta.mean(),
                        lower=lo,
                        upper=hi,
                        improved=(delta > 0).sum(),
                    )
                )
    table = pd.DataFrame(rows)
    if study:
        ref = pd.read_csv(DEST / "historyorder_comparison.csv").query("control=='freeze'").set_index(["task", "block"])
        actual = table.query("control=='freeze'").set_index(["task", "block"])
        np.testing.assert_allclose(actual.reference, ref.loc[actual.index].reference, atol=1e-10, rtol=0)
    else:
        ref = pd.read_csv(DEST / "proxyroles_comparison.csv").query(
            "test=='proxy_assignment' and group=='ten' and block=='six'"
        )
        np.testing.assert_allclose(
            table.query("task=='ten' and control=='whole' and block=='six'").gain, ref.gain, atol=1e-9
        )
        ep = pd.read_csv(DEST / "lagshare_endpoint.csv").control.iloc[0]
        np.testing.assert_allclose(table.query("task=='endpoint' and block=='six'").aligned, ep, atol=1e-8)
    print(table.query("block=='six' and task in ['ten','order','endpoint','gated']").round(6).to_string(index=False))
    if not test:
        table.to_csv(DEST / f"{name}_comparison.csv", index=False)


if __name__ == "__main__":
    check()
    main("--test" in sys.argv)
