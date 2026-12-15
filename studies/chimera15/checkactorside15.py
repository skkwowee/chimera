"""Compare direct direction, matched rotations and the fixed 25 percent blend."""

import numpy as np
import pandas as pd
from actorside15 import MODES
from candidate15 import construct
from compare15 import evaluate
from integrate15 import offset, summary
from reproduce15 import cached
from sixscene15 import update
from swing15 import DEST, load_forecasts
from transitions15 import targets


def main(prefix="actorside", modes=MODES, comparisons=None):
    from features14 import development

    d, y, m = load_forecasts()
    f, h, r, labels = development()
    np.testing.assert_array_equal(y, labels[: len(y)])
    t = targets(f, h, r)[0][: len(y), :, 1]
    full = (h[: len(y), -1, :, 5] > 0).all(1)
    changed = np.isin(y, [0, 2])
    ten = full & changed & (t > 0).any(1)
    assert ten.sum() == 658
    prior = m["candidate"]
    base = update(construct(prior)["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    raw = {k: np.load(DEST / f"{prefix}-{k}.npy") for k in modes}
    np.testing.assert_allclose(raw["off"], cached()[1], rtol=0, atol=1e-6)
    for k in modes[1:] if comparisons is None else []:
        extra = np.load(DEST / f"{prefix}-audit-{k}.npy")
        if prefix in ("actorside", "slotinput") or k == "fullonly":
            np.testing.assert_allclose(extra[:, ~full], np.repeat(raw[k][:, ~full, None], 2, axis=-1), atol=1e-7)
        raw[k + "_zero"] = extra[..., 0]
        if k != "exchange":
            raw[k + "_swap"] = extra[..., 1]
    results = []
    endpoints = []
    for block, s in [("first", slice(3)), ("second", slice(3, 6)), ("six", slice(6))]:
        direct = {k: p[s].mean(0) for k, p in raw.items()}
        blend = {k: offset(0.75 * prior["direction"][:, 1].astype(float) + 0.25 * p, 0.15) for k, p in direct.items()}
        if block == "six":
            np.testing.assert_allclose(blend["off"], base[:, 2] / base[:, [0, 2]].sum(1), atol=1e-7)
            for key in modes[1:]:
                p = base.copy()
                prob = blend[key]
                p[:, [0, 2]] = base[:, [0, 2]].sum(1, keepdims=True) * np.column_stack([1 - prob, prob])
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                endpoints.append(summary(d, y, {**prior, "endpoint": base}, p).assign(recipe=key))
        for name, models in [("direct", direct), ("blend", blend)]:
            for group, mask in [("all", changed), ("ten", ten)]:
                refs = {"off": modes[1:], "exchange": modes[2:]}
                if prefix == "slotinput":
                    refs["state"] = ["aligned", "exchange", "pooled", "motion", "posture", "orientation"]
                    refs["pooled"] = ["aligned", "exchange"]
                for k in modes[2:]:
                    refs[k + "_swap"] = [k]
                    refs[k + "_zero"] = [k]
                if comparisons is not None:
                    refs = comparisons
                for ref, keys in refs.items():
                    scores = evaluate(
                        d[mask], (y[mask] == 2).astype(int), models[ref][mask], {k: models[k][mask] for k in keys}
                    )
                    results.append(scores.assign(block=block, model=name, group=group, control=ref))
    table = pd.concat(results)
    print(
        table.query("block=='six' and model=='blend'")[
            ["group", "recipe", "control", "brier", "gain", "lower", "upper", "improved"]
        ]
        .round(6)
        .to_string(index=False)
    )
    table.to_csv(DEST / f"{prefix}_direction.csv", index=False)
    pd.concat(endpoints).to_csv(DEST / f"{prefix}_endpoint.csv", index=False)


if __name__ == "__main__":
    main()
