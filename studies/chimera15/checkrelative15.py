"""Factor timing and coordinate representation under six matched development seeds."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from integrate15 import summary
from latecurve15 import curve, data
from roster15 import evaluate
from sixscene15 import change, update
from swing15 import DEST, load_forecasts


def main(stage):
    assert stage in ("baseline", "relative", "center", "final")
    d, y, m = load_forecasts()
    ref = m["candidate"]
    base = construct(ref)["both"]
    f, changed, late, w, _ = data(False)
    entries = {"full": ("fineplayer", "partial"), "zero": ("localfine", "xyz")}
    if stage != "baseline":
        entries["zero_both"] = ("relativetime", "both")
        entries["zero_teamtime"] = ("relativetime", "teamtime")
    if stage in ("center", "final"):
        entries["center"] = ("centeredbase", "partial")
    if stage == "final":
        entries["center_both"] = ("centeredtime", "both")
    people = {}
    models = {}
    for key, (prefix, mode) in entries.items():
        models[key] = np.load(DEST / f"{prefix}-{mode}.npy")
        people[key] = np.load(DEST / f"{prefix}-players-{mode}.npy")
    for key in ("both", "teamtime"):
        models["full_" + key] = np.concatenate(
            [np.load(DEST / f"{prefix}-{key}.npy") for prefix in ("timing", "repeattiming")]
        )
        people["full_" + key] = np.mean(
            [np.load(DEST / f"{prefix}-players-{key}.npy").astype(float) for prefix in ("timing", "repeattiming")],
            axis=0,
        )
    out = {}
    metrics = []
    comparisons = []
    paths = []
    for key, q in models.items():
        assert q.shape == (6, len(d), 3) and (q >= 0).all()
        np.testing.assert_allclose(q.sum(2), 1, atol=1e-5)
        out[key] = update(base, q[:, :, [0, 2]].sum(2))
        p = change(out[key])[f.index]
        use = late | ~changed
        hit, area = curve(late[use], p[use], w[use], 0.08)
        paths.append(
            dict(
                recipe=key,
                late_loss=np.average((p[late] - 1) ** 2, weights=w[late]),
                stable_loss=np.average(p[~changed] ** 2, weights=w[~changed]),
                late_at_eight=hit,
                mean_recall=area,
            )
        )
    valid = y < 3
    for control in ("full", "zero", "center"):
        if control not in out:
            continue
        subset = {k: v for k, v in out.items() if control == "full" or k.startswith(control)}
        if len(subset) <= 1:
            continue
        metrics.append(
            contrasts(
                d[valid], (y[valid] != 1).astype(int), {k: change(v)[valid] for k, v in subset.items()}, control
            ).assign(reference=control)
        )
        for k, v in subset.items():
            if k != control:
                comparisons.append(
                    summary(d, y, {**ref, "endpoint": out[control]}, v).assign(recipe=k, reference=control)
                )
    endpoint = pd.concat(comparisons, ignore_index=True)
    scores = pd.concat(metrics, ignore_index=True)
    np.testing.assert_allclose(scores.query("recipe=='full'").brier, 0.13152894485870592, atol=1e-9, rtol=0)
    np.testing.assert_allclose(scores.query("recipe=='full_both'").brier, 0.13144380004999412, atol=1e-9, rtol=0)
    for name, df in [
        ("endpoint", endpoint),
        ("change", scores),
        ("paths", pd.DataFrame(paths)),
        ("roster", evaluate(people)),
    ]:
        if stage != "baseline":
            df.to_csv(DEST / f"relative_{name}.csv", index=False)
    print(
        endpoint[["recipe", "reference", "candidate", "gain", "lower", "upper", "improved"]]
        .round(6)
        .to_string(index=False)
    )
    print(
        scores.query("reference=='full'")[["recipe", "brier", "gain", "lower", "upper", "improved"]]
        .round(6)
        .to_string(index=False)
    )
    print(pd.DataFrame(paths).round(6).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "final")
