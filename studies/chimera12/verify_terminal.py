"""Recompute the five-class labels, model averages and scores from archived fits."""

import json

import numpy as np
import pandas as pd
from balance_audit import weighted
from score import compare, summarize
from terminal import DEST, KINDS, ROOT, SEEDS


def main():
    assert (DEST / "labels.csv").read_bytes() == (ROOT / "endpoint_check/labels.csv").read_bytes()
    d = pd.read_csv(ROOT / "rows.csv")
    a = pd.read_csv(ROOT / "endpoint_check/labels.csv").iloc[: len(d)]
    np.testing.assert_array_equal(a.idx, d.index)
    actual = (a.next2 - a.next3) - (a.now2 - a.now3)
    obs = np.where(a.remaining <= 320, 3 + d.win, 1 + np.sign(actual))
    with np.load(DEST / "held.npz") as z:
        np.testing.assert_array_equal(z["idx"], d.index)
        np.testing.assert_array_equal(z["y"], obs)
        p = z["p"]
    for fold in range(8):
        ix = np.flatnonzero(d.fold == fold)
        for i, name in enumerate(KINDS):
            values = []
            for seed in SEEDS:
                with np.load(DEST / f"{name}-{seed}-{fold}.npz") as z:
                    np.testing.assert_array_equal(ix, z["idx"])
                    assert np.isfinite(z["p"]).all() and z["p"].min() >= 0
                    np.testing.assert_allclose(z["p"].sum(1), 1, atol=2e-7)
                    values.append(z["p"].astype(float))
            np.testing.assert_allclose(p[ix, i], np.mean(values, axis=0), atol=1e-7, rtol=0)
    scores = json.loads((DEST / "results.json").read_text())
    loss = 1 + (p * p).sum(2) - 2 * p[np.arange(len(d)), :, obs.astype(int)]
    end = ((p[:, :, 3] + p[:, :, 4]) - (obs >= 3)[:, None]) ** 2
    for name, v in [("five_class", loss), ("round_end", end)]:
        np.testing.assert_allclose(weighted(d, v), [scores[name]["brier"][k] for k in KINDS], rtol=0, atol=1e-12)
    out = {}
    for name, mask in [
        ("continuing", obs < 3),
        ("terminal", obs >= 3),
        ("early", d.seconds <= 30),
        ("mid", d.seconds.between(35, 60)),
        ("late", d.seconds > 60),
    ]:
        sub = d[mask].copy()
        sub[KINDS] = loss[mask]
        t = summarize(sub, KINDS)
        out[name] = dict(
            windows=len(sub),
            brier=t.mean().to_dict(),
            vs_state=compare(t, "state", "relational"),
            vs_snapshot=compare(t, "static_rel", "relational"),
        )
        print(name, out[name]["brier"])
    (DEST / "checks.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
