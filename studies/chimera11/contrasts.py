"""Prespecified timing and predictor comparisons for Chimera 11."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("outputs/chimera11")
HERE = Path(__file__).resolve().parent


def losses(d):
    linear = 2 * d.blend - d.neural
    assert linear.between(0, 1).all()
    focus = d.seconds.isin([10, 12])
    switch = linear.where(focus, d.neural)
    return pd.DataFrame(
        {
            name: (p - d.expanded) ** 2
            for name, p in dict(neural=d.neural, blend=d.blend, linear=linear, switch=switch).items()
        }
    )


def effects(d):
    l = losses(d)
    assert d.groupby("event").series.nunique().eq(1).all()
    focus = d.seconds.isin([10, 12])
    sparse = d.seconds.isin([4, 14, 24])
    delta = l.neural - l.blend

    def avg(mask):
        return delta[mask].groupby(d.event[mask]).mean()

    out = l.groupby(d.event).mean()
    out["outside"] = avg(~focus)
    out["focus"] = avg(focus)
    out["difference"] = out.focus - out.outside
    out["sparse"] = avg(sparse)
    out["all_gain"] = out.neural - out.blend
    out["switch_vs_neural"] = out.neural - out.switch
    out["switch_vs_blend"] = out.blend - out.switch
    out["linear_vs_neural"] = out.neural - out.linear
    assert np.isfinite(out.to_numpy()).all()
    return out


def summarize(x):
    v = x.to_numpy()
    n = len(v)
    assert n >= 2
    means = np.random.default_rng(913).choice(v, (20000, n)).mean(axis=1)
    omit = (v.sum() - v) / (n - 1)
    return dict(
        gain=float(v.mean()),
        wins=int((v > 0).sum()),
        interval=np.quantile(means, [0.025, 0.975]).tolist(),
        leave_one_out=[float(omit.min()), float(omit.max())],
    )


def run():
    d = pd.read_csv(ROOT / "predictions.csv")
    lock = json.loads((HERE / "series.json").read_text())
    expected = {(r["event"], r["series"], Path(f["path"]).stem) for r in lock["cohort"] for f in r["maps"]}
    assert set(zip(d.event, d.series, d.demo, strict=True)) == expected
    assert not d.duplicated(["series", "demo", "freeze", "side", "seconds"]).any()
    assert set(d.seconds) == set(range(4, 31, 2))
    table = effects(d)
    scores = table.iloc[:, :4].mean().to_dict()
    tests = {name: summarize(table[name]) for name in table.columns[4:]}
    ref = json.loads((ROOT / "metrics.json").read_text())
    np.testing.assert_allclose(tests["all_gain"]["interval"], ref["interval"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(tests["sparse"]["gain"], ref["diagnostics"]["sparse"]["gain"], rtol=0, atol=1e-12)
    groups = {}
    for r in lock["cohort"]:
        pair = tuple(sorted(Path(r["maps"][0]["path"]).stem.split("-m1-")[0].split("-vs-")))
        groups.setdefault(pair, []).append(r["event"])
    repeated = [g for g in groups.values() if len(g) > 1]
    assert len(repeated) == 1 and len(repeated[0]) == 2
    unique = {name: table.drop(name).iloc[:, 4:].mean().to_dict() for name in repeated[0]}
    result = dict(
        windows=len(d),
        outside=int((~d.seconds.isin([10, 12])).sum()),
        events=len(table),
        scores=scores,
        tests=tests,
        omit_repeated_event=unique,
    )
    (ROOT / "contrasts.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    table.to_csv(ROOT / "events.csv", float_format="%.10f")
    print(scores)
    for name, t in tests.items():
        print(name, t)


if __name__ == "__main__":
    run()
