"""Check partial-label variants against exactly matched sign predictions."""

import sys

import numpy as np
import pandas as pd
import torch
from candidate15 import construct
from integrate15 import offset, summary
from shareloss15 import MODES, Share, shares
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def check():
    h = np.full((3, 1, 10, 6), 100.0)
    h[1, 0, :2, 5] = [90, 70]
    q = torch.tensor(shares(h, np.array([1, -1, -1]), np.ones(3, bool), np.arange(3) == 0))
    assert q.sum() == 1 and q[0, 0, 0] == 0.25
    model = Share(76, 55, 17, True, mode="teams")
    z = torch.randn(3, 2, 5, 64)
    model.hidden = z.flatten(1, 2)
    a = model.penalty(q, "share0")
    assert model.penalty(0 * q, "share0") == 0 and model.penalty(0 * q, "uniform") == 0
    for k in range(1, 5):
        model.hidden = z.roll(k, 2).flatten(1, 2)
        torch.testing.assert_close(a, model.penalty(q, f"share{k}"))
    print("Share checks passed")


def run(prefix, modes):
    from features14 import development

    d, y, m = load_forecasts()
    f, h, r, labels = development()
    np.testing.assert_array_equal(y, labels[: len(y)])
    t = targets(f, h, r)[0][: len(y), :, 1]
    change = np.isin(y, [0, 2])
    ten = change & (h[: len(y), -1, :, 5] > 0).all(1) & (t > 0).any(1)
    assert ten.sum() == 658 and change.sum() == 2450
    raw = {k: np.load(DEST / f"{prefix}-{k}.npy") for k in modes}
    assert all(a.shape == (6, len(y)) and ((a >= 0) & (a <= 1)).all() for a in raw.values())
    baseline, cache, stem, null = (
        ("pair", "pair0", "lag", "pooled") if prefix == "lagshare" else ("sign", "sign", "share", "uniform")
    )
    np.testing.assert_allclose(raw[baseline], np.load(DEST / f"proxyroles-{cache}.npy"), rtol=0, atol=1e-6)
    pd.testing.assert_frame_equal(
        pd.read_csv(DEST / f"{prefix}_coverage.csv"), pd.read_csv(DEST / "proxyroles_coverage.csv")
    )
    prior = m["candidate"]
    base = update(construct(prior)["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    rows = []
    for block, s in [("first", slice(3)), ("second", slice(3, 6)), ("six", slice(6))]:
        pred = {
            k: offset(0.75 * prior["direction"][:, 1].astype(float) + 0.25 * a[s].mean(0), 0.15) for k, a in raw.items()
        }
        groups = [("ten", ten), ("all", change)]
        if prefix == "lagshare":
            recent = (np.diff(h[: len(y), 6:, :, 5].astype(float), axis=1) < 0).any((1, 2))
            groups.extend([("recent", ten & recent), ("stable", ten & ~recent)])
        for group, mask in groups:
            w = weights(d[mask])
            loss = {k: (p[mask] - (y[mask] == 2)) ** 2 for k, p in pred.items()}
            pairs = [(baseline, k) for k in modes if k != baseline]
            if prefix in ("shareloss", "lagshare", "subsethead"):
                loss["rotated"] = np.mean([loss[f"{stem}{i}"] for i in range(1, 5)], axis=0)
                pairs.extend([("rotated", stem + "0"), (null, stem + "0")])
            for ref, key in pairs:
                by = pd.Series(w * (loss[ref] - loss[key])).groupby(d.series.to_numpy()[mask]).sum().to_numpy()
                assert len(by) == d[mask].series.nunique() and len(by) > 1
                lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, len(by))).sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        block=block,
                        group=group,
                        control=ref,
                        recipe=key,
                        baseline=w @ loss[ref],
                        brier=w @ loss[key],
                        gain=by.sum(),
                        lower=lo,
                        upper=hi,
                        improved=(by > 0).sum(),
                    )
                )
    table = pd.DataFrame(rows)
    if prefix == "lagshare":
        table["windows"] = table.group.map({name: mask.sum() for name, mask in groups})
        table["series"] = table.group.map({name: d[mask].series.nunique() for name, mask in groups})
    assert block == "six"
    endpoints = {}
    for k, p in pred.items():
        out = base.copy()
        out[:, [0, 2]] = base[:, [0, 2]].sum(1, keepdims=True) * np.column_stack([1 - p, p])
        np.testing.assert_allclose(out.sum(1), 1, atol=1e-6)
        endpoints[k] = out
    end = pd.concat(
        [
            summary(d, y, {**prior, "endpoint": endpoints[baseline]}, v).assign(recipe=k)
            for k, v in endpoints.items()
            if k != baseline
        ]
    )
    print(table.query("block=='six'").round(6).to_string(index=False))
    print(end[["recipe", "control", "candidate", "gain", "lower", "upper"]].round(6).to_string(index=False))
    table.to_csv(DEST / f"{prefix}_direction.csv", index=False)
    end.to_csv(DEST / f"{prefix}_endpoint.csv", index=False)


if __name__ == "__main__":
    check()
    if "--timing" in sys.argv:
        from timingproxy15 import MODES as timing

        run("timingproxy", timing)
    elif "--lag" in sys.argv:
        from lagshare15 import MODES as lag

        run("lagshare", lag)
    elif "--subset" in sys.argv:
        from subsethead15 import MODES as subset

        run("subsethead", subset)
    elif "--test" not in sys.argv:
        run("shareloss", MODES)
