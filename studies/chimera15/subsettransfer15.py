"""Transfer full-roster assignment models to smaller rosters without retraining on them."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from onechange15 import inputs
from reconcile15 import reconcile
from sixscene15 import update
from subsetcontext15 import blocks
from subsetmass15 import allocate, counts, fit
from swing15 import DEST, load_forecasts, partition, weights
from transitions15 import targets


def rotate(v, live, k):
    a = v.reshape(-1, 5, v.shape[-1])
    mask = live.reshape(-1, 5)
    size = mask.sum(1, keepdims=True)
    assert (size > 0).all()
    order = np.argsort(~mask, axis=1, kind="stable")
    rank = mask.cumsum(1) - 1
    shift = np.where(size > 1, 1 + (k - 1) % np.maximum(1, size - 1), 0)
    index = np.take_along_axis(order, (rank - shift) % size, axis=1)
    out = np.where(mask[:, :, None], np.take_along_axis(a, index[:, :, None], axis=1), a)
    np.testing.assert_allclose(out.sum(1), a.sum(1))
    assert ((index != np.arange(5)) | ~mask | (size == 1)).all()
    return out.reshape(v.shape)


def main(mixed, ablate=False):
    assert not (mixed and ablate)
    from features14 import development

    dev, truth, models = load_forecasts()
    d, h, r, y = development()
    np.testing.assert_array_equal(y[: len(dev)], truth)
    t, link = targets(d, h, r)
    live = h[:, -1, :, 5] > 0
    full = live.all(1)
    idx = np.arange(len(dev))
    use = live[idx]
    assert use.reshape(-1, 2, 5).any(2).all()
    state, move = inputs(h, r)
    geo, extras = blocks(h.astype(float), r.astype(float), live)
    base = np.concatenate([state, move[:, :, ::4], geo], 2)
    hp = extras["health"]
    splits = []
    for fold in range(8):
        train, test = partition(d, fold)
        tr = train[link[train] >= 0]
        assert np.isin(link[tr], train).all()
        splits.append((tr, test))
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _, te in splits])), idx)
    endpoint = update(
        construct(models["candidate"])["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2)
    )
    team = endpoint[:, :3].astype(float)
    team /= team.sum(1, keepdims=True)
    players = np.mean(
        [np.load(DEST / f"{k}-players-strong.npy").astype(float) for k in ("permutation", "repeatpermutation")], 0
    )
    players /= players.sum(2, keepdims=True)
    ref, prior = reconcile(players, use, team)
    p = np.where(use, players[:, :, 0], np.exp(-500))
    odds, prob = counts(p, team, prior)
    np.testing.assert_allclose(allocate(odds, prob), np.where(use, ref[:, :, 0], 0), atol=1e-8)
    target = t[idx, :, 1]
    valid = link[idx] >= 0
    np.testing.assert_array_equal(target >= 0, use & valid[:, None])

    def loss(q):
        actual = np.eye(5)[target.clip(min=0)]

        def average(v):
            return (v * use).sum(1) / use.sum(1)

        return dict(
            status=average((q[:, :, 0] - (target == 0)) ** 2),
            player=average(((q - actual) ** 2).sum(2)),
            log=average(-np.log(np.clip((q * actual).sum(2), 1e-30, 1))),
        )

    results = {"reference": loss(ref)}
    modes = ["geometry", *(f"health{k}" for k in range(5))]
    if mixed:
        modes.extend(["transfer", "reduced_only"])
    omissions = {}
    if ablate:
        # State columns are resources, posture, side and four route features.
        assert state.shape[2] == 12
        omissions = {
            "state": state,
            "no_speed": np.concatenate([state, geo, hp], 2),
            "no_geometry": np.concatenate([state, move[:, :, ::4], hp], 2),
            "no_history": np.concatenate([state, geo], 2),
            "no_routes": np.concatenate([state[:, :, :8], move[:, :, ::4], geo, hp], 2),
            "no_posture": np.concatenate([state[:, :, :4], state[:, :, 7:], move[:, :, ::4], geo, hp], 2),
            "no_resources": np.concatenate([state[:, :, 4:], move[:, :, ::4], geo, hp], 2),
        }
        rich = np.concatenate([base, hp], 2)
        for j in range(4):
            omissions[f"no_route{j}"] = np.delete(rich, 8 + j, axis=2)
        for j in range(1, 5):
            for name, cols in [("route", slice(8, 12)), ("speed", slice(12, 15))]:
                alternative = rich.copy()
                alternative[:, :, cols] = rotate(rich[:, :, cols], live, j)
                omissions[f"{name}_swap{j}"] = alternative
        direct = rich.copy()
        xyz = h[:, -1, :, :3].astype(float)
        distance = np.linalg.norm(xyz[:, :, None] - xyz[:, None], axis=3) / 1500
        same = (np.arange(10)[:, None] // 5) == (np.arange(10)[None, :] // 5)
        for j, group in enumerate([same & ~np.eye(10, dtype=bool), ~same]):
            mask = group & live[:, None, :]
            direct[:, :, 8 + 2 * j] = np.where(mask, distance, 5).min(2).clip(max=3)
            direct[:, :, 9 + 2 * j] = (distance * mask).sum(2) / mask.sum(2).clip(min=1)
        omissions["direct"] = direct
        modes.extend(omissions)
    for key in modes:
        x = base
        if key in omissions:
            x = omissions[key]
        elif key != "geometry":
            z = hp if key in ("health0", "transfer", "reduced_only") else rotate(hp, live, int(key[-1]))
            x = np.concatenate([x, z], 2)
        out = np.full_like(odds, np.nan)
        for tr, te in splits:
            if not mixed or key == "transfer":
                tr = tr[full[tr]]
            elif key == "reduced_only":
                tr = tr[~full[tr]]
            out[te] = fit(x, t[:, :, 1] == 0, tr, te, live=live)
        out = np.where(use.reshape(-1, 2, 5), out, -500.0)
        assert np.isfinite(out).all() and np.abs(out[use.reshape(-1, 2, 5)]).max() < 200
        post = allocate(out, prob)
        np.testing.assert_allclose(post[~use], 0, atol=1e-10)
        q = ref.copy()
        q[:, :, 0] = np.where(use, 0.5 * (ref[:, :, 0] + post), ref[:, :, 0])
        q[:, :, 1:] *= ((1 - q[:, :, 0]) / (1 - ref[:, :, 0]).clip(min=1e-15))[:, :, None]
        q[~use] = ref[~use]
        np.testing.assert_allclose(q.sum(2)[use], 1, atol=1e-8)
        results[key] = loss(q)
    rows = []
    for group, mask in [("all", valid), ("full", valid & full[idx]), ("reduced", valid & ~full[idx])]:
        frame = dev.iloc[mask]
        w = weights(frame)
        for metric in results["reference"]:
            scores = {k: v[metric][mask] for k, v in results.items()}
            scores["rotated"] = np.mean([scores[f"health{i}"] for i in range(1, 5)], 0)
            if ablate:
                for name in ("speed", "route"):
                    scores[name + "_rotated"] = np.mean([scores[f"{name}_swap{i}"] for i in range(1, 5)], 0)
            for control in ["reference", "geometry", "rotated"] + (
                ["transfer", "reduced_only"]
                if mixed
                else list(omissions) + (["speed_rotated", "route_rotated"] if ablate else [])
            ):
                by = (
                    pd.Series(w * (scores[control] - scores["health0"]))
                    .groupby(frame.series.to_numpy())
                    .sum()
                    .to_numpy()
                )
                assert len(by) == 16
                lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        group=group,
                        metric=metric,
                        control=control,
                        windows=len(frame),
                        baseline=w @ scores[control],
                        value=w @ scores["health0"],
                        gain=by.sum(),
                        lower=lo,
                        upper=hi,
                        improved=(by > 0).sum(),
                    )
                )
    table = pd.DataFrame(rows)
    if mixed:
        check = table.query("control=='transfer'").set_index(["group", "metric"])
        old = pd.read_csv(DEST / "subsettransfer.csv").query("control=='reference'").set_index(["group", "metric"])
        np.testing.assert_allclose(check.baseline, old.loc[check.index].value, atol=1e-9, rtol=0)
    else:
        ref = (
            pd.read_csv(DEST / "subsetcontext.csv")
            .query("control=='reference' and recipe=='health0'")
            .set_index("metric")
        )
        check = table.query("group=='full' and control=='reference'").set_index("metric")
        np.testing.assert_allclose(check.value, ref.loc[check.index].value, atol=1e-9, rtol=0)
    if ablate:
        original = pd.read_csv(DEST / "subsettransfer.csv")
        pd.testing.assert_frame_equal(
            table[table.control.isin(["reference", "geometry", "rotated"])].reset_index(drop=True),
            original,
            atol=1e-10,
            rtol=0,
        )
        print(table.query("group=='all' and metric=='log'").round(7).to_string(index=False))
        table.to_csv(DEST / "subsetomit.csv", index=False)
        return
    print(table.query("group!='full'").round(7).to_string(index=False))
    table.to_csv(DEST / ("subsetmixed.csv" if mixed else "subsettransfer.csv"), index=False)


if __name__ == "__main__":
    main("--mixed" in sys.argv, "--ablate" in sys.argv)
