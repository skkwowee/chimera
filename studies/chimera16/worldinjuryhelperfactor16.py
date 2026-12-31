"""Forecast immediate trades by living teammate from initial injury. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldinjurycrosstrade16 import OUT, data, evaluate, fit, linked
from worldutilityid16 import degrees, rotate
from worldutilityid16 import fit as joint


def run(d, bank, hits, z, ix, a, b, t, log, x, prev, clear, helper, cues, *, clock=None):
    deaths, _, trade, actor = linked(d, hits, z, ix, a, b, t, log)
    both = deaths == 3
    n = len(d)
    r = np.arange(n)
    assert helper[trade, actor[trade]].all()
    u, i = np.where(helper)
    j = a[u]
    k = b[u]
    perm = rotate(helper)
    aim = np.exp(-degrees(x) / 16)
    near = np.exp(-np.linalg.norm(x[u, i, :3] - x[u, j, :3], axis=1) / 600)
    spacing = np.exp(-np.linalg.norm(x[u, i, :3] - x[u, k, :3], axis=1) / 450)
    ready = (x[u, i, 8] > 0) & (x[u, i, 9] == 0)
    line = clear[u, i, j]
    face = aim[u, i, j]
    old = np.linalg.norm(prev[u, i, :3] - prev[u, j, :3], axis=1)
    closing = ((old - np.linalg.norm(x[u, i, :3] - x[u, j, :3], axis=1)) / 35).clip(-1, 1)
    common = np.c_[
        np.ones(len(u)), x[u, k, 5] / 100, x[u, j, 5] / 100, x[u, i, 5] / 100, helper[u].sum(1) / 4, near, spacing
    ]
    sight = np.c_[common, line, ready, face, face * line, face * line * ready, clear[u, j, i] * aim[u, j, i], closing]
    full = np.c_[sight, cues[u, i]]
    multi = trade & (helper.sum(1) > 1)
    print("multi", multi.sum())
    if clock is not None:
        clock = clock(d, z, ix, a, b, t, log, hits, trade)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    names = d.pair.str.split("|", regex=False)
    rows = []
    calls = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not np.isin(ids[te], ids[tr]).any()
            masks.append((tr, te))
        train, test = map(np.stack, zip(*masks, strict=True))
        assert (test.sum(0) == 1).all()
        print(split, len(masks), flush=True)

        def weights(group, masks=masks):
            return [(tr * group * wt / wt[tr & group].mean(), te) for tr, te in masks]

        if clock is not None:
            p = clock(bank, full, u, i, actor, weights, masks, ids, wt)
        else:
            selected = weights(both)
            allrows = weights(np.ones(n, bool))
            pb = fit(bank["choice"], both, None, ids, masks=masks, sample_weight=wt)
            conditional = joint(full, u, i, actor, selected)[:, :10]
            p = dict(direct=joint(full, u, i, actor, allrows)[:, :10], factor=conditional * pb[:, None])
            for name, features in [("spacing", common), ("sight", sight), ("wrong", np.c_[sight, cues[u, perm[u, i]]])]:
                p["direct_" + name] = joint(features, u, i, actor, allrows)[:, :10]
                p[name] = joint(features, u, i, actor, selected)[:, :10] * pb[:, None]
            for tag, angles in [("prior", prev[:, :, 3:5]), ("swap", x[r[:, None], perm, 3:5])]:
                rotated = x.copy()
                rotated[:, :, 3:5] = angles
                f = np.exp(-degrees(rotated)[u, i, j] / 16)
                controls = full.copy()
                controls[:, common.shape[1] + 2 : common.shape[1] + 5] = np.c_[f, f * line, f * line * ready]
                p["direct_" + tag] = joint(controls, u, i, actor, allrows)[:, :10]
            p["peer"] = p["factor"][r[:, None], perm]
            # rotate() fills inactive slots too. Only keep living eligible teammates.
            p["peer"] *= helper
            np.testing.assert_allclose(p["factor"].sum(1), p["peer"].sum(1))
        for v in p.values():
            assert (v >= 0).all() and (v.sum(1) <= 1.000001).all() and not v[~helper].any()
        y = np.eye(11)[actor, :10]
        for task in ("trade", "identity"):
            group = multi if task == "identity" else np.ones(n, bool)
            w = wt * group
            totals = np.bincount(ids, weights=w)
            losses = {}
            top = {}
            for name, v in p.items():
                mass = v.sum(1)
                if task == "identity":
                    prob = v / mass.clip(1e-30)[:, None]
                    losses[name] = ((prob - y) ** 2).sum(1)
                    top[name] = int((v.argmax(1)[multi] == actor[multi]).sum())
                else:
                    losses[name] = (mass - trade) ** 2
                    if clock is None and name not in ("factor", "direct"):
                        continue
                    for cut in (0.05, 0.1, 0.2, 0.4):
                        eligible = np.flatnonzero(mass >= cut)
                        order = eligible[np.lexsort((-mass[eligible], t[eligible], rounds[eligible]))]
                        take = order[np.unique(rounds[order], return_index=True)[1]]
                        good = take[trade[take]]
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                cut=cut,
                                calls=len(take),
                                correct=len(good),
                                false=len(take) - len(good),
                                expected=mass[take].sum(),
                                actor_correct=(v[good].argmax(1) == actor[good]).sum(),
                                positive_rounds=len(np.unique(rounds[trade])),
                                first_s=np.median(hits["injured_death"][good]) / 64 if len(good) else None,
                                first_quarter=(hits["injured_death"][good] >= 16).sum(),
                                delay_s=np.median(hits["shooter_death"][good] - hits["injured_death"][good]) / 64
                                if len(good)
                                else None,
                                trade_s=np.median(hits["shooter_death"][good]) / 64 if len(good) else None,
                            )
                        )
            for ref in losses:
                if clock is not None and ref == "timed":
                    continue
                if (clock is None and ref == "factor") or (ref == "peer" and task == "trade"):
                    continue
                model = "direct" if ref.startswith("direct_") else "factor"
                if clock is not None:
                    model = "timed"
                diff = losses[model] - losses[ref]
                sums = np.bincount(ids, weights=w * diff)
                low, high = np.quantile(sums[sample].sum(1) / totals[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        n=group.sum(),
                        model=model,
                        ref=ref,
                        brier=w @ losses[model] / w.sum(),
                        reference=w @ losses[ref] / w.sum(),
                        delta=w @ diff / w.sum(),
                        low=low,
                        high=high,
                        correct=top.get(model),
                        other_correct=top.get(ref),
                    )
                )
    prefix = "worldinjuryhelperfactor16" if clock is None else "worldinjurykillclock16"
    for tag, values in dict(scores=rows, calls=calls).items():
        if clock is None and tag == "calls":
            values = [{k: v for k, v in row.items() if k not in ("first_quarter", "delay_s")} for row in values]
        pd.DataFrame(values).to_csv(OUT / f"{prefix}_{tag}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=run, with_log="helpers"))
