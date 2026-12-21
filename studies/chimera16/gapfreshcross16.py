"""Do multiple angles and supporting fire predict the next responder?

At a strict window-opening kill tick, consider live opponents separated
by at least one clear map ray. Ready means positive ammo and no reload.
Neither means a player actually sees, fires or coordinates. For each role,
keep the exact marginal weight per actor and target, then replace each
edge by the outer product of these totals divided by the role's mass.
The result may pass through walls. This diagnostic tests whether pairing
adds information to those margins. Separately rotate teammate angles while
keeping every position and role fixed. Equal events in development only.
"""

import numpy as np
import pandas as pd
from gapfresh16 import OUT, degrees, development, fresh, load_forecasts, predict, roles, rotate, setup, timeline


def independent(weight, masks):
    out = np.zeros_like(weight, dtype=float)
    for mask in masks:
        edge = weight * mask
        row = edge.sum(2, keepdims=True)
        col = edge.sum(1, keepdims=True)
        mass = row.sum(1, keepdims=True)
        broken = row * col / np.where(mass > 0, mass, 1)
        np.testing.assert_allclose(broken.sum(1, keepdims=True), col, atol=1e-8)
        np.testing.assert_allclose(broken.sum(2, keepdims=True), row, atol=1e-8)
        out += broken
    return out


def network(x, wall, masks, orientation):
    pose = x.copy()
    pose[:, :, 3:5] = orientation
    aim = np.exp(-degrees(pose).astype(float) / 15)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    clear = (wall & ready[:, :, None]).astype(float)
    weight = clear * aim
    broken = independent(weight, masks)
    rays = independent(clear, masks)
    pos = x[:, :, :3]
    delta = pos[:, :, None] - pos[:, None]
    unit = delta / np.linalg.norm(delta, axis=3, keepdims=True).clip(min=1)

    # Facing vectors from target j to shooters i,k. Split for a pair is
    # (1-cos(angle))/2. Weighted sum over distinct shooter pairs can be
    # computed without enumerating triples by squaring the resultant.
    def angles(edge):
        mass = edge.sum(1)
        pairs = ((mass**2) - (edge**2).sum(1)).clip(min=0) / 2
        vec = (unit * edge[:, :, :, None]).sum(1)
        wide = ((mass**2) - (vec**2).sum(2)).clip(min=0) / 4
        wide = np.minimum(wide, pairs)
        return pairs, wide

    def by_target(z):
        return np.column_stack([(z * mask).sum(1) for mask in teams])

    # Victims divided into opener, opener's allies, other side.
    teams = [masks[k].any(2) for k in (0, 1, 2)]
    threat = clear.sum(1)
    paired, _ = angles(weight)
    counts = np.c_[by_target(threat), by_target(threat >= 2), by_target(weight.sum(1)), by_target(paired)]

    def links(w, c):
        _, wide = angles(w)
        _, spaced = angles(c)
        # If i aims at j, can j return it? Can a different teammate
        # of j cover the same shooter i? Both combine directed edges.
        reply = w.transpose(0, 2, 1)
        mutual = (w * reply).sum(1)
        help_mass = (w * (w.sum(1)[:, :, None] - reply)).sum(1)
        return np.c_[by_target(wide), by_target(spaced), by_target(mutual), by_target(help_mass)]

    return counts, links(weight, clear), links(broken, rays), threat


def context(frames, walls, masks):
    """Compact endpoint variation. At fixed opening-time survivor IDs,
    pool each pair's best aim-weighted line in the preceding half second.
    Per-role total pressure compares with role peaks. The extra term
    measures threats from players who face aligned supporting opponents.
    No claim of simultaneous contact in the multi-frame lookback.
    """
    cover = np.logical_or.reduce(masks)
    values = []
    for pose, ray in zip(frames.transpose(1, 0, 2, 3), walls.transpose(1, 0, 2, 3), strict=True):
        align = np.exp(-degrees(pose).astype(float) / 15)
        ready = (pose[:, :, 8] > 0) & (pose[:, :, 9] == 0)
        values.append(align * (ray & cover & ready[:, :, None]))

    def blocks(edge):
        def by_role(matrix):
            return np.column_stack([(matrix * m).sum((1, 2)) for m in masks])

        def support(w):
            ally_pressure = (w.sum(1)[:, :, None] - w.transpose(0, 2, 1)).clip(min=0)
            return by_role(w * np.minimum(1, ally_pressure))

        return by_role(edge), support(edge), support(independent(edge, masks))

    return blocks(values[-1]), blocks(np.maximum.reduce(values))


def design(d, h, t, r):
    bank, allowed = fresh(d, h, t, r)
    with np.load(OUT / "gaplivecache-local.npz") as a, np.load(OUT / "gapliveview-local.npz") as b:
        np.testing.assert_array_equal(a["r"], r)
        np.testing.assert_array_equal(b["r"], r)
        cols = np.flatnonzero((a["lags"] <= 32) & (a["lags"] % 8 == 0))
        np.testing.assert_array_equal(a["lags"][cols], [32, 24, 16, 8, 0])
        frames = a["x"][:, cols]
        x = frames[:, -1]
        walls = b["wall"][:, -5:]
        wall = b["wall"][:, -1]
        possible = b["possible"][:, -1]
    live = x[:, :, 5] > 0
    masks = roles(live, t["killer"][r])
    assert not (wall & ~np.logical_or.reduce(masks)).any()
    orient = x[:, :, 3:5]
    count, actual, broken, exposed = network(x, wall, masks, orient)
    wrong = network(x, wall, masks, orient[np.arange(len(x))[:, None], rotate(live)])[1]
    vc, va, vb, sighted = network(x, possible, masks, orient)

    (weight, guarded, shuffled), (past, guarded_past, shuffled_past) = context(frames, walls, masks)
    base = bank["walls"]
    forms = dict(
        history=bank["history"],
        walls=base,
        multiple=np.c_[base, count[:, 3:6]],
        mass=np.c_[base, weight],
        guarded=np.c_[base, weight, guarded],
        shuffled=np.c_[base, weight, shuffled],
        recent=np.c_[base, weight, past],
        recent_guard=np.c_[base, weight, past, guarded_past],
        recent_shuffled=np.c_[base, weight, past, shuffled_past],
        counts=np.c_[base, count],
        actual=np.c_[base, count, actual],
        independent=np.c_[base, count, broken],
        wrong=np.c_[base, count, wrong],
        view_counts=np.c_[base, vc],
        view=np.c_[base, vc, va],
        view_independent=np.c_[base, vc, vb],
    )
    assert all(np.isfinite(v).all() for v in forms.values())

    # Separate potential exposure spanning at least 45 degrees from
    # lines approaching the same survivor within a narrower angle.
    def spread(v):
        ray = v & (x[:, :, 8] > 0)[:, :, None] & (x[:, :, 9] == 0)[:, :, None]
        result = np.zeros_like(live)
        for i in range(10):
            for j in range(i + 1, 10):
                rr, k = np.where(ray[:, i] & ray[:, j])
                delta = x[rr, k, :3]
                u = x[rr, i, :3] - delta
                w = x[rr, j, :3] - delta
                cosine = (u * w).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1)).clip(min=1)
                result[rr, k] |= cosine <= np.sqrt(0.5)
        return result

    return forms, allowed, exposed, sighted, spread(wall), spread(possible)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r = np.flatnonzero(t["killer"] >= 0)
    y = t["reply"][r]
    forms, allowed, exposure, visual, wide, visible_wide = design(d, h, t, r)
    multi = (exposure >= 2).any(1)
    seen = (visual >= 2).any(1)
    rows = []
    for split in ("teams", "maps", "extra"):
        test, pred = predict(d, n, r, y, forms, allowed, split)
        idx = r[test]
        with np.load(OUT / f"gapfresh-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            np.testing.assert_allclose(pred["walls"], z["walls"], atol=1e-7)
        np.savez_compressed(OUT / f"gapfreshcross-{split}-local.npz", r=idx, **pred)
        truth = np.eye(5)[y[test]]
        for kind, threat, expanded in [("wall", exposure, wide), ("view", visual, visible_wide)]:
            for group, subjects in [("multi", threat >= 2), ("wide", expanded), ("narrow", (threat >= 2) & ~expanded)]:
                sel = subjects[test].any(1)
                if not sel.any():
                    continue
                victim = t["second_victim"][idx]
                responded = victim >= 0
                same_side = victim[:, None] // 5 == np.arange(10) // 5
                live = h[idx, -1, :, 5] > 0
                live[np.arange(len(idx)), t["victim"][idx]] = False
                candidates = same_side & live
                chance = (subjects[test] & candidates).sum(1) / candidates.sum(1).clip(min=1)
                assert (chance <= 1).all()
                hit = responded & subjects[test][np.arange(len(idx)), victim]
                rows.append(
                    dict(
                        split=split,
                        scope=kind + "_" + group,
                        task="exposure",
                        model="walls",
                        ref="uniform_same_side",
                        n=sel.sum(),
                        subjects=subjects[test].sum(),
                        events=responded[sel].sum(),
                        observed=responded[sel].mean(),
                        forecast=(1 - pred["walls"][sel, 0]).mean(),
                        exposed_died=hit[sel].sum(),
                        expected_same_side=chance[sel].sum(),
                    )
                )

        for scope, select in dict(all=np.ones(len(idx), bool), multi=multi[test], possible=seen[test]).items():
            if not select.any():
                continue
            diff = setup(d, idx[select])
            for task, col in dict(
                joint=slice(None), none=slice(0, 1), follow=slice(1, 3), trade=slice(3, 4), other=slice(4, 5)
            ).items():
                loss = {k: ((v[select, col] - truth[select, col]) ** 2).sum(1) for k, v in pred.items()}
                for model, ref in [
                    ("multiple", "walls"),
                    ("mass", "walls"),
                    ("guarded", "mass"),
                    ("guarded", "shuffled"),
                    ("recent", "walls"),
                    ("recent", "mass"),
                    ("recent_guard", "recent"),
                    ("recent_guard", "recent_shuffled"),
                    ("counts", "walls"),
                    ("actual", "walls"),
                    ("actual", "counts"),
                    ("actual", "independent"),
                    ("actual", "wrong"),
                    ("view_counts", "walls"),
                    ("view", "walls"),
                    ("view", "view_counts"),
                    ("view", "view_independent"),
                ]:
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            model=model,
                            ref=ref,
                            n=select.sum(),
                            events=truth[select, col].sum(),
                            observed=truth[select, col].sum(1).mean(),
                            forecast=pred[model][select, col].sum(1).mean(),
                            brier=loss[model].mean(),
                            **diff(loss[ref] - loss[model]),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapfreshcross.csv", index=False)
    print(out.query("task=='exposure' and split!='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
