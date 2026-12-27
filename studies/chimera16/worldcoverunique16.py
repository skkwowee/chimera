"""One clear turn target or none per teammate. Development only."""

import numpy as np
from worldbroad16 import compare, fit
from worldcoverturn16 import main as run


def unique(
    rows,
    audit,
    split,
    meta,
    g,
    mask,
    w,
    fold,
    r,
    a,
    b,
    base,
    own,
    threat,
    wrong,
    start,
    end,
    live,
    y,
    row,
    p,
    q,
    role,
    current,
    future,
    tick,
):
    margin, separation = bearings_at_turn(row, p, q, role, current, future, r, a, b, end)
    return evaluate(rows, audit, split, meta, g, mask, w, fold, r, a, base, own, threat, wrong, y, margin, separation)


def bearings_at_turn(row, p, q, role, current, future, r, a, b, end):
    # Include even already-aligned alternatives in the endpoint margin.
    other = role[:, 2] & ~role[:, 0]
    k, i, j = row[other], p[other], q[other]
    gap = current[k, j, :3] - current[k, i, :3]
    gap[:, 2] -= 19
    direction = gap / np.linalg.norm(gap, axis=1).clip(1)[:, None]
    yaw, pitch = np.deg2rad(future[k, i, 3:5]).T
    view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    angle = np.rad2deg(np.arccos((view * direction).sum(1).clip(-1, 1)))
    grid = np.full((len(current), 10, 10), np.inf)
    grid[k, i, j] = angle
    near = grid[r, a].copy()
    near[np.arange(len(r)), b] = np.inf
    margin = near.min(1) - end
    # Geometric separation is available before the turn.
    bearings = np.zeros((len(current), 10, 10, 3))
    bearings[k, i, j] = direction
    cos = (bearings[r, a] * bearings[r, a, b, None, :]).sum(2)
    cos[~np.isfinite(near)] = -1
    separation = np.rad2deg(np.arccos(cos.max(1).clip(-1, 1)))
    return margin, separation


def evaluate(rows, audit, split, meta, g, mask, w, fold, r, a, base, own, threat, wrong, y, margin, separation):
    key, first, h = np.unique(10 * r + a, return_index=True, return_inverse=True)
    order = np.argsort(h, kind="stable")
    u = r[first]
    n = np.bincount(u, minlength=len(g))
    weights = w[:, u] / n[u]
    assert not weights[fold[u[mask[u]]], np.flatnonzero(mask[u])].any()

    def group(v):
        return np.bincount(h, v, minlength=len(key))

    old = group(y)
    base = np.c_[base, separation / 180, np.exp(-separation / 10), np.bincount(h)[h]]
    for minimum in [5, 15]:
        hit = y & (margin >= minimum)
        event = group(hit)
        assert (event <= 1).all()
        losses = {}

        def model(name, mat, hit=hit, event=event, losses=losses, minimum=minimum):
            co = fit(mat[order], hit[order], h[order], weights, True, pen=30)
            odds = np.exp((mat * co[fold[r]]).sum(1))
            prob = odds / (1 + group(odds)[h])
            mass = group(prob)
            assert (mass <= 1).all()
            score = group((prob - hit) ** 2) + (mass - event) ** 2

            def avg(x):
                return np.bincount(u, x, minlength=len(g)) / n.clip(1)

            losses[name] = np.c_[avg(score), avg((mass - event) ** 2)]
            use = mask[u]
            new = mask[r] & (threat[:, 2] > 0)
            audit.append(
                dict(
                    split=split,
                    model=name,
                    margin=minimum,
                    players=use.sum(),
                    pair_hits=old[use].sum(),
                    turned=(old[use] > 0).sum(),
                    multiple=(old[use] > 1).sum(),
                    unique_hits=event[use].sum(),
                    expected=mass[use].sum(),
                    new_pairs=new.sum(),
                    new_hits=hit[new].sum(),
                    new_expected=prob[new].sum(),
                )
            )

        model("geometry", base)
        model("own", np.c_[base, own])
        model("threat", np.c_[base, own, threat])
        model("wrong", np.c_[base, own, wrong])
        tests = [("own", "geometry"), ("threat", "own"), ("threat", "wrong"), ("threat", "geometry")]
        compare(rows, meta, g, mask & (n > 0), 16, "margin" + str(minimum), split, losses, tests, ["target", "any"])
        print(split, minimum, audit[-1], flush=True)


if __name__ == "__main__":
    run(unique, "worldcoverunique16")
