"""Half-second historical audit of projectray16 movement in development.

Forecast the archived cutoff from t-0.5 s using only t-1 and t-0.5 poses.
No separate forecast rows are spaced half a second apart. Cutoff_quiet
matches the later quiet cohort and thus selects on response-interval fire.
Anchor_quiet uses eligibility at projection time. Both score survivors
only. Same-side separation uses 3D torso gaps. Cross-side rays are static
eye-to-torso segments, not estimates of perception. Errors pool players
or pairs, with series resampling for the difference from holding.
"""

import numpy as np
import pandas as pd
from forkangle16 import Angles
from history16 import OUT, development, load_forecasts
from sight16 import clear


def points(x):
    eye = x[:, :, :3].copy()
    body = eye.copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    body[:, :, 2] += 45 - 14 * x[:, :, 11]
    return eye, body


def main():
    d = load_forecasts()[0]
    n = len(d)
    assert not d.groupby(["series", "demo", "round"]).seconds.diff().eq(0.5).any()
    h = development()[1][:n]
    counts = np.load(OUT / "fireclock-local.npz")["counts"][:n]
    scopes = {}
    for name, t in (("cutoff_quiet", -1), ("anchor_quiet", -2)):
        no_fire = ~counts[:, t].any(1)
        enough = ((h[:, t, :, 5] > 0).reshape(n, 2, 5).sum(2) >= 2).all(1)
        scopes[name] = no_fire & enough
    assert scopes["cutoff_quiet"].sum() == 8854
    ix = np.flatnonzero(scopes["anchor_quiet"] | scopes["cutoff_quiet"])
    f = d.iloc[ix].reset_index(drop=True)
    x = h[ix, -2]
    eye, body = points(x)
    _, actual = points(h[ix, -1])
    live = h[ix, -1, :, 5] > 0
    assert (x[:, :, 5][live] > 0).all()
    step = x[:, :, :3] - h[ix, -3, :, :3]
    step[:, :, 2] = 0
    length = np.linalg.norm(step, axis=2)
    step *= np.minimum(1, 125 / length.clip(min=1))[:, :, None]
    slots = np.arange(10)
    cross = slots[:, None] // 5 != slots // 5
    valid = live[:, :, None] & live[:, None, :]
    r, i, j = np.where(valid & cross)
    a, b, c = np.where(valid & np.triu(~cross, 1))
    sight = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    previous = sight[ix[r], -2, i, j, 0]
    target = sight[ix[r], -1, i, j, 0]
    series = f.series.to_numpy()
    rows = []
    errors = {}

    def audit(name, model, ind, loss, valid_rows):
        if model == "hold":
            errors[name] = loss
        for scope, mask in scopes.items():
            take = mask[ix[ind]] & valid_rows
            err = loss[take]
            delta = errors[name][take] - err
            by = pd.Series(delta).groupby(series[ind[take]]).agg(["sum", "size"]).to_numpy()
            draw = np.random.default_rng(16).integers(0, len(by), size=(3000, len(by)))
            num, den = by[draw].sum(1).T
            lo, hi = np.quantile(num / den, [0.025, 0.975])
            rows.append(
                dict(
                    scope=scope,
                    model=model,
                    metric=name,
                    eligible=mask.sum(),
                    windows=np.unique(ind[take]).size,
                    observations=len(err),
                    mean_error=err.mean(),
                    median_error=np.median(err),
                    gain_vs_hold=delta.mean(),
                    lower=lo,
                    upper=hi,
                    series=len(by),
                    positive_series=(by[:, 0] > 0).sum(),
                )
            )

    shifts = {"hold": np.zeros_like(step), "forward": step.copy(), "reverse": -step}
    rays = {k: np.zeros(len(r), bool) for k in shifts}
    for name, g in f.groupby("map").indices.items():
        mesh = Angles(name, None)
        ids = np.where(np.isin(r, g))[0]
        for model, shift in shifts.items():
            if model != "hold":
                use = (length[g] > 0) & (x[g, :, 5] > 0)
                for point in (eye, body):
                    p = point[g][use]
                    use[use] = clear(mesh.scene, p, p + shift[g][use])
                shift[g] *= use[:, :, None]
            ri = (r[ids], i[ids])
            rj = (r[ids], j[ids])
            rays[model][ids] = clear(mesh.scene, eye[ri] + shift[ri], body[rj] + shift[rj])
        del mesh
    np.testing.assert_array_equal(rays["hold"], previous)
    u, v = np.where(live)
    actual_gap = np.linalg.norm(actual[a, b] - actual[a, c], axis=1)
    for model, shift in shifts.items():
        pred = body + shift
        err = np.linalg.norm(pred[u, v] - actual[u, v], axis=1)
        audit("torso", model, u, err, live[u, v])
        audit("torso_moving", model, u, err, length[u, v] > 25)
        gap = np.linalg.norm(pred[a, b] - pred[a, c], axis=1)
        audit("ally_gap", model, a, abs(gap - actual_gap), valid[a, b, c])
        miss = (rays[model] != target).astype(float)
        audit("ray_error", model, r, miss, valid[r, i, j])
        audit("missed_opening", model, r, miss, ~previous & target)
        audit("false_opening", model, r, miss, ~previous & ~target)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gappose.csv", index=False)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
