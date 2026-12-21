"""Update an out-of-series plant prior with observed changes, using log odds.
Use a fixed unit coefficient on the initial log odds. Train with series-
cross-fitted priors. Repeated landmarks are equally weighted, with a
separate audit of rounds without a casualty or lost HP since plant.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from scipy.optimize import minimize
from scipy.special import expit, logit


def design():
    with np.load(OUT / "fusepulse-local.npz") as z:
        r, tick, age, x, live, goal, line, route, wall, smoke, angle, cue = [
            z[k] for k in ("r", "tick", "age", "x", "live", "bomb", "line", "route", "wall", "smoke", "angle", "cues")
        ]
    with np.load(OUT / "fusefield-local.npz") as z:
        j = np.searchsorted(z["r"], r)
        np.testing.assert_array_equal(z["r"][j], r)
        np.testing.assert_array_equal(z["tick"][j] + 64 * age, tick)
        start = z["x"][j, -1]
        initial = z["route"][j, -1]
    i = np.arange(len(r))[:, None]
    now = x[:, -1]
    old = start[:, :, 5] > 0
    assert not (live & ~old).any()
    same = (live == old).all(1)
    clean = (now[:, :, 5] == start[:, :, 5]).all(1)
    assert not (clean & ~same).any()

    def sums(v):
        return v.reshape(-1, 2, 5).sum(2)

    def change(a, b):
        return sums(a * old) - sums(b * live)

    actors = sums(live)
    shift = change(np.ones_like(live), np.ones_like(live))
    bleed = change(start[:, :, 5], now[:, :, 5]) / 100
    # Negative slack is retained. Budget is a soft feature, not a deterministic veto.
    distance = route[:, -1]
    remaining = 40 - age
    kit = live & (now[:, :, 15] > 0)
    defusing = live & (now[:, :, 12] > 0)
    on = defusing.any(1)
    clock = np.c_[age / 10, (age - 15).clip(min=0) / 10]
    score = np.c_[clock, shift, bleed, shift[:, 0] - shift[:, 1], bleed[:, 0] - bleed[:, 1], on]
    d = distance[:, 5:]
    current = live[:, 5:]
    budget = remaining[:, None] - 10 + 5 * kit[:, 5:] - d / 220
    reach = np.where(current, budget, -np.inf).max(1)
    active = np.where(current, np.exp(-d / 950), 0)
    place = np.c_[score, reach.clip(max=8), active.max(1), active.sum(1) / actors[:, 1]]
    goal_now = np.exp(-distance / 900)
    origin = np.exp(-initial / 900)
    advance = (goal_now - origin) * live
    net = sums(advance)
    gain = np.c_[score, net, advance[:, 5:].max(1)]
    # Compare how well current CT positions explain outcomes against
    # changes from those same players' starting positions.
    action = np.c_[place, net, advance[:, 5:].max(1)]
    peer = rotate(live)

    def motion(j, k, index):
        vec = (x[:, k, :, :3] - x[:, j, :, :3])[i, index]
        # Project one second of recent motion. Use the current position
        # and current route in each control, including the time shift.
        lead = np.linalg.norm(now[:, :, :3] + 2 * vec - goal[:, None], axis=2)
        delta = (line[:, -1] - lead).clip(-250, 250) / 250
        approach = (delta * live)[:, 5:]
        stay = np.exp(-d / 1000)
        rush = (approach * stay).max(1)
        retreat = (approach * stay).min(1)
        return np.c_[sums(live * delta), rush, retreat, (approach > 0.15).sum(1) / actors[:, 1]]

    idx = np.broadcast_to(np.arange(10), live.shape)
    movement = motion(2, 4, idx)
    full = np.c_[action, movement]
    rivals = (np.arange(10)[:, None] // 5 != np.arange(10) // 5) & live[:, :, None] & live[:, None, :]
    visible = rivals & wall & ~smoke
    aim = visible * np.exp(-angle / 18)
    edge = aim.max(2).reshape(-1, 2, 5).max(2)
    activity = sums((cue[:, -2:, :, 0].sum(1) > 0) & live)
    view = np.c_[full, edge, activity, sums((now[:, :, 14] > 0) & live)]
    return (
        r,
        tick,
        age,
        j,
        same,
        clean,
        dict(
            clock=clock,
            score=score,
            place=place,
            gain=gain,
            action=action,
            move=full,
            wrong=np.c_[action, motion(2, 4, peer)],
            older=np.c_[action, motion(1, 2, idx)],
            view=view,
        ),
    )


def fit(x, y, prior, a, b, penalty=25, weight=None):
    # RMS scaling leaves zero changes at zero. No free intercept.
    scale = np.sqrt(np.mean(x[a] ** 2, axis=0)).clip(min=0.01)
    z = x[a] / scale
    offset = logit(prior[a].clip(1e-6, 1 - 1e-6))
    w = 1 if weight is None else weight[a]

    def loss(beta):
        t = offset + z @ beta
        val = ((np.logaddexp(0, t) - y[a] * t) * w).sum() + 0.5 * penalty * (beta @ beta)
        return val, z.T @ ((expit(t) - y[a]) * w) + penalty * beta

    model = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    assert model.success, model.message
    return expit(logit(prior[b].clip(1e-6, 1 - 1e-6)) + (x[b] / scale) @ model.x)


def outer(split, r, j):
    with np.load(OUT / f"fuseprior-{split}-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"][j])
        for a, b, p in zip(z["train"], z["test"], z["prior"], strict=True):
            if b[j].any():
                yield a[j], b[j], p[j]


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, age, j, same, clean, forms = design()
    y = 1 - d.win.to_numpy()[r]
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        saved = {k: np.full(len(r), np.nan) for k in [*forms, "plant", "no_loss", "strong", "weak"]}
        for a, b, p in outer(split, r, j):
            assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
            assert np.isnan(saved["plant"][b]).all()
            saved["plant"][b] = p[b]
            for key, x in forms.items():
                saved[key][b] = fit(x, y, p, a, b)
            saved["no_loss"][b] = fit(forms["move"], y, p, a & clean, b)
            for key, k in (("strong", 100), ("weak", 5)):
                saved[key][b] = fit(forms["move"], y, p, a, b, k)
        pred = {k: v[use] for k, v in saved.items()}
        with np.load(OUT / f"fuseflow-{split}-local.npz") as z:
            np.testing.assert_array_equal((idx, tick[use]), (z["r"], z["tick"]))
            pred["flow"] = z["blend"]
        assert all(np.isfinite(v).all() for v in pred.values())
        np.savez_compressed(OUT / f"fuseoffset-{split}-local.npz", r=idx, tick=tick[use], **pred)
        for scope, m in dict(
            all=r >= 0, same=same, clean=clean, early=clean & (age <= 5), later=clean & (age >= 10), changed=~same
        ).items():
            sel = m[use]
            truth = y[use][sel]
            diff = setup(d, idx[sel])
            loss = {k: (v[sel] - truth) ** 2 for k, v in pred.items()}
            for k, v in pred.items():
                if k == "no_loss" and not np.all(clean[use][sel]):
                    continue
                row = dict(
                    split=split,
                    scope=scope,
                    model=k,
                    n=len(truth),
                    rounds=len(np.unique(idx[sel])),
                    rate=truth.mean(),
                    forecast=v[sel].mean(),
                    brier=loss[k].mean(),
                )
                for ref in ("plant", "clock", "score", "place", "action", "wrong", "older", "flow"):
                    row.update({ref + "_" + name: z for name, z in diff(loss[ref] - loss[k]).items()})
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fuseoffset.csv", index=False)
    print(
        out.query("scope in ('all','clean') and model in ('place','move')")[
            [
                "split",
                "scope",
                "model",
                "rate",
                "brier",
                "plant_gain",
                "plant_low",
                "plant_high",
                "score_gain",
                "score_low",
                "score_high",
                "flow_gain",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
