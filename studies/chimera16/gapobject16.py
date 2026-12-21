"""Do plant time and each survivor's access to the bomb change round odds?

Development only, as-of the sampled opening kill. Train direct and
hypothetical next-victim versions of the same models. Hold objective
time fixed under all hypothetical deaths. Defuse budget approximates a
fresh attempt after straight-line travel. A defuse may already be in
progress, obstacles and utilities can delay travel and kits can be picked
up. No scenario is hard-coded as a win. The plant point is planter XYZ.
"""

import numpy as np
import pandas as pd
from gapcornercheck16 import distribute
from gapcornerfit16 import aggregate
from gapcornerval16 import scenarios, values
from gapdouble16 import setup
from gapfresh16 import rotate
from gaplanehold16 import transfer
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts


def inputs(d, t, r):
    state, live = scenarios(r)
    with np.load(OUT / "gapbombclock-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        phase, age, xyz, dist, kit, defusing = [z[k] for k in ("planted", "age", "xyz", "dist", "kit", "defusing")]
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        np.testing.assert_array_equal(z["lags"][[-1, -4]], [0, 16])
        now, past = z["x"][:, [-1, -4]].transpose(1, 0, 2, 3)
    np.testing.assert_array_equal(phase, now[:, :, 13].max(1) > 0)
    assert (age[~phase] == 0).all() and (dist[~phase] == 0).all()
    left = live[:, None, :] & (np.arange(11)[None, :, None] != np.arange(1, 11)[None, None, :])
    clock = d.seconds.to_numpy()[r] + t["first_tick"][r] / 64
    context = np.c_[clock, phase, clock * phase, t["killer"][r] // 5]
    base = np.concatenate([np.broadcast_to(context[:, None], (len(r), 11, 4)), state], axis=2)
    cp = left[:, :, 5:] & phase[:, None, None]
    tp = left[:, :, :5] & phase[:, None, None]
    acting = (cp & defusing[:, None, 5:]).any(2)
    inventory = (cp & kit[:, None, 5:]).any(2)
    over = age[:, None] * np.ones((1, 11))
    late = (over - 20).clip(min=0)

    def join(z, *more):
        return np.concatenate([z, np.stack(more, axis=2)], axis=2)

    timer = join(base, over, late)
    gear = join(timer, inventory, acting)
    index = rotate(live)
    ix = np.arange(len(r))[:, None]
    travel = dist[:, 5:] / 250

    def estimate(k):
        cost = travel + 10 - 5 * k[:, 5:]
        budget = 40 - over - np.where(cp, cost[:, None, :], np.inf).min(2)
        # Preserve missing-CT cases for explicit assessment.
        return np.where(cp.any(2), budget, 0)

    slack = estimate(kit)
    wrong = estimate(kit[ix, index])
    tnear = (tp * np.exp(-dist[:, None, :5] / 800)).max(2)
    cnear = (cp * np.exp(-dist[:, None, 5:] / 800)).max(2)
    strength = join(gear, tnear, cnear)
    approach = (np.linalg.norm(past[:, :, :3] - xyz[:, None, :], axis=-1) - dist).clip(-62.5, 62.5) / 62.5

    def activity(picks):
        yaw, pitch = np.deg2rad(now[ix, picks, 3:5]).transpose(2, 0, 1)
        forward = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], axis=-1)
        v = xyz[:, None, :] - now[:, :, :3]
        v[:, :, 2] -= 20
        cosine = (forward * v).sum(2) / np.linalg.norm(v, axis=2).clip(min=1)
        line = np.exp(12 * (cosine.clip(-1, 1) - 1))
        move = approach[ix, picks]
        return [
            (tp * line[:, None, :5]).max(2),
            (cp * move[:, None, 5:]).sum(2),
            (tp * move[:, None, :5]).sum(2),
            (cp * line[:, None, 5:]).max(2),
        ]

    access = join(strength, slack.clip(-8, 12))
    forms = dict(
        roster=base,
        age=timer,
        gear=gear,
        distance=strength,
        access=access,
        budget=join(timer, slack.clip(-8, 12), acting),
        wrong=join(strength, wrong.clip(-8, 12)),
        activity=join(access, *activity(np.broadcast_to(np.arange(10), index.shape))),
        swapped=join(access, *activity(index)),
    )
    for v in forms.values():
        assert np.isfinite(v).all()
        assert not v[~phase, :, base.shape[2] :].any()
    return forms, live, phase, age, slack


def fit(d, n, t, r, forms, live, split):
    use = (r >= n) == (split == "extra")
    idx = r[use]
    y = d.win.to_numpy()[r]
    q = t["second_victim"][r] + 1
    with np.load(OUT / f"gapcornerfit-{split}-local.npz") as z:
        np.testing.assert_array_equal(z["r"], idx)
        p = aggregate(idx, z["e"], z["b"], z["cues"], 10)
    choices = distribute(p, live[use])
    result = {}
    groups = list(transfer(d, n) if split == "extra" else folds(d, split == "maps"))
    for key, x in forms.items():
        v = np.full((len(r), 11), np.nan)
        direct = np.full(len(r), np.nan)
        for _, name, tr, te in groups:
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert np.isnan(direct[b]).all()
            v[b] = values(x, y, q, a, b)
            direct[b] = values(x[:, :1], y, np.zeros_like(q), a, b)[:, 0]
        assert np.array_equal(np.isfinite(v).all(1), use)
        assert np.array_equal(np.isfinite(direct), use)
        result[key + "_direct"] = direct[use]
        result[key + "_values"] = v[use]
        for mode in ("actual", "same_side", "neutral"):
            result[key + "_" + mode] = (choices[mode] * v[use]).sum(1)
    return result


def main():
    d, h, _, _ = development()
    t = timeline(h)
    n = len(load_forecasts()[0])
    r = np.flatnonzero(t["first_tick"] > 0)
    forms, live, phase, age, slack = inputs(d, t, r)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        y = d.win.to_numpy()[idx]
        result = fit(d, n, t, r, forms, live, split)
        with np.load(OUT / f"gapcornercheck-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            np.testing.assert_allclose(z["simple"], result["roster_direct"], atol=1e-6)
            np.testing.assert_allclose(z["compact_actual"], result["roster_actual"], atol=1e-6)
        np.savez_compressed(OUT / f"gapobject-{split}-local.npz", r=idx, **result)
        post = phase[use]
        live_both = live[use].reshape(-1, 2, 5).any(2).all(1)
        for scope, m in dict(
            all=np.ones(len(idx), bool),
            post=post,
            active=post & live_both,
            retake=post & ~live[use, :5].any(1),
            early=~post,
        ).items():
            diff = setup(d, idx[m])
            measures = {k: (p[m] - y[m]) ** 2 for k, p in result.items() if not k.endswith("values")}
            for key in forms:
                for variant in ("direct", "actual"):
                    name = key + "_" + variant
                    model = result[name][m]
                    loss = measures[name]
                    row = dict(
                        split=split,
                        scope=scope,
                        model=name,
                        n=m.sum(),
                        brier=loss.mean(),
                        rate=y[m].mean(),
                        forecast=model.mean(),
                        late=(age[use][m] > 20).sum(),
                    )
                    for ref in ("roster", "age", "gear", "distance", "access", "wrong", "swapped"):
                        keyref = ref + "_" + variant
                        row.update({ref + "_" + k: v for k, v in diff(measures[keyref] - loss).items()})
                    for ref in ("direct", "same_side", "neutral"):
                        row.update({ref + "_" + k: v for k, v in diff(measures[key + "_" + ref] - loss).items()})
                    rows.append(row)
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapobject.csv", index=False)
    print(out.query("split=='maps' and scope=='post'").iloc[:, :13].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
