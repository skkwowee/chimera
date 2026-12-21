"""Stress test victim scenarios and the side of the next death.

All development. Keep predicted reply rate, replace which team suffers
the loss by a fair coin, or flip the predicted side. Redistribute victim
probability uniformly among that team's survivors. Compare with no
change to the current roster. Also refit direct and mediated models
on a compact set of current state variables, with no previous roster.
The compact mediated version uses the hypothetical roster instead of
the actual one in each scenario. Model outputs remain observational.
"""

import numpy as np
import pandas as pd
from gapcornerfit16 import aggregate
from gapcornerval16 import scenarios, values
from gapdouble16 import setup
from gaplanehold16 import transfer
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts


def distribute(probs, live):
    team = probs[:, 1:].reshape(-1, 2, 5).sum(2)
    count = live.reshape(-1, 2, 5).sum(2)
    assert not (team[count.min(1) == 0] > 0).any()

    def distribute_mass(mass):
        u = (mass / count.clip(min=1)).repeat(5, 1)
        p = np.c_[probs[:, 0], u * live]
        np.testing.assert_allclose(p.sum(1), 1)
        return p

    return dict(
        actual=probs,
        same_side=distribute_mass(team),
        flip=distribute_mass(team[:, ::-1]),
        neutral=distribute_mass(np.broadcast_to(team.mean(1, keepdims=True), team.shape)),
        none=np.eye(11)[np.zeros(len(team), int)],
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r = np.flatnonzero(t["first_tick"] > 0)
    y = d.win.to_numpy()[r]
    q = t["second_victim"][r] + 1
    feature, live = scenarios(r)
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        phase = z["x"][:, -1, :, 13].max(1)
    clock = d.seconds.to_numpy()[r] + t["first_tick"][r] / 64
    context = np.c_[clock, phase, clock * phase, t["killer"][r] // 5]
    compact = np.concatenate([np.broadcast_to(context[:, None], (len(q), 11, 4)), feature], axis=2)
    # Include both current and hypothetical count, gear and HP in this second variant.
    two = np.concatenate([compact, np.broadcast_to(feature[:, :1], feature.shape)], axis=2)
    forms = dict(compact=compact, both=two, simple=compact[:, :1])
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        with np.load(OUT / f"gapcornerfit-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            p = aggregate(idx, z["e"], z["b"], z["cues"], 10)
        with np.load(OUT / f"gapcornerval-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            pred = dict(direct=z["direct"], current=z["current"])
            val = dict(full=z["values"])
            expected = z["cues"]
        est = {k: np.full(x.shape[:2], np.nan) for k, x in forms.items()}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            for key, x in forms.items():
                assert np.isnan(est[key][b]).all()
                est[key][b] = values(x, y, q if key != "simple" else np.zeros_like(q), a, b)
        assert all(np.array_equal(np.isfinite(x).all(1), use) for x in est.values())
        pred["simple"] = est["simple"][use, 0]
        val.update(compact=est["compact"][use], both=est["both"][use])
        alternatives = distribute(p, live[use])
        for key, v in val.items():
            for direction, prob in alternatives.items():
                pred[key + "_" + direction] = (v * prob).sum(1)
        np.testing.assert_allclose(pred["full_actual"], expected)
        np.savez_compressed(OUT / f"gapcornercheck-{split}-local.npz", r=idx, **pred)
        loss = {k: (v - y[use]) ** 2 for k, v in pred.items()}
        diff = setup(d, idx)
        for model, v in pred.items():
            refs = ["simple", "direct", "full_actual"]
            if "_" in model:
                group = model.split("_")[0]
                refs.extend([group + "_" + k for k in ("neutral", "none", "same_side", "flip")])
            for ref in refs:
                bins = np.minimum(9, (v * 10).astype(int))
                ece = np.abs(np.bincount(bins, v - y[use])).sum() / len(idx)
                rows.append(
                    dict(
                        split=split,
                        model=model,
                        ref=ref,
                        n=len(idx),
                        brier=loss[model].mean(),
                        ece=ece,
                        mean_move=abs(v - pred[ref]).mean(),
                        **diff(loss[ref] - loss[model]),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapcornercheck.csv", index=False)
    focus = table[table.model.str.endswith("_actual") & (table.ref.str.endswith("_neutral") | (table.ref == "simple"))]
    print(focus.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
