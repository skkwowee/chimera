"""Forecast a plant and the winner from the moment a live carrier falls.

For every death, predict pickup within H seconds. Fit training-only
values for recovery or no recovery and for each possible receiver.
Use only held probabilities at inference. A 20s plant is impossible
without first reacquiring C4. A T win can still come by elimination.
Recovery labels may encode survival and the eventual round outcome,
so these are predictions and never estimates of an intervention.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gaplanehold16 import transfer
from history16 import DEST, OUT, development, folds, load_forecasts
from recoverrace16 import binary, design, joint, labels
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def timeline(d, r):
    with np.load(OUT / "recovergrid-local.npz") as z:
        clock, wait, stop = z["clock"], z["wait"], z["remaining"]
    delay = np.full(len(r), np.inf)
    for (s, name), ix in d.iloc[r].groupby(["series", "demo"]).indices.items():
        raw = np.load(DEST / "clock_local" / f"{s}_{name}.npy")
        delta = raw[d["round"].to_numpy()[r[ix]] - 1, 0] - clock[ix] * 64
        delay[ix] = np.where(delta > 0, delta, np.inf)
    planted = np.isfinite(delay)
    assert (delay[planted] <= stop[planted]).all()
    assert ((wait[planted] > 0) & (wait[planted] < delay[planted])).all()
    return delay, d.win.to_numpy()[r]


def value(x, actor, q, y, a, b):
    # q=0 encodes no pickup, 1..5 are T slots. A zeroed role for no pickup.
    width = 0 if actor is None else actor.shape[2]
    branch = np.zeros((len(x), 6, 1 + width))
    branch[:, 1:, 0] = 1
    if actor is not None:
        branch[:, 1:, 1:] = actor
    curr = np.broadcast_to(x[:, None], (len(x), 6, x.shape[1]))
    data = np.concatenate([curr, branch], axis=2)
    obs = data[np.flatnonzero(a), q[a]]
    sc = StandardScaler().fit(obs)
    model = LogisticRegression(C=0.04, max_iter=300).fit(sc.transform(obs), y[a])
    assert model.n_iter_.max() < 300
    p = model.predict_proba(sc.transform(data[b].reshape(-1, data.shape[2])))[:, 1]
    return p.reshape(-1, 6)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, live, forms, ind = design()
    wait, who = labels()
    delay, win = timeline(d, r)
    actor = ind["combat"][:, :, [0, 1, 3, 5, 7, 8, 9]]
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        diff = setup(d, idx)
        splits = list(transfer(d, n) if split == "extra" else folds(d, split == "maps"))
        with np.load(OUT / f"recoverrace-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            np.testing.assert_array_equal(z["tick"], tick[use])
            bank = dict(z)
        saved = {}
        for task, y in dict(plant=delay <= 1280, win=win).items():
            for horizon in (5, 20):
                seen = (wait > 0) & (wait <= 64 * horizon)
                q = np.where(seen, who + 1, 0)
                hard = task == "plant" and horizon == 20
                direct = {k: np.full(len(r), np.nan) for k in ("roster", "route", "move", "combat")}
                values = {k: np.full((len(r), 6), np.nan) for k in ["event", "actor", "context"]}
                for _, name, tr, te in splits:
                    assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
                    assert not name or name not in set(d["map"].iloc[tr])
                    a, b = np.isin(r, tr), np.isin(r, te)
                    if not b.any():
                        continue
                    assert np.isnan(direct["route"][b]).all()
                    for k in direct:
                        direct[k][b] = binary(forms[k], y, a, b)
                    for k, extension in [("event", None), ("actor", actor), ("context", None)]:
                        x = forms["combat" if k == "context" else "route"]
                        values[k][b] = value(x, extension, q, y, a & seen if hard else a, b)
                        if hard:
                            values[k][b, 0] = 0
                pred = {k: v[use] for k, v in direct.items()}
                assert all(np.isfinite(v).all() for v in pred.values())
                for k, val in values.items():
                    for model, ids in [
                        ("route", "route"),
                        ("combat", "combat"),
                        ("move", "move"),
                        ("combat", "uniform"),
                        ("combat", "swap"),
                    ]:
                        prob = joint(bank[f"p{horizon}_" + model], bank[f"s{horizon}_" + ids])
                        pred[k + "_" + ids] = (val[use] * prob).sum(1)
                        if k != "actor" and model == "combat":
                            np.testing.assert_allclose(pred[k + "_" + ids], pred[k + "_combat"])
                loss = {k: (v - y[use]) ** 2 for k, v in pred.items()}
                for key, v in pred.items():
                    if key.endswith(("uniform", "swap")) and not key.startswith("actor"):
                        continue
                    saved[f"{task}_{horizon}_{key}"] = v
                    row = dict(
                        split=split,
                        seconds=horizon,
                        task=task,
                        model=key,
                        n=len(idx),
                        events=y[use].sum(),
                        rate=y[use].mean(),
                        forecast=v.mean(),
                        brier=loss[key].mean(),
                    )
                    for base in ("roster", "route", "combat", "event_route", "actor_uniform", "event_combat"):
                        row.update({base + "_" + k: b for k, b in diff(loss[base] - loss[key]).items()})
                    rows.append(row)
        np.savez_compressed(OUT / f"recovervalue-{split}-local.npz", r=idx, tick=tick[use], **saved)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "recovervalue.csv", index=False)
    print(out.query("split=='maps' and seconds==20 and task=='plant'").iloc[:, :16].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
