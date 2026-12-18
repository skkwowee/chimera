"""Integrate four possible damage states for the carrier or another live attacker."""

import numpy as np
import pandas as pd
from competition16 import degrees
from forkmix16 import fit, inputs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def design(h, ix, route):
    state = h[ix, -1]
    live = state[:, :, 5] > 0
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    r = np.arange(len(ix))
    peer = peer_index(live)[r, c]
    seen = np.load(OUT / "pastview-local.npz")["possible"][ix, -3:]
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[ix, :, :, :2].mean((4, 5))
    aim = np.exp(-degrees(state) / 15)
    speed = np.linalg.norm(state[:, :, :2] - h[ix, -2, :, :2], axis=2) / 125

    def fields(a):
        p = state[r, a]
        prox = np.exp(-np.linalg.norm(p[:, None, :3] - state[:, 5:, :3], axis=2) / 700) * live[:, 5:]
        base = np.c_[route, p[:, 5:7] / 100, speed[r, a], prox.max(1), prox.sum(1)]
        extra = [[], []]
        for v, angular, index in [
            (seen[r, :, 5:, a], aim[r, 5:, a], 25 + np.arange(5) * 5 + a[:, None]),
            (seen[r, :, a, 5:], aim[r, a, 5:], a[:, None] * 5 + np.arange(5)),
        ]:
            base = np.c_[base, v[:, -1].sum(1), v.any(1).sum(1), (angular * prox).max(1)]
            g = grid[r[:, None], index]
            for j in range(2):
                t = g[:, :, j].max(2)
                extra[j].extend([t.max(1), t.sum(1), (t * angular).max(1)])
        return base, np.column_stack(extra[0]), np.column_stack(extra[1])

    z, v, rev = fields(c)
    alt = fields(peer)[1]
    return c, dict(state=z, grid=np.c_[z, v], reverse=np.c_[z, rev], peer=np.c_[z, alt])


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, x = inputs(d, h)
    route = x["both"]
    c, fields = design(h, ix, route)
    test = ix[ix < len(dev)]
    np.testing.assert_array_equal(test, ix[: len(test)])
    win = d.win.to_numpy()[ix]
    raw = np.load(OUT / "outcomes-local.npz")["damage"]
    delay = np.stack([raw[ix, 5:, c], raw[ix, c, 5:]], axis=1)
    rows = []
    values = []
    for horizon in (128, 320):
        hits = ((delay > 0) & (delay <= horizon)).any(2)
        event = hits[:, 0].astype(int) + 2 * hits[:, 1]
        one = np.eye(4)[event]
        for split in ("teams", "maps"):
            ref = np.load(OUT / f"forkmix-{split}-local.npz")
            np.testing.assert_array_equal(test, ref["ix"])
            p = {k: np.full((len(test), 4), np.nan) for k in fields}
            cond = np.full_like(p["grid"], np.nan)
            direct = {k: np.full(len(test), np.nan) for k in ("state", "grid")}
            for _, _, tr, te in folds(d, split == "maps"):
                a = np.isin(ix, tr)
                b = np.flatnonzero(np.isin(ix, te))
                if not len(b):
                    continue
                assert not np.intersect1d(tr, te).size
                for k, z in fields.items():
                    model = LogisticRegression(C=0.25, max_iter=400).fit(z[a], event[a])
                    p[k][b] = model.predict_proba(z[b])
                    if horizon == 128 and k in direct:
                        direct[k][b] = fit(z, win, a, b)
                # Estimate conditional values only on training labels. Score all four
                # scenarios at inference without reading the held-out event.
                value = LogisticRegression(C=0.25, max_iter=400).fit(np.c_[route[a], one[a]], win[a])
                for j in range(4):
                    cond[b, j] = value.predict_proba(np.c_[route[b], np.tile(np.eye(4)[j], (len(b), 1))])[:, 1]
            assert np.isfinite(cond).all()
            for v in p.values():
                np.testing.assert_allclose(v.sum(1), 1)
            w = weights(dev.iloc[test])
            for j in range(4):
                m = event[: len(test)] == j
                values.append(
                    dict(
                        seconds=horizon // 64,
                        split=split,
                        event=j,
                        windows=m.sum(),
                        observed=w @ m,
                        forecast=w @ p["grid"][:, j],
                        conditional_win=w @ cond[:, j],
                        win_given_event=(w[m] @ win[: len(test)][m]) / w[m].sum(),
                    )
                )
            shifts = {k: ((v - p["state"]) * cond).sum(1) for k, v in p.items()}
            shifts["risk"] = (p["grid"][:, 1] - p["state"][:, 1]) * (cond[:, 1] - cond[:, 0])
            shifts["attack"] = (p["grid"][:, 2] - p["state"][:, 2]) * (cond[:, 2] - cond[:, 0])
            if horizon == 128:
                shifts["direct"] = direct["grid"] - direct["state"]
            forecast = {}
            for k, v in shifts.items():
                f = ref["both"].copy()
                f[test] = np.clip(f[test] + 0.5 * v, 0, 1)
                forecast[k] = f
            for task in ("event", "win"):
                predictions = p if task == "event" else forecast
                f = dev.iloc[test] if task == "event" else dev
                w = weights(f)
                y = one[: len(test)] if task == "event" else dev.win.to_numpy()
                for control, key in [("state", k) for k in predictions if k != "state"] + [
                    ("peer", "grid"),
                    ("reverse", "grid"),
                ]:
                    u = (predictions[control] - y) ** 2
                    v = (predictions[key] - y) ** 2
                    if task == "event":
                        u, v = u.sum(1), v.sum(1)
                    rows.append(
                        dict(
                            seconds=horizon // 64,
                            split=split,
                            task=task,
                            control=control,
                            model=key,
                            reference=w @ u,
                            brier=w @ v,
                            ece=score(predictions[key], y, w)["ece"] if task == "win" else np.nan,
                            **interval(f, w, u - v),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "forkexchange.csv", index=False)
    pd.DataFrame(values).to_csv(OUT / "forkvalues.csv", index=False)


if __name__ == "__main__":
    main()
