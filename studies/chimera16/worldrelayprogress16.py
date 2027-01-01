"""Nested plant forecasts and survivor route histories five seconds after an opener."""

import time

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldpreaim16 import fit
from worldrelayplant16 import OUT, build, distances


def data():
    saved = []

    def capture(d, x, route, home, c4, base):
        saved.extend([x, route, home])
        return base, None, None

    d, base, _, _, code, lead = build(capture)
    old, start, home = saved
    with np.load(OUT / "exactgrid-local.npz") as f:
        idx = pd.Index(f["r"]).get_indexer(d.key)
        assert (idx >= 0).all()
        np.testing.assert_array_equal(f["tick"][idx], d.tick)
        off = f["offsets"]
        x = f["x"][idx]
        np.testing.assert_array_equal(old, x[:, off == 0][:, 0])
        keep = (f["remaining"][idx] > 320) & ~((code > 0) & (lead <= 5))
        now = x[keep][:, off == 320][:, 0]
        mid = x[keep][:, off == 128][:, 0]
    frame = d[keep].reset_index(drop=True)
    n = len(frame)
    assert n == 1714 and not now[:, :, 13].any()
    live = now[:, :, 5] > 0
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for h, row in enumerate(frame.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, _, b, _, kind, _ = log[lo:hi].T
        dead = b[(kind == 1) & (tick <= row.tick + 320)]
        assert np.array_equal(np.isin(np.arange(10), dead), ~live[h])
    assert (mid[:, :, 5][live] > 0).all()
    v = distances(frame, now)[0]
    prior = distances(frame, mid)[0]
    slots = np.arange(n)[:, None]
    home = home[keep]

    def order(a):
        return np.stack([a[np.arange(n), :, home], a[np.arange(n), :, 1 - home]], axis=2)

    current = order(v)

    def pooled(a):
        return np.sort(a.reshape(n, 2, 5, 2), axis=2)[:, :, -2:, :].reshape(n, -1)

    status = np.c_[now[:, :, 5].reshape(n, 2, 5).sum(2) / 500, live.reshape(n, 2, 5).sum(2) / 5]
    state = np.c_[base[keep], status, pooled(current)]
    state[:, 0] = 1
    progress = np.concatenate([current - order(start[keep]), current - order(prior)], axis=2) * live[:, :, None]

    def bind(p):
        return (np.tile(current, (1, 1, 2)) * p).reshape(n, 2, 5, 4).sum(2).reshape(n, -1)

    peer = rotate(live)
    assert live[slots, peer][live].all()
    return frame, state, bind(progress), bind(progress[slots, peer]), code[keep], lead[keep] - 5


def run():
    d, state, path, wrong, code, lead = data()
    n = len(d)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.map(lambda name: sorted(name.rsplit("-", 2)[0].split("-vs-")))
    y = d.win.to_numpy(copy=True)
    sign = np.where(d.k.to_numpy() < 5, 1, -1)[:, None]
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    den = boot(np.ones(n))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", teams.map("|".join).to_numpy())]:
        for name, h in [("current", np.zeros_like(path)), ("path", path), ("swapped", wrong)]:
            a = np.c_[state, h]
            winner = np.c_[a, sign * state[:, -12:], sign * h]
            probs = np.full((n, 3), np.nan)
            pred = np.full((n, 3), np.nan)
            for f in np.unique(fold):
                te = fold == f
                tr = ~np.isin(s, s[te])
                if split == "team":
                    held = set(teams[te].explode())
                    tr &= teams.map(held.isdisjoint).to_numpy()
                    assert held.isdisjoint(teams[tr].explode())
                inner = [(tr & (s % 5 != j), tr & (s % 5 == j)) for j in np.unique(s[tr] % 5)]
                folds = inner + [(tr, te)]
                p = fit(a, code > 0, None, s, masks=folds)
                q = fit(a, code == 2, None, s, masks=[(u & (code > 0), v) for u, v in folds])
                assert np.isfinite((p + q)[tr | te]).all()
                p, q = np.nan_to_num(p), np.nan_to_num(q)
                probs[te] = np.c_[1 - p, p * (1 - q), p * q][te]
                added = sign * p[:, None]
                for j, z in enumerate([winner, np.c_[winner, added], np.c_[winner, added, added * q[:, None]]]):
                    pred[te, j] = fit(z, y, None, s, masks=[(tr, te)])[te]
                time.sleep(0.005)
            np.testing.assert_allclose(probs.sum(1), 1)
            assert np.isfinite(pred).all()
            loss = ((probs - np.eye(3)[code]) ** 2).sum(1)
            wins = (pred - y[:, None]) ** 2
            if name == "current":
                ref = loss
                direct = wins[:, 0]
            lo, hi = np.quantile(boot(loss - ref) / den, [0.025, 0.975])
            call = probs[:, 1:].max(1) >= 0.5
            right = call & (probs[:, 1:].argmax(1) + 1 == code)
            for j, head in enumerate(["direct", "plant", "destination"]):
                diff = wins[:, j] - (direct if j == 0 else wins[:, 0])
                l, u = np.quantile(boot(diff) / den, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        head=head,
                        n=n,
                        win=wins[:, j].mean(),
                        delta=diff.mean(),
                        low=l,
                        high=u,
                        plant=loss.mean(),
                        plant_delta=(loss - ref).mean(),
                        plant_low=lo,
                        plant_high=hi,
                        calls=sum(call),
                        hits=sum(right),
                        far=sum(right & (code == 2)),
                        expected=probs[call, 1:].max(1).sum(),
                        false20=20 * sum(call & ~right) / 1749,
                        seconds=np.median(lead[right]),
                    )
                )
        print(pd.DataFrame(rows[-9:]).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldrelayprogress16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
