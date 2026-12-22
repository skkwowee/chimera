"""Benitoite. Win value of ten players' simultaneous gun risks.

Use a ridge probability model with side, inventory, health, numbers,
time, bomb state, current sightlines and prospective pressure. Add
realized net kills, secure kills and trades on training rows and
replace them with held expectations on prediction. Direct has the same
prefix terms and no future labels. Also compare a weaker materials-only
model, an alternative with the original two quiet candidates and a
diagnostic with realized outcomes. Difference-based odds complement on
opposite orientations. Sum losses within a row before resampling series.
Later deaths define retrospective strata only. Development, spectator.
"""

import numpy as np
import pandas as pd
from benitoiteall16 import OUT, RAYS, SPLIT, TEST, path, result
from benitoitenet16 import path as duo
from benitoitescore16 import brier, masks, read, record, saved


def board(z):
    now = z["pos"][:, 2]
    n = len(now)
    hp = now[:, :, 5] / 100
    live = hp > 0
    cost = now[:, :, 7] / 4500
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    flash = now[:, :, 14] > 0
    side = np.where(z["order"][:, 0] < 5, 1.0, -1.0)

    def diff(a):
        return a[:, 0] - a[:, 1]

    def total(v):
        return (v * live).reshape(n, 2, 5).sum(2)

    def gap(v):
        return diff(total(v))

    count = total(live)
    lead = diff(count)
    planted = now[:, :, 13].max(1)
    strength = (0.55 + 0.45 * np.sqrt(hp)) * (0.5 + 0.5 * cost.clip(0, 1.5))
    material = gap(strength)
    clock = z["time"] / 90
    spec = np.c_[
        side,
        lead,
        lead / count.sum(1),
        np.tanh(lead),
        gap(hp),
        gap(now[:, :, 6]),
        gap(cost),
        gap(cost > 0.67),
        gap(hp < 0.3),
        material,
        material / count.sum(1),
        np.tanh(material),
        gap(ready),
        gap(flash),
        diff(total(cost) / count),
        diff(total(hp) / count),
        lead * planted,
        side * planted,
        side * clock,
        side * count.sum(1),
        clock * lead,
        lead * count.min(1),
        gap(z["pos"][:, 0, :, 5] / 100 - hp),
    ]
    with np.load(RAYS) as f:
        for key in ("r", "tick"):
            np.testing.assert_array_equal(z[key], f[key])
        light, smoke, aim = np.moveaxis(f["rays"].astype("f"), -1, 0)
    a = light * (1 - smoke) * aim
    a = np.stack([a[:, 0], a[:, 1].swapaxes(1, 2)], 1)
    a *= ((0.25 + 0.75 * ready) * (~flash)).reshape(n, 2, 5, 1, 1)
    features = []
    for j in (a[..., 0], a[..., 1:].max(4)):
        sent = j.max(3).reshape(n, 10)
        inc = j[:, ::-1].max(2).reshape(n, 10)
        features.extend(
            [
                gap(sent),
                gap(inc),
                gap(sent * cost),
                gap(inc * (1 - hp)),
                gap(inc * (1 - sent)),
                diff(sent.reshape(n, 2, 5).max(2)),
                diff(inc.reshape(n, 2, 5).max(2)),
            ]
        )
    return spec, np.column_stack([spec, *features])


def net(q):
    a = q.sum((2, 3))
    return a[:, 1] - a[:, 0]


def forecasts(z, s, controls=False):
    squad = read(z, s, "squad", path)
    obs = result(z)
    panel = dict(
        tree=net(squad[..., :3]),
        heads=net(squad[..., [0, 3, 4]]),
        other=net(read(z, s, "alone", path)[..., :3]),
        observed=net(obs),
    )
    if controls:
        for k in TEST:
            panel[k] = net(read(z, s, k, path)[..., :3])

    def local(a):
        d = a[..., 1:4].sum((1, 2))
        return d[:, 0] - d[:, 1]

    pair = dict(pair=local(read(z, s, "forward", duo)), real_pair=local(z["y"]))
    spec, full = board(z)
    y = z["win"].astype(float) - 0.5
    out = {}
    for u, b in zip(*z[s], strict=True):
        for key, x in (("stock", spec), ("direct", full)):
            # Root mean square keeps side reversal exact.
            a = (x / np.sqrt((x[u] ** 2).mean(0)).clip(0.08)).clip(-5, 5)

            def fit(observed, book, suffix="", a=a, u=u, b=b):
                xtr = a[u] if observed is None else np.c_[a[u], 4 * observed[u]]
                w = np.linalg.solve(xtr.T @ xtr + 180 * np.eye(xtr.shape[1]), xtr.T @ y[u])
                pred = 0.5 + a[b] @ w[: a.shape[1]]
                for k, p in book.items():
                    q = pred if p is None else pred + 4 * p[b] @ w[a.shape[1] :]
                    out.setdefault(k + suffix, np.zeros(len(z["r"])))[b] = q.clip(0, 1)

            fit(None, {key: None})
            if key == "stock":
                fit(panel["observed"], dict(tree=panel["tree"]), "_stock")
            else:
                fit(panel["observed"], panel)
                fit(pair["real_pair"], pair)
    return out


def main():
    z = saved()
    rows = []
    scope = masks(z)
    first = scope["first"]
    ix = dict(all=scope["all"], first=first)
    for t in (16, 32, 64):
        ix[f"clear{t}"] = first & (z["dead"].min(1) > t)
    truth = result(z)

    def task(a):
        out = {}
        for j, name in enumerate(("gun", "secure", "trade")):
            p = a[..., j]
            y = truth[..., j]
            out[name] = brier(p.reshape(-1, 5), y.reshape(-1, 5)).reshape(len(y), 10).sum(1)
            out[name + "_loss"] = ((p.sum(3) - y.sum(3)) ** 2).sum((1, 2))
            out[name + "_side"] = (net(a)[..., j] - net(truth)[..., j]) ** 2
        return out

    for s in SPLIT:
        p = forecasts(z, s, s == "strict")
        for k, ref in [
            ("tree", "direct"),
            ("tree", "heads"),
            ("tree", "other"),
            ("tree", "pair"),
            ("tree_stock", "stock"),
            ("direct", "stock"),
            ("pair", "direct"),
            ("observed", "direct"),
            ("real_pair", "direct"),
        ] + ([("tree", k) for k in TEST] if s == "strict" else []):
            record(rows, z, s, k, ref, dict(win=(z["win"] - p[k]) ** 2), dict(win=(z["win"] - p[ref]) ** 2), ix)
        q = read(z, s, "squad", path)
        scores = task(q[..., :3])
        for k in ("head", "alone") + (TEST if s == "strict" else ()):
            other = q[..., [0, 3, 4]] if k == "head" else read(z, s, k, path)[..., :3]
            record(rows, z, s, "squad", k, scores, task(other), {j: ix[j] for j in ("all", "first")})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "benitoitewin.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='win' and model=='tree' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
